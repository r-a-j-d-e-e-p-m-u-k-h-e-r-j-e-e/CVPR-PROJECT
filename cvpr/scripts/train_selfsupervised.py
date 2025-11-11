#!/usr/bin/env python3
"""Self-supervised training loop for the learned EC-TSS fusion stack.

The script optimizes :class:`~src.learned_fusion.LearnedFusionNetwork` and the
uncertainty head without requiring ground-truth mattes. Consecutive unlabeled
frames are fed through a frozen base matting model (MODNet/RVM/etc.), warped
with optical flow, and the fusion stack is trained to minimize a composite
temporal loss that mirrors the paper metrics (FCD, HFTE, hairline stability).

Workflow:
1. Load unlabeled frame pairs from a directory of video sequences.
2. Run the chosen ONNX matting model per frame (optionally cached to disk).
3. Compute Farnebäck flow + occlusion masks to align the previous matte.
4. Train the learned fusion + uncertainty nets with temporal/high-frequency/
   edge-aware self-supervised objectives.
5. Save checkpoints that can be plugged back into ``AdaptiveTemporalFusion``.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.flow_utils import compute_farneback_flow, compute_occlusion_mask, warp_flow_field
from src.learned_fusion import LearnedFusionNetwork, UncertaintyPredictor
from src.matting_model import MattingModelConfig, create_matting_model
from src.metrics import hairline_edge_mask
from src.stabilizer import DEFAULT_OCCLUSION_THRESHOLD


Array = np.ndarray


def _natural_key(path: Path) -> List[object]:
    """Return a sortable key that keeps numeric substrings in order."""

    token_re = re.compile(r"(\d+)")
    tokens = token_re.split(path.as_posix())
    key: List[object] = []
    for token in tokens:
        if token.isdigit():
            key.append(int(token))
        else:
            key.append(token.lower())
    return key


@dataclass(frozen=True)
class FramePair:
    """Metadata for a (t-1, t) frame pair."""

    sequence: str
    prev_path: Path
    curr_path: Path
    index: int


class FramePairDataset(Dataset):
    """Dataset that yields consecutive frame pairs from unlabeled videos."""

    def __init__(
        self,
        dataset_root: Path,
        frame_patterns: Sequence[str],
        sequences: Optional[Sequence[str]] = None,
        pair_gap: int = 1,
        frame_step: int = 1,
        max_pairs_per_sequence: Optional[int] = None,
        limit: Optional[int] = None,
        resize: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.root = Path(dataset_root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_root}")
        self.frame_patterns = [pattern.strip() for pattern in frame_patterns if pattern.strip()]
        if not self.frame_patterns:
            raise ValueError("At least one frame pattern must be provided.")
        self.pair_gap = max(1, pair_gap)
        self.frame_step = max(1, frame_step)
        self.max_pairs_per_sequence = max_pairs_per_sequence
        self.limit = limit
        self.resize = resize
        self.sequence_filters = list(sequences) if sequences else []
        self.samples: List[FramePair] = []
        self._discover_pairs()

    def _matches_sequence(self, name: str) -> bool:
        if not self.sequence_filters:
            return True
        for pattern in self.sequence_filters:
            if Path(name).match(pattern):
                return True
        return False

    def _candidate_frame_dirs(self, sequence_dir: Path) -> Iterable[Path]:
        # Common conventions: frames directly under the sequence, ./images, or ./frames
        yield sequence_dir
        for subdir in ("images", "frames"):
            candidate = sequence_dir / subdir
            if candidate.exists():
                yield candidate

    def _list_frames(self, sequence_dir: Path) -> List[Path]:
        frames: List[Path] = []
        for base in self._candidate_frame_dirs(sequence_dir):
            for pattern in self.frame_patterns:
                frames.extend(base.glob(pattern))
        frames = sorted({path for path in frames if path.is_file()}, key=_natural_key)
        return frames

    def _discover_pairs(self) -> None:
        pairs: List[FramePair] = []
        for sequence_dir in sorted(self.root.iterdir(), key=_natural_key):
            if not sequence_dir.is_dir():
                continue
            relative_name = sequence_dir.relative_to(self.root).as_posix()
            if not self._matches_sequence(relative_name):
                continue
            frames = self._list_frames(sequence_dir)
            if len(frames) < self.pair_gap + 1:
                continue
            per_sequence = 0
            for idx in range(self.pair_gap, len(frames), self.frame_step):
                prev_idx = idx - self.pair_gap
                prev_path = frames[prev_idx]
                curr_path = frames[idx]
                pairs.append(FramePair(relative_name, prev_path, curr_path, idx))
                per_sequence += 1
                if self.max_pairs_per_sequence and per_sequence >= self.max_pairs_per_sequence:
                    break
                if self.limit is not None and len(pairs) >= self.limit:
                    break
            if self.limit is not None and len(pairs) >= self.limit:
                break
        if not pairs:
            raise FileNotFoundError(
                f"No frame pairs found under {self.root}. Expected subdirectories with images."
            )
        self.samples = pairs

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        pair = self.samples[idx]
        prev_frame = cv2.imread(str(pair.prev_path), cv2.IMREAD_COLOR)
        curr_frame = cv2.imread(str(pair.curr_path), cv2.IMREAD_COLOR)
        if prev_frame is None or curr_frame is None:
            raise FileNotFoundError(f"Failed to load frames: {pair.prev_path} / {pair.curr_path}")
        if self.resize is not None:
            width, height = self.resize[1], self.resize[0]
            prev_frame = cv2.resize(prev_frame, (width, height), interpolation=cv2.INTER_AREA)
            curr_frame = cv2.resize(curr_frame, (width, height), interpolation=cv2.INTER_AREA)
        return {
            "prev_frame": prev_frame,
            "curr_frame": curr_frame,
            "prev_path": pair.prev_path,
            "curr_path": pair.curr_path,
            "sequence": pair.sequence,
            "index": pair.index,
        }


def frame_pair_collate(batch: Sequence[Dict[str, object]]) -> Dict[str, List[object]]:
    """Keep numpy arrays intact instead of letting PyTorch stack them."""

    collated: Dict[str, List[object]] = {
        "prev_frames": [],
        "curr_frames": [],
        "prev_paths": [],
        "curr_paths": [],
        "sequences": [],
        "indices": [],
    }
    for sample in batch:
        collated["prev_frames"].append(sample["prev_frame"])
        collated["curr_frames"].append(sample["curr_frame"])
        collated["prev_paths"].append(sample["prev_path"])
        collated["curr_paths"].append(sample["curr_path"])
        collated["sequences"].append(sample["sequence"])
        collated["indices"].append(sample["index"])
    return collated


class MattePredictor:
    """Thin wrapper around the frozen ONNX matting model with optional caching."""

    def __init__(
        self,
        backend: str,
        model_path: Path,
        providers: Optional[Sequence[str]] = None,
        input_size: Optional[Tuple[int, int]] = None,
        downsample_ratio: float = 1.0,
        cache_dir: Optional[Path] = None,
    ) -> None:
        config = MattingModelConfig(
            model_path=model_path,
            input_size=input_size,
            providers=providers,
            downsample_ratio=downsample_ratio,
        )
        self.model = create_matting_model(backend, config)
        self.backend = backend
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_sequence: Optional[str] = None

    def _cache_path(self, sequence: str, path: Path) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        token = f"{sequence}:{path.as_posix()}".encode("utf-8")
        digest = hashlib.sha1(token, usedforsecurity=False).hexdigest()
        return self.cache_dir / f"{digest}.npy"

    def predict(self, frame_bgr: Array, sequence: str, frame_path: Path) -> Array:
        cache_path = self._cache_path(sequence, frame_path)
        if cache_path and cache_path.exists():
            matte = np.load(cache_path).astype(np.float32)
            return matte

        if self.backend.lower() == "rvm" and hasattr(self.model, "reset"):
            if self._last_sequence != sequence:
                self.model.reset()  # type: ignore[attr-defined]
                self._last_sequence = sequence

        matte = self.model.predict(frame_bgr).astype(np.float32)
        if cache_path:
            np.save(cache_path, matte)
        return matte


@dataclass
class LossWeights:
    temporal: float = 1.0
    spatial: float = 0.1
    high_frequency: float = 0.5
    edge: float = 0.25


def _laplacian(tensor: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=tensor.device)
    kernel = kernel.view(1, 1, 3, 3)
    return F.conv2d(tensor, kernel, padding=1)


def _prepare_uncertainty_image(frame_bgr: Array, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor


@dataclass
class TrainerConfig:
    device: torch.device
    learning_rate: float
    uncertainty_guidance: float
    flow_mag_normalizer: float
    occlusion_threshold: float
    loss_weights: LossWeights
    log_interval: int
    max_grad_norm: Optional[float]
    use_uncertainty: bool
    freeze_uncertainty: bool
    flow_params: Dict[str, float]


class SelfSupervisedFusionTrainer:
    """Manage optimization of the learned fusion stack."""

    def __init__(
        self,
        fusion_net: LearnedFusionNetwork,
        uncertainty_net: UncertaintyPredictor,
        predictor: MattePredictor,
        config: TrainerConfig,
    ) -> None:
        self.fusion_net = fusion_net.to(config.device)
        self.uncertainty_net = uncertainty_net.to(config.device)
        self.predictor = predictor
        self.cfg = config

        params: List[nn.Parameter] = list(self.fusion_net.parameters())
        if config.use_uncertainty and not config.freeze_uncertainty:
            params += list(self.uncertainty_net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=config.learning_rate, betas=(0.9, 0.999))
        self.global_step = 0
        self.best_loss = math.inf
        self.start_epoch = 0
        self._lap_kernel = None

    def _stack(self, arrays: Sequence[Array]) -> torch.Tensor:
        tensors = [torch.from_numpy(arr).float().unsqueeze(0).unsqueeze(0) for arr in arrays]
        return torch.cat(tensors, dim=0).to(self.cfg.device)

    def _lap(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._lap_kernel is None:
            kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=self.cfg.device)
            self._lap_kernel = kernel.view(1, 1, 3, 3)
        return F.conv2d(tensor, self._lap_kernel, padding=1)

    def _prepare_batch(self, batch: Dict[str, List[object]]) -> Dict[str, torch.Tensor]:
        prev_mattes: List[Array] = []
        curr_mattes: List[Array] = []
        warped_prev: List[Array] = []
        flow_mag: List[Array] = []
        occlusion_maps: List[Array] = []
        hair_masks: List[Array] = []
        images: List[torch.Tensor] = []

        for idx, prev_frame in enumerate(batch["prev_frames"]):
            curr_frame = batch["curr_frames"][idx]
            sequence = str(batch["sequences"][idx])
            prev_path = Path(batch["prev_paths"][idx])
            curr_path = Path(batch["curr_paths"][idx])

            prev_frame_np = np.asarray(prev_frame)
            curr_frame_np = np.asarray(curr_frame)
            prev_matte = self.predictor.predict(prev_frame_np, sequence, prev_path)
            curr_matte = self.predictor.predict(curr_frame_np, sequence, curr_path)

            prev_gray = cv2.cvtColor(prev_frame_np, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame_np, cv2.COLOR_BGR2GRAY)
            flow_fw = compute_farneback_flow(prev_gray, curr_gray, **self.cfg.flow_params)
            flow_bw = compute_farneback_flow(curr_gray, prev_gray, **self.cfg.flow_params)
            occlusion = compute_occlusion_mask(flow_fw, flow_bw, self.cfg.occlusion_threshold)
            warped = warp_flow_field(prev_matte.astype(np.float32), flow_fw.astype(np.float32))
            mag = np.linalg.norm(flow_fw.astype(np.float32), axis=-1)
            mag = np.clip(mag / self.cfg.flow_mag_normalizer, 0.0, 1.0)

            prev_mattes.append(prev_matte.astype(np.float32))
            curr_mattes.append(curr_matte.astype(np.float32))
            warped_prev.append(warped.astype(np.float32))
            flow_mag.append(mag.astype(np.float32))
            occlusion_maps.append(occlusion.astype(np.float32))
            hair_masks.append(hairline_edge_mask(curr_matte).astype(np.float32))
            images.append(_prepare_uncertainty_image(curr_frame_np, self.cfg.device))

        batch_dict = {
            "current": self._stack(curr_mattes),
            "warped_prev": self._stack(warped_prev),
            "flow_mag": self._stack(flow_mag),
            "occlusion": self._stack(occlusion_maps),
            "hair_mask": self._stack(hair_masks),
            "prev": self._stack(prev_mattes),
            "images": torch.cat(images, dim=0) if images else None,
        }
        return batch_dict

    def _forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        fusion_input = torch.cat(
            [data["current"], data["warped_prev"], data["flow_mag"], data["occlusion"]],
            dim=1,
        )
        alpha = self.fusion_net(fusion_input)
        if self.cfg.use_uncertainty and data["images"] is not None:
            uncertainty = self.uncertainty_net(data["images"])
            if self.cfg.uncertainty_guidance != 0.0:
                alpha = alpha * (1.0 - self.cfg.uncertainty_guidance * uncertainty)
                alpha = torch.clamp(alpha, 0.0, 1.0)
        fused = alpha * data["warped_prev"] + (1.0 - alpha) * data["current"]
        fused = torch.clamp(fused, 0.0, 1.0)
        return fused

    def _compute_losses(
        self,
        fused: torch.Tensor,
        data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        weight = torch.clamp(data["occlusion"], 0.0, 1.0)
        temporal_residual = torch.abs(fused - data["warped_prev"])
        temporal_loss = torch.mean(temporal_residual * weight)

        spatial_loss = torch.mean(torch.abs(fused - data["current"]))

        lap_fused = self._lap(fused)
        lap_prev = self._lap(data["warped_prev"])
        hf_loss = torch.mean(torch.abs(lap_fused - lap_prev) * weight)

        hair_mask = torch.clamp(data["hair_mask"], 0.0, 1.0)
        mask_sum = hair_mask.sum()
        if mask_sum.item() > 1e-6:
            edge_target = 0.5 * (data["current"] + data["warped_prev"])
            edge_loss = torch.sum(torch.abs(fused - edge_target) * hair_mask) / mask_sum
        else:
            edge_loss = torch.tensor(0.0, device=self.cfg.device)

        return {
            "temporal": temporal_loss,
            "spatial": spatial_loss,
            "high_frequency": hf_loss,
            "edge": edge_loss,
        }

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        max_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        self.fusion_net.train()
        if self.cfg.use_uncertainty and not self.cfg.freeze_uncertainty:
            self.uncertainty_net.train()
        else:
            self.uncertainty_net.eval()

        running: Dict[str, List[float]] = {name: [] for name in ("loss", "temporal", "spatial", "high_frequency", "edge")}
        start_time = time.time()

        for step, batch in enumerate(dataloader):
            if max_steps is not None and step >= max_steps:
                break
            prepared = self._prepare_batch(batch)
            fused = self._forward(prepared)
            losses = self._compute_losses(fused, prepared)
            total_loss = (
                self.cfg.loss_weights.temporal * losses["temporal"]
                + self.cfg.loss_weights.spatial * losses["spatial"]
                + self.cfg.loss_weights.high_frequency * losses["high_frequency"]
                + self.cfg.loss_weights.edge * losses["edge"]
            )
            self.optimizer.zero_grad()
            total_loss.backward()
            if self.cfg.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.fusion_net.parameters(), self.cfg.max_grad_norm)
            self.optimizer.step()
            self.global_step += 1

            running["loss"].append(float(total_loss.detach().cpu().item()))
            for name, value in losses.items():
                running[name].append(float(value.detach().cpu().item()))

            if self.cfg.log_interval and (self.global_step % self.cfg.log_interval == 0):
                msg = (
                    f"[epoch {epoch} step {self.global_step}] "
                    f"loss={running['loss'][-1]:.5f} "
                    f"temp={running['temporal'][-1]:.5f} "
                    f"hf={running['high_frequency'][-1]:.5f} "
                    f"edge={running['edge'][-1]:.5f}"
                )
                print(msg, flush=True)

        duration = time.time() - start_time
        summary = {name: float(np.mean(values)) for name, values in running.items() if values}
        summary["seconds"] = duration
        if summary.get("loss", math.inf) < self.best_loss:
            self.best_loss = summary["loss"]
        return summary

    def state_dict(self) -> Dict[str, object]:
        return {
            "fusion_net": self.fusion_net.state_dict(),
            "uncertainty_net": self.uncertainty_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "epoch": self.start_epoch,
        }

    def load_state_dict(self, checkpoint: Dict[str, object]) -> None:
        self.fusion_net.load_state_dict(checkpoint["fusion_net"])  # type: ignore[arg-type]
        self.uncertainty_net.load_state_dict(checkpoint["uncertainty_net"])  # type: ignore[arg-type]
        self.optimizer.load_state_dict(checkpoint["optimizer"])  # type: ignore[arg-type]
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_loss = float(checkpoint.get("best_loss", math.inf))
        self.start_epoch = int(checkpoint.get("epoch", 0))

    def save_checkpoint(self, path: Path, epoch: int) -> None:
        payload = self.state_dict()
        payload["epoch"] = epoch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-supervised training for EC-TSS learned fusion.")
    parser.add_argument("dataset", type=Path, help="Directory with per-sequence frames (subfolders with images).")
    parser.add_argument("model", type=Path, help="ONNX matting model (MODNet, RVM, etc.).")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet", help="Base matting backend.")
    parser.add_argument(
        "--frame-patterns",
        default="*.png,*.jpg,*.jpeg",
        help="Comma-separated glob patterns (relative to each sequence) for locating frames.",
    )
    parser.add_argument("--sequence", action="append", help="Optional glob pattern(s) to limit which sequences to use.")
    parser.add_argument("--pair-gap", type=int, default=1, help="Number of frames between previous and current inputs.")
    parser.add_argument("--frame-step", type=int, default=1, help="Stride when enumerating frame pairs.")
    parser.add_argument(
        "--max-pairs-per-sequence",
        type=int,
        help="Optional cap on the number of training pairs to sample per sequence.",
    )
    parser.add_argument("--limit", type=int, help="Hard limit on the total number of frame pairs (debug helper).")
    parser.add_argument("--frame-height", type=int, help="Resize frames to this height before processing.")
    parser.add_argument("--frame-width", type=int, help="Resize frames to this width before processing.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1, help="Batching across sequences (requires equal sizes).")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers (keep 0 to reuse ONNX session).")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--uncertainty-guidance", type=float, default=0.3)
    parser.add_argument("--flow-mag-normalizer", type=float, default=20.0)
    parser.add_argument("--occlusion-threshold", type=float, default=DEFAULT_OCCLUSION_THRESHOLD)
    parser.add_argument("--temporal-weight", type=float, default=1.0)
    parser.add_argument("--spatial-weight", type=float, default=0.1)
    parser.add_argument("--hf-weight", type=float, default=0.5)
    parser.add_argument("--edge-weight", type=float, default=0.25)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--max-steps-per-epoch", type=int, help="Limit iterations per epoch (debug helper).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/selfsupervised"))
    parser.add_argument("--checkpoint-interval", type=int, default=1, help="Save every N epochs.")
    parser.add_argument("--resume", type=Path, help="Resume from a checkpoint (.pt).")
    parser.add_argument("--providers", nargs="*", help="Optional custom ONNX Runtime providers.")
    parser.add_argument("--downsample-ratio", type=float, default=1.0, help="RVM downsample ratio.")
    parser.add_argument("--input-width", type=int, help="Resize fed to ONNX model width.")
    parser.add_argument("--input-height", type=int, help="Resize fed to ONNX model height.")
    parser.add_argument("--matte-cache", type=Path, help="Optional directory to cache base mattes as .npy files.")
    parser.add_argument("--disable-uncertainty", action="store_true", help="Train fusion weights only.")
    parser.add_argument("--freeze-uncertainty", action="store_true", help="Keep uncertainty net frozen (no optimizer).")
    parser.add_argument("--flow-winsize", type=int, default=15)
    parser.add_argument("--flow-levels", type=int, default=3)
    parser.add_argument("--flow-iterations", type=int, default=3)
    parser.add_argument("--flow-poly-n", type=int, default=5)
    parser.add_argument("--flow-poly-sigma", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _resolve_resize(args: argparse.Namespace) -> Optional[Tuple[int, int]]:
    if (args.frame_height is None) != (args.frame_width is None):
        raise SystemExit("--frame-height and --frame-width must be provided together.")
    if args.frame_height is None:
        return None
    return (args.frame_height, args.frame_width)


def _resolve_input_size(args: argparse.Namespace) -> Optional[Tuple[int, int]]:
    if (args.input_height is None) != (args.input_width is None):
        raise SystemExit("--input-height and --input-width must be provided together.")
    if args.input_height is None:
        return None
    return (args.input_height, args.input_width)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    resize = _resolve_resize(args)
    input_size = _resolve_input_size(args)
    frame_patterns = [pattern.strip() for pattern in args.frame_patterns.split(",")]

    dataset = FramePairDataset(
        dataset_root=args.dataset,
        frame_patterns=frame_patterns,
        sequences=args.sequence,
        pair_gap=args.pair_gap,
        frame_step=args.frame_step,
        max_pairs_per_sequence=args.max_pairs_per_sequence,
        limit=args.limit,
        resize=resize,
    )
    print(f"Discovered {len(dataset)} frame pairs across dataset={args.dataset}", flush=True)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=frame_pair_collate,
        pin_memory=False,
        drop_last=False,
    )

    predictor = MattePredictor(
        backend=args.backend,
        model_path=args.model,
        providers=args.providers,
        input_size=input_size,
        downsample_ratio=args.downsample_ratio,
        cache_dir=args.matte_cache,
    )

    fusion_net = LearnedFusionNetwork()
    uncertainty_net = UncertaintyPredictor()

    cfg = TrainerConfig(
        device=torch.device(args.device),
        learning_rate=args.learning_rate,
        uncertainty_guidance=args.uncertainty_guidance,
        flow_mag_normalizer=args.flow_mag_normalizer,
        occlusion_threshold=args.occlusion_threshold,
        loss_weights=LossWeights(
            temporal=args.temporal_weight,
            spatial=args.spatial_weight,
            high_frequency=args.hf_weight,
            edge=args.edge_weight,
        ),
        log_interval=args.log_interval,
        max_grad_norm=args.max_grad_norm,
        use_uncertainty=not args.disable_uncertainty,
        freeze_uncertainty=args.freeze_uncertainty,
        flow_params={
            "winsize": args.flow_winsize,
            "levels": args.flow_levels,
            "iterations": args.flow_iterations,
            "poly_n": args.flow_poly_n,
            "poly_sigma": args.flow_poly_sigma,
        },
    )
    trainer = SelfSupervisedFusionTrainer(fusion_net, uncertainty_net, predictor, cfg)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=cfg.device)
        trainer.load_state_dict(checkpoint)
        print(f"Resumed from {args.resume} at step={trainer.global_step}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(trainer.start_epoch, args.epochs):
        stats = trainer.train_epoch(dataloader, epoch=epoch, max_steps=args.max_steps_per_epoch)
        summary = " ".join(f"{k}={v:.5f}" for k, v in stats.items() if k != "seconds")
        print(f"[epoch {epoch}] {summary} ({stats.get('seconds', 0.0):.1f}s)", flush=True)
        if (epoch + 1) % args.checkpoint_interval == 0:
            ckpt_path = args.output_dir / f"fusion_selfsup_epoch_{epoch+1}.pt"
            trainer.save_checkpoint(ckpt_path, epoch + 1)
            print(f"Saved checkpoint → {ckpt_path}", flush=True)

    final_ckpt = args.output_dir / "fusion_selfsup_final.pt"
    trainer.save_checkpoint(final_ckpt, args.epochs)
    print(f"Training complete. Final checkpoint → {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
