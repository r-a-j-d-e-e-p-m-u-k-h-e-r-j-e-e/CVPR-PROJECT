#!/usr/bin/env python3
"""Self-supervised training loop for the learned temporal fusion module.

The goal is to fine-tune the (UncertaintyPredictor, LearnedFusionNetwork) pair
so that EC-TSS learns adaptive per-pixel fusion weights that outperform EMA.
This script follows the blueprint outlined in CVPR_TRANSFORMATION_ROADMAP.md:

1.  Obtain per-frame mattes from an ONNX backbone (MODNet/RVM/etc.).
2.  Warp the previous fused matte into the current frame using optical flow.
3.  Predict uncertainty + fusion weights from motion/alignment/appearance cues.
4.  Fuse the warped matte and current matte; apply self-supervised losses:
      - Temporal alignment (FCD surrogate)
      - Edge preservation (gradient consistency)
      - Photometric compositing (confidence-weighted)
      - Flow-residual gating and smoothness regularizers

Notes:
* Ground-truth alpha mattes are NOT required.
* Training expects a directory prepared via scripts/extract_video_sequence.py
  (or any structure accepted by VideoMattingDataset.from_root).
* For production-scale training you should replace Farnebäck flow with RAFT/LiteFlow
  and consider accumulating batches on GPU; this reference implementation aims
  to be simple and readable rather than maximally fast.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from cvpr.src.edge_utils import compute_edge_consistency_gate
from cvpr.src.flow_utils import compute_farneback_flow
from cvpr.src.learned_fusion import LearnedFusionNetwork, UncertaintyPredictor
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.video_dataset import VideoMattingDataset, VideoSequence

Array = np.ndarray


# --------------------------------------------------------------------------------------
# Data utilities
# --------------------------------------------------------------------------------------
def _bgr_to_gray(frame_bgr: Array) -> Array:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if gray.max() > 1.0:
        gray /= 255.0
    return gray


def _normalize_frame(frame_bgr: Array) -> Array:
    frame = frame_bgr.astype(np.float32) / 255.0
    return frame


def _composite(frame: Array, alpha: Array, background_color: Tuple[float, float, float]) -> Array:
    bg = np.ones_like(frame) * np.array(background_color, dtype=np.float32)
    return alpha[..., None] * frame + (1.0 - alpha[..., None]) * bg


def _torch_gradients(tensor: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32, device=tensor.device)
    kernel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32, device=tensor.device)
    kernel_x = kernel_x.unsqueeze(0)
    kernel_y = kernel_y.unsqueeze(0)
    grad_x = F.conv2d(tensor, kernel_x, padding=1)
    grad_y = F.conv2d(tensor, kernel_y, padding=1)
    return torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)


def _warp_scalar(field: Array, flow: Array) -> Array:
    """Warp scalar field using optical flow (forward flow: previous -> current)."""
    h, w = field.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(field.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped


def _flow_magnitude(flow: Array) -> Array:
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


def _convert_to_tensor(array: Array) -> torch.Tensor:
    tensor = torch.from_numpy(array.astype(np.float32))
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.transpose(2, 0, 1).unsqueeze(0)
    else:
        tensor = tensor.unsqueeze(0)
    return tensor


def _warp_prev_to_curr(field: torch.Tensor, flow_bp: Array) -> torch.Tensor:
    """Warp previous field into current frame domain using backward flow (curr -> prev)."""
    if field.ndim != 4:
        raise ValueError("Expected tensor of shape [B,C,H,W].")
    b, _, h, w = field.shape
    flow_t = torch.from_numpy(flow_bp.astype(np.float32)).to(field.device)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, device=field.device, dtype=torch.float32),
        torch.arange(w, device=field.device, dtype=torch.float32),
        indexing="ij",
    )
    x_prev = grid_x + flow_t[..., 0]
    y_prev = grid_y + flow_t[..., 1]
    x_norm = 2.0 * (x_prev / max(w - 1, 1)) - 1.0
    y_norm = 2.0 * (y_prev / max(h - 1, 1)) - 1.0
    grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
    return F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _warp_forward_flow_to_current(flow_pf: Array, flow_bp: Array, device: torch.device) -> torch.Tensor:
    """Align forward flow (prev->curr) to the current grid using backward flow."""
    h, w, _ = flow_bp.shape
    flow_pf_t = torch.from_numpy(flow_pf.astype(np.float32)).to(device)  # [H,W,2] prev grid
    flow_bp_t = torch.from_numpy(flow_bp.astype(np.float32)).to(device)  # [H,W,2] curr grid
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x_prev = grid_x + flow_bp_t[..., 0]
    y_prev = grid_y + flow_bp_t[..., 1]
    x_norm = 2.0 * (x_prev / max(w - 1, 1)) - 1.0
    y_norm = 2.0 * (y_prev / max(h - 1, 1)) - 1.0
    grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)  # [1,H,W,2]
    flow_pf_channels = flow_pf_t.permute(2, 0, 1).unsqueeze(0)  # [1,2,H,W]
    aligned = F.grid_sample(flow_pf_channels, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return aligned.permute(0, 2, 3, 1)  # [1,H,W,2]


def _compute_occlusion_from_consistency(
    flow_pf: Array, flow_bp: Array, device: torch.device, threshold: float = 1.5
) -> Array:
    """Compute occlusion mask via forward-backward consistency in current frame."""
    flow_pf_curr = _warp_forward_flow_to_current(flow_pf, flow_bp, device=device)[0]  # [H,W,2]
    flow_bp_t = torch.from_numpy(flow_bp.astype(np.float32)).to(device)
    consistency = flow_pf_curr + flow_bp_t  # should be ~0 when reliable
    occ = (consistency.norm(dim=-1) > threshold).float().cpu().numpy()
    return occ.astype(np.float32)


# --------------------------------------------------------------------------------------
# Sequence sampler
# --------------------------------------------------------------------------------------
@dataclass
class FrameTriplet:
    prev_frame: Array
    curr_frame: Array
    prev_matte: Array
    curr_matte: Array
    prev_fused: Array
    sequence_id: str


class TemporalSequenceSampler:
    """Iterate over VideoMattingDataset and yield temporal pairs suitable for training."""

    def __init__(
        self,
        dataset: VideoMattingDataset,
        matting_backend,
        max_sequences_per_epoch: Optional[int] = None,
        shuffle_sequences: bool = True,
    ) -> None:
        self.dataset = dataset
        self.matting_backend = matting_backend
        self.max_sequences_per_epoch = max_sequences_per_epoch
        self.shuffle_sequences = shuffle_sequences

    def __iter__(self) -> Iterator[FrameTriplet]:
        sequence_indices = list(range(len(self.dataset)))
        if self.shuffle_sequences:
            random.shuffle(sequence_indices)
        if self.max_sequences_per_epoch is not None:
            sequence_indices = sequence_indices[: self.max_sequences_per_epoch]

        for seq_idx in sequence_indices:
            sequence = self.dataset.sequences[seq_idx]
            sequence_id = f"seq_{seq_idx}_{sequence.name}"
            frames = list(sequence.iter_frames())
            if len(frames) < 2:
                continue
            fused_prev: Optional[Array] = None
            matte_prev: Optional[Array] = None
            frame_prev: Optional[Array] = None

            for idx, sample in enumerate(frames):
                matte_curr = self.matting_backend.predict(sample.image)

                if matte_prev is None:
                    fused_prev = matte_curr.copy()
                    matte_prev = matte_curr.copy()
                    frame_prev = sample.image.copy()
                    continue

                yield FrameTriplet(
                    prev_frame=frame_prev.copy(),
                    curr_frame=sample.image.copy(),
                    prev_matte=matte_prev.copy(),
                    curr_matte=matte_curr.copy(),
                    prev_fused=fused_prev.copy() if fused_prev is not None else matte_prev.copy(),
                    sequence_id=sequence_id,
                )

                matte_prev = matte_curr.copy()
                frame_prev = sample.image.copy()
                fused_prev = fused_prev  # updated externally during training


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the EC-TSS learned fusion head (self-supervised).")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root folder for VideoMattingDataset.")
    parser.add_argument("--model-path", type=Path, required=True, help="ONNX backbone (MODNet/RVM/etc.).")
    parser.add_argument("--model-type", type=str, default="modnet", choices=["modnet", "rvm"], help="Backbone type.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store checkpoints/metrics.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of passes over the dataset.")
    parser.add_argument("--steps-per-epoch", type=int, default=1000, help="Gradient steps per epoch.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW.")
    parser.add_argument("--device", type=str, default="cuda", help="torch device (cuda or cpu).")
    parser.add_argument("--max-sequences-per-epoch", type=int, default=None, help="Optional cap for sequences/epoch.")
    parser.add_argument("--log-interval", type=int, default=50, help="Steps between logging loss values.")
    parser.add_argument("--checkpoint-interval", type=int, default=500, help="Steps between checkpoint saves.")
    parser.add_argument("--background-color", type=float, nargs=3, default=(1.0, 1.0, 1.0), help="RGB background for photometric loss.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit on frames per sequence (0=all).")
    parser.add_argument("--flow-win-size", type=int, default=15, help="Farnebäck window size.")
    parser.add_argument("--flow-levels", type=int, default=3, help="Farnebäck pyramid levels.")
    parser.add_argument("--flow-iterations", type=int, default=3, help="Farnebäck iterations per level.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for reproducibility.")
    return parser


def create_backbone(args: argparse.Namespace):
    config = MattingModelConfig(
        model_path=args.model_path,
        input_size=None,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return create_matting_model(args.model_type, config)


def save_checkpoint(
    path: Path,
    fusion_net: LearnedFusionNetwork,
    uncertainty_net: UncertaintyPredictor,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    payload = {
        "step": step,
        "fusion_state": fusion_net.state_dict(),
        "uncertainty_state": uncertainty_net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = VideoMattingDataset.from_root(args.dataset_root, require_alpha=False)
    backbone = create_backbone(args)
    sampler = TemporalSequenceSampler(dataset, backbone, args.max_sequences_per_epoch)

    fusion_net = LearnedFusionNetwork().to(device)
    uncertainty_net = UncertaintyPredictor().to(device)
    optimizer = torch.optim.AdamW(
        itertools.chain(fusion_net.parameters(), uncertainty_net.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    def compute_losses(sample: FrameTriplet, fused_prev: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
        prev_frame = _normalize_frame(sample.prev_frame)
        curr_frame = _normalize_frame(sample.curr_frame)
        prev_gray = _bgr_to_gray(sample.prev_frame)
        curr_gray = _bgr_to_gray(sample.curr_frame)

        fused_prev_detached = fused_prev.detach()
        flow_forward = compute_farneback_flow(
            prev_gray,
            curr_gray,
            winsize=args.flow_win_size,
            levels=args.flow_levels,
            iterations=args.flow_iterations,
        )
        flow_backward = compute_farneback_flow(
            curr_gray,
            prev_gray,
            winsize=args.flow_win_size,
            levels=args.flow_levels,
            iterations=args.flow_iterations,
        )
        warped_prev_t = _warp_prev_to_curr(fused_prev_detached, flow_backward)
        warped_prev_np = warped_prev_t.detach().cpu().numpy().squeeze()
        flow_mag = _flow_magnitude(flow_backward)
        occlusion = _compute_occlusion_from_consistency(flow_forward, flow_backward, device=device, threshold=1.5)
        prev_gray_t = torch.from_numpy(prev_gray.astype(np.float32))[None, None].to(device)
        curr_gray_t = torch.from_numpy(curr_gray.astype(np.float32))[None, None].to(device)
        warped_prev_gray = _warp_prev_to_curr(prev_gray_t, flow_backward)
        flow_residual = torch.abs(warped_prev_gray - curr_gray_t).squeeze().cpu().numpy()
        edge_gate = compute_edge_consistency_gate(sample.curr_matte, warped_prev_np, curr_gray)
        hf_energy = np.abs(cv2.Laplacian(sample.curr_matte.astype(np.float32), cv2.CV_32F, ksize=3))
        if hf_energy.size:
            hf_energy = cv2.normalize(hf_energy, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # Convert to tensors
        curr_matte_t = _convert_to_tensor(sample.curr_matte).to(device)
        flow_mag_t = _convert_to_tensor(flow_mag).to(device)
        occlusion_t = _convert_to_tensor(occlusion).to(device)
        edge_gate_t = _convert_to_tensor(edge_gate).to(device)
        hf_energy_t = _convert_to_tensor(hf_energy).to(device)
        prev_frame_t = torch.from_numpy(prev_frame.transpose(2, 0, 1)).unsqueeze(0).to(device)
        curr_frame_t = torch.from_numpy(curr_frame.transpose(2, 0, 1)).unsqueeze(0).to(device)

        uncertainty = uncertainty_net(curr_frame_t)
        fusion_weight = fusion_net(
            current=curr_matte_t,
            warped=warped_prev_t,
            flow_mag=flow_mag_t,
            occlusion=occlusion_t,
            edge_gate=edge_gate_t,
            hf_energy=hf_energy_t,
            uncertainty=uncertainty.detach(),
        )
        fusion_weight = fusion_weight.clamp(1e-4, 1.0 - 1e-4)
        fused = fusion_weight * warped_prev_t + (1.0 - fusion_weight) * curr_matte_t
        fused = torch.clamp(fused, 0.0, 1.0)

        # Losses
        flow_residual_t = torch.from_numpy(flow_residual)[None, None].to(device)
        agreement = torch.exp(-2.0 * torch.abs(curr_matte_t - warped_prev_t))
        align_mask = torch.exp(-3.0 * flow_residual_t)
        visibility = (1.0 - occlusion_t)
        temporal_mask = (align_mask * visibility * agreement * (1.0 - edge_gate_t * 0.5)).detach()
        loss_temp = (temporal_mask * torch.abs(fused - warped_prev_t)).mean()
        grad_fused = _torch_gradients(fused)
        grad_curr = _torch_gradients(curr_matte_t)
        loss_edge = ((edge_gate_t.detach()) * torch.abs(grad_fused - grad_curr)).mean()

        prev_frame_warp = _warp_prev_to_curr(prev_frame_t, flow_backward)
        bg_color = fused.new_tensor(args.background_color).view(1, 3, 1, 1)
        comp = fused * prev_frame_warp + (1.0 - fused) * bg_color
        weight_photo = (
            torch.exp(-4.0 * (1.0 - uncertainty.detach())) * (1.0 - occlusion_t)
        ).detach()
        loss_photo = (weight_photo * torch.abs(comp - curr_frame_t)).mean()

        gate_penalty = torch.clamp(flow_residual_t - 0.1, min=0.0)
        loss_gate = (fusion_weight * gate_penalty * (1.0 - occlusion_t)).mean()

        loss_tv = (
            torch.mean(torch.abs(fusion_weight[:, :, :, :-1] - fusion_weight[:, :, :, 1:]))
            + torch.mean(torch.abs(fusion_weight[:, :, :-1, :] - fusion_weight[:, :, 1:, :]))
        )
        loss_bias = 0.001 * torch.mean((fusion_weight - 0.5) ** 2)

        total_loss = (
            1.0 * loss_temp
            + 0.5 * loss_edge
            + 0.3 * loss_photo
            + 0.2 * loss_gate
            + 0.01 * loss_tv
            + loss_bias
        )

        metrics = {
            "loss_temp": loss_temp.item(),
            "loss_edge": loss_edge.item(),
            "loss_photo": loss_photo.item(),
            "loss_gate": loss_gate.item(),
            "loss_tv": loss_tv.item(),
            "loss_bias": loss_bias.item(),
            "w_mean": fusion_weight.mean().item(),
            "w_std": fusion_weight.std().item(),
        }
        return total_loss, metrics, fused.detach()

    global_step = 0
    metrics_log: List[Dict[str, float]] = []

    last_fused: Dict[str, Array] = {}

    for epoch in range(args.epochs):
        sampler_iter = iter(sampler)
        for step in range(args.steps_per_epoch):
            try:
                sample = next(sampler_iter)
            except StopIteration:
                sampler_iter = iter(sampler)
                sample = next(sampler_iter)

            optimizer.zero_grad()
            prev_fused_arr = last_fused.get(sample.sequence_id, sample.prev_fused)
            fused_tensor = _convert_to_tensor(prev_fused_arr).to(device)
            loss, metrics, fused_output = compute_losses(sample, fused_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(itertools.chain(fusion_net.parameters(), uncertainty_net.parameters()), 1.0)
            optimizer.step()

            metrics_log.append({"step": global_step, "loss": loss.item(), **metrics})

            if (global_step + 1) % args.log_interval == 0:
                print(
                    f"[epoch {epoch+1}/{args.epochs}] step {global_step+1}: "
                    f"loss={loss.item():.4f} "
                    f"temp={metrics['loss_temp']:.4f} edge={metrics['loss_edge']:.4f} "
                    f"photo={metrics['loss_photo']:.4f} gate={metrics['loss_gate']:.4f}"
                )

            last_fused[sample.sequence_id] = fused_output.squeeze().cpu().numpy()

            if (global_step + 1) % args.checkpoint_interval == 0:
                ckpt_path = output_dir / f"fusion_checkpoint_step_{global_step+1}.pt"
                save_checkpoint(ckpt_path, fusion_net, uncertainty_net, optimizer, global_step + 1)

            global_step += 1

        # End of epoch checkpoint
        ckpt_path = output_dir / f"fusion_checkpoint_epoch_{epoch+1}.pt"
        save_checkpoint(ckpt_path, fusion_net, uncertainty_net, optimizer, global_step)

    # Save training log
    log_path = output_dir / "training_metrics.json"
    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_log, handle, indent=2)

    final_ckpt = output_dir / "fusion_final.pt"
    save_checkpoint(final_ckpt, fusion_net, uncertainty_net, optimizer, global_step)
    print(f"Training complete. Final checkpoint: {final_ckpt}")


if __name__ == "__main__":
    main()
