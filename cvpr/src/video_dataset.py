"""Video dataset helpers for temporal matting evaluation."""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .edge_utils import compute_edge_consistency_gate
from .dataset import (
    MattingSample,
    load_alpha,
    load_frame_paths,
    load_image,
    load_image_pair_paths,
)
from .flow_utils import (
    compute_farneback_flow,
    compute_occlusion_mask,
    warp_flow_field,
)

Array = np.ndarray
MatteProvider = Callable[[str, Path, Array], Optional[Array]]


@dataclass
class VideoTriplet:
    """Convenience container for (t-1, t, t+1) frames."""

    previous: MattingSample
    current: MattingSample
    nxt: MattingSample


@dataclass
class VideoSequence:
    """A single video sequence with paired RGB frames and optional mattes."""

    name: str
    pairs: List[Tuple[Path, Optional[Path]]]

    def __len__(self) -> int:
        return len(self.pairs)

    def iter_frames(self) -> Iterator[MattingSample]:
        for image_path, alpha_path in self.pairs:
            yield MattingSample(
                image_path=image_path,
                alpha_path=alpha_path,
                image=load_image(image_path),
                alpha=load_alpha(alpha_path) if alpha_path is not None else None,
            )

    def iter_triplets(self) -> Iterator[VideoTriplet]:
        samples = list(self.iter_frames())
        for i in range(1, len(samples) - 1):
            yield VideoTriplet(previous=samples[i - 1], current=samples[i], nxt=samples[i + 1])

    def compute_flows(
        self,
        cache_dir: Optional[Path] = None,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
) -> List[Array]:
        """Compute forward optical flow for consecutive frame pairs."""

        flows: List[Array] = []
        cache_dir = Path(cache_dir) if cache_dir else None
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

        prev_gray: Optional[Array] = None
        prev_idx = None
        for idx, sample in enumerate(self.iter_frames()):
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                if cache_dir:
                    flow_path = cache_dir / f"{self.name}_{prev_idx:05d}_{idx:05d}.npy"
                    if flow_path.exists():
                        flows.append(np.load(flow_path))
                        prev_gray = gray
                        prev_idx = idx
                        continue
                flow = compute_farneback_flow(
                    prev_gray,
                    gray,
                    pyr_scale=pyr_scale,
                    levels=levels,
                    winsize=winsize,
                    iterations=iterations,
                    poly_n=poly_n,
                    poly_sigma=poly_sigma,
                )
                flows.append(flow)
                if cache_dir:
                    np.save(flow_path, flow)
            prev_gray = gray
            prev_idx = idx
        return flows


@dataclass
class VideoMattingDataset:
    """Collection of video sequences prepared for evaluation."""

    root: Path
    sequences: List[VideoSequence]

    @classmethod
    def from_root(
        cls,
        dataset_root: Path,
        image_dir: str = "images",
        alpha_dir: Optional[str] = "alpha",
        require_alpha: bool = True,
        extensions: Sequence[str] = (".png", ".jpg", ".jpeg"),
    ) -> "VideoMattingDataset":
        dataset_root = Path(dataset_root)
        sequences: List[VideoSequence] = []
        for sequence_dir in sorted(dataset_root.iterdir()):
            if not sequence_dir.is_dir():
                continue
            try:
                if require_alpha:
                    if not alpha_dir:
                        raise ValueError("alpha_dir must be provided when require_alpha=True.")
                    pairs = load_image_pair_paths(sequence_dir, image_dir, alpha_dir, extensions)
                else:
                    frames = load_frame_paths(sequence_dir, image_dir, extensions)
                    pairs = [(frame, None) for frame in frames]
            except (FileNotFoundError, ValueError):
                continue
            if not pairs:
                continue
            sequences.append(VideoSequence(name=sequence_dir.name, pairs=pairs))
        if not sequences:
            raise FileNotFoundError("No valid video sequences found in dataset")
        return cls(root=dataset_root, sequences=sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def __iter__(self) -> Iterator[VideoSequence]:
        return iter(self.sequences)


@dataclass
class TemporalPair:
    """Container with all ingredients needed for temporal training."""

    sequence: str
    current_index: int
    frame_prev: Array  # BGR uint8
    frame_curr: Array  # BGR uint8
    frame_prev_path: Path
    frame_curr_path: Path
    alpha_prev: Optional[Array]  # float32 in [0, 1]
    alpha_curr: Optional[Array]  # float32 in [0, 1]
    prev_gray: Array  # float32 in [0, 1]
    curr_gray: Array  # float32 in [0, 1]
    flow_prev_to_curr: Array  # float32, shape (H, W, 2)
    flow_curr_to_prev: Array  # float32, shape (H, W, 2)
    flow_magnitude: Array  # float32, shape (H, W, 1)
    occlusion_mask: Array  # float32 in [0, 1], shape (H, W, 1)
    warped_alpha_prev: Optional[Array]  # float32 in [0, 1], shape (H, W)
    edge_gate: Optional[Array] = None
    hf_energy_proxy: Optional[Array] = None


def _compute_hf_energy_proxy(
    current_matte: Array,
    warped_prev: Array,
    occlusion: Optional[Array],
    edge_gate: Optional[Array],
    *,
    blur: int = 3,
    iqr_scale: float = 2.5,
) -> Optional[Array]:
    """Robustly normalize high-frequency energy for temporal cues."""

    current = np.nan_to_num(current_matte.astype(np.float32), nan=0.0)
    prev = np.nan_to_num(warped_prev.astype(np.float32), nan=0.0)
    diff = current - prev

    laplacian = cv2.Laplacian(diff, cv2.CV_32F, ksize=3)
    hf_energy = np.square(laplacian)
    blur = max(1, int(blur))
    blur = blur + 1 if blur % 2 == 0 else blur
    hf_energy = cv2.GaussianBlur(hf_energy, (blur, blur), 0)

    finite = hf_energy[np.isfinite(hf_energy)]
    if finite.size == 0:
        return None

    median = float(np.median(finite))
    q1 = float(np.percentile(finite, 25.0))
    q3 = float(np.percentile(finite, 75.0))
    iqr = max(q3 - q1, 1e-6)
    scale = max(iqr * float(iqr_scale), 1e-6)
    normalized = (hf_energy - median) / scale
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)

    if occlusion is not None:
        occ = np.clip(occlusion.astype(np.float32), 0.0, 1.0)
        if occ.ndim == 3 and occ.shape[-1] == 1:
            occ = occ[..., 0]
        normalized *= occ

    if edge_gate is not None:
        gate = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
        normalized *= gate

    normalized = cv2.GaussianBlur(normalized, (blur, blur), 0)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


class TemporalPairStream:
    """Yield temporally adjacent pairs with cached optical flow metadata."""

    def __init__(
        self,
        dataset: VideoMattingDataset,
        *,
        cache_root: Optional[Path] = None,
        backend_tag: str = "default",
        cache_flows: bool = True,
        occlusion_threshold: float = 1.5,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        max_pairs: Optional[int] = None,
        matte_provider: Optional[MatteProvider] = None,
    ) -> None:
        self.dataset = dataset
        self.cache_flows = cache_flows
        self.occlusion_threshold = float(occlusion_threshold)
        self.flow_params = dict(
            pyr_scale=pyr_scale,
            levels=levels,
            winsize=winsize,
            iterations=iterations,
            poly_n=poly_n,
            poly_sigma=poly_sigma,
        )
        self.max_pairs = max_pairs if max_pairs is None else max(0, int(max_pairs))
        self.matte_provider = matte_provider

        backend_tag = backend_tag.strip().lower() or "default"
        backend_tag = backend_tag.replace(" ", "_")
        dataset_root = Path(dataset.root).resolve()
        dataset_hash = hashlib.sha1(str(dataset_root).encode("utf-8")).hexdigest()[:10]

        default_cache_root = Path(__file__).resolve().parents[1] / "results" / "flow_cache"
        cache_root = Path(cache_root) if cache_root is not None else default_cache_root
        self.cache_root = cache_root / f"{dataset_hash}_{backend_tag}"
        if self.cache_flows:
            self.cache_root.mkdir(parents=True, exist_ok=True)

    def __iter__(self) -> Iterator[TemporalPair]:
        """Iterate over temporally adjacent pairs from all sequences."""

        emitted = 0
        for sequence in self.dataset:
            prev_sample: Optional[MattingSample] = None
            prev_gray: Optional[Array] = None
            prev_alpha: Optional[Array] = None
            prev_index: Optional[int] = None

            for idx, sample in enumerate(sequence.iter_frames()):
                frame_bgr = sample.image
                frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                frame_gray_f = frame_gray.astype(np.float32)
                if frame_gray_f.max() > 1.0:
                    frame_gray_f /= 255.0

                alpha = None
                if sample.alpha is not None:
                    alpha = sample.alpha.astype(np.float32)
                    if alpha.size and alpha.max() > 1.0:
                        alpha /= 255.0
                    alpha = np.clip(alpha, 0.0, 1.0)
                elif self.matte_provider is not None:
                    predicted = self.matte_provider(sequence.name, sample.image_path, frame_bgr)
                    if predicted is not None:
                        alpha = predicted.astype(np.float32)
                        if alpha.size and alpha.max() > 1.0:
                            alpha /= 255.0
                        alpha = np.clip(alpha, 0.0, 1.0)

                if prev_sample is None:
                    prev_sample = sample
                    prev_gray = frame_gray_f
                    prev_alpha = alpha
                    prev_index = idx
                    continue

                if prev_gray is None or prev_index is None:
                    prev_sample = sample
                    prev_gray = frame_gray_f
                    prev_alpha = alpha
                    prev_index = idx
                    continue

                flow_prev_to_curr = self._load_flow(
                    sequence.name,
                    prev_index,
                    idx,
                    prev_gray,
                    frame_gray_f,
                )
                flow_curr_to_prev = self._load_flow(
                    sequence.name,
                    idx,
                    prev_index,
                    frame_gray_f,
                    prev_gray,
                )
                occlusion = compute_occlusion_mask(
                    flow_prev_to_curr,
                    flow_curr_to_prev,
                    self.occlusion_threshold,
                )
                if occlusion.ndim == 2:
                    occlusion = occlusion[..., None]
                warped_alpha_prev = None
                if prev_alpha is not None:
                    warped_alpha_prev = warp_flow_field(prev_alpha, flow_prev_to_curr)
                    warped_alpha_prev = np.clip(warped_alpha_prev, 0.0, 1.0).astype(np.float32)

                edge_gate = None
                hf_energy_proxy = None
                if warped_alpha_prev is not None and alpha is not None:
                    edge_gate = compute_edge_consistency_gate(alpha, warped_alpha_prev, frame_gray)
                    hf_energy_proxy = _compute_hf_energy_proxy(
                        alpha,
                        warped_alpha_prev,
                        occlusion,
                        edge_gate,
                    )

                flow_mag = np.linalg.norm(flow_prev_to_curr, axis=-1, keepdims=True).astype(np.float32)
                pair = TemporalPair(
                    sequence=sequence.name,
                    current_index=idx,
                    frame_prev=prev_sample.image,
                    frame_curr=frame_bgr,
                    frame_prev_path=prev_sample.image_path,
                    frame_curr_path=sample.image_path,
                    alpha_prev=prev_alpha,
                    alpha_curr=alpha,
                    prev_gray=prev_gray,
                    curr_gray=frame_gray_f,
                    flow_prev_to_curr=flow_prev_to_curr,
                    flow_curr_to_prev=flow_curr_to_prev,
                    flow_magnitude=flow_mag,
                    occlusion_mask=np.clip(occlusion, 0.0, 1.0).astype(np.float32),
                    warped_alpha_prev=warped_alpha_prev,
                    edge_gate=edge_gate,
                    hf_energy_proxy=hf_energy_proxy,
                )

                yield pair
                emitted += 1
                if self.max_pairs is not None and emitted >= self.max_pairs:
                    return

                prev_sample = sample
                prev_gray = frame_gray_f
                prev_alpha = alpha
                prev_index = idx

    def _flow_cache_path(self, sequence_name: str, src_index: int, dst_index: int) -> Path:
        filename = f"{src_index:05d}_{dst_index:05d}.npy"
        return self.cache_root / sequence_name / filename

    def _load_flow(
        self,
        sequence_name: str,
        src_index: int,
        dst_index: int,
        src_gray: Array,
        dst_gray: Array,
    ) -> Array:
        if self.cache_flows:
            flow_path = self._flow_cache_path(sequence_name, src_index, dst_index)
            if flow_path.exists():
                return np.load(flow_path, allow_pickle=False).astype(np.float32)

        flow = compute_farneback_flow(
            src_gray,
            dst_gray,
            **self.flow_params,
        ).astype(np.float32)

        if self.cache_flows:
            flow_path = self._flow_cache_path(sequence_name, src_index, dst_index)
            flow_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(flow_path, flow)

        return flow


__all__ = [
    "VideoMattingDataset",
    "VideoSequence",
    "VideoTriplet",
    "TemporalPair",
    "TemporalPairStream",
]
