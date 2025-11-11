"""Edge-focused utility functions for EC-TSS."""
from __future__ import annotations

from math import pi
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

Array = np.ndarray
PathLike = Union[str, Path]


def compute_edge_consistency_gate(
    current_matte: Array,
    warped_matte: Array,
    frame_gray: Array,
    blur_radius: int = 5,
) -> Array:
    """Estimate where temporal warping disagrees along hair/edge structures.

    The gate is high when (i) the Laplacian responses of the current matte and the
    warped previous matte diverge, or (ii) the RGB frame exhibits strong
    high-frequency evidence (Canny edges / Laplacian response). The returned map
    is normalized to [0, 1] so it can directly modulate confidence/uncertainty.
    """

    if current_matte.ndim != 2 or warped_matte.ndim != 2:
        raise ValueError("compute_edge_consistency_gate expects 2D mattes.")

    matte_current = current_matte.astype(np.float32)
    matte_warped = warped_matte.astype(np.float32)
    frame_gray_f = frame_gray.astype(np.float32)
    if frame_gray_f.max() > 1.0:
        frame_gray_f /= 255.0

    lap_current = cv2.Laplacian(matte_current, cv2.CV_32F, ksize=3)
    lap_warped = cv2.Laplacian(matte_warped, cv2.CV_32F, ksize=3)
    lap_diff = np.abs(lap_current - lap_warped)

    kernel = max(3, blur_radius | 1)
    lap_diff = cv2.GaussianBlur(lap_diff, (kernel, kernel), 0)

    edges = cv2.Canny(frame_gray.astype(np.uint8), 40, 120).astype(np.float32) / 255.0
    edges = cv2.GaussianBlur(edges, (kernel, kernel), 0)

    hi_freq = cv2.Laplacian(frame_gray_f, cv2.CV_32F, ksize=3)
    hi_freq = np.abs(hi_freq)
    if hi_freq.size:
        hi_freq = cv2.normalize(hi_freq, None, 0.0, 1.0, cv2.NORM_MINMAX)

    gate = lap_diff
    gate = np.maximum(gate, edges * 0.5)
    gate = np.maximum(gate, hi_freq * 0.3)

    if gate.size:
        gate = gate - gate.min()
        gate = gate / (gate.max() + 1e-6)

    return np.clip(gate, 0.0, 1.0).astype(np.float32)


def render_edge_gate_overlay(
    frame_bgr: Array,
    edge_gate: Array,
    colormap: int = cv2.COLORMAP_TURBO,
    gate_alpha: float = 0.9,
) -> Array:
    """Render a color overlay that highlights the gate on top of the frame.

    Args:
        frame_bgr: HxWx3 uint8 frame in BGR ordering.
        edge_gate: HxW float map in [0, 1], typically TemporalStabilizer.last_edge_gate.
        colormap: OpenCV colormap applied before blending.
        gate_alpha: Blend factor for how much of the gate heatmap to inject.
    """

    if edge_gate.ndim != 2:
        raise ValueError("edge_gate must be 2D.")
    if frame_bgr.ndim != 3 or frame_bgr.shape[:2] != edge_gate.shape:
        raise ValueError("frame_bgr must align spatially with edge_gate.")

    frame_u8 = frame_bgr.astype(np.uint8)
    gate_norm = np.clip(edge_gate, 0.0, 1.0).astype(np.float32)
    gate_u8 = (gate_norm * 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(gate_u8, colormap).astype(np.float32)

    weight = (gate_alpha * gate_norm)[..., None]
    base = frame_u8.astype(np.float32)
    overlay = base * (1.0 - weight) + heat * weight
    return np.clip(overlay, 0.0, 255.0).astype(np.uint8)


def write_edge_gate_animation(
    frame_paths: Sequence[PathLike],
    destination: Path,
    fps: float = 8.0,
    loop: int = 0,
    max_long_edge: int = 720,
) -> Path:
    """Compress a stack of overlays into an animated GIF for quick inspection.

    Args:
        frame_paths: Iterable of PNG (or similar) overlays saved per frame.
        destination: Output GIF path; parent directories are created automatically.
        fps: Playback rate for the animation.
        loop: GIF loop count (0 = infinite).
        max_long_edge: Optional resize limit to keep GIF payload small.

    Returns:
        Path to the written GIF.
    """

    if not frame_paths:
        raise ValueError("write_edge_gate_animation requires at least one frame path.")
    if fps <= 0:
        raise ValueError("fps must be > 0.")

    sorted_paths = [Path(path) for path in sorted(frame_paths)]
    frames: list[Image.Image] = []
    for path in sorted_paths:
        if not path.is_file():
            continue
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if max_long_edge and max(rgb.size) > max_long_edge:
                scale = max_long_edge / float(max(rgb.size))
                new_size = (
                    max(1, int(round(rgb.width * scale))),
                    max(1, int(round(rgb.height * scale))),
                )
                rgb = rgb.resize(new_size, Image.BICUBIC)
            frames.append(rgb.convert("P", palette=Image.ADAPTIVE))

    if not frames:
        raise ValueError("No readable overlay frames were found.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(int(round(1000.0 / fps)), 1)
    first, *rest = frames
    first.save(
        destination,
        save_all=True,
        append_images=rest,
        format="GIF",
        duration=duration_ms,
        loop=loop,
        optimize=False,
    )
    return destination


def estimate_hairline_mask(
    matte: Array,
    frame_gray: Array,
    *,
    edge_gate: Optional[Array] = None,
    motion_gating: Optional[Array] = None,
    blur_radius: int = 7,
) -> Array:
    """Blend alpha and luminance cues into a fine-scale hair prior."""

    matte_f = matte.astype(np.float32)
    if matte_f.max() > 1.0:
        matte_f /= 255.0
    matte_u8 = np.clip(matte_f * 255.0, 0.0, 255.0).astype(np.uint8)

    matte_edges = cv2.Canny(matte_u8, 30, 110).astype(np.float32) / 255.0
    matte_lap = cv2.Laplacian(matte_f, cv2.CV_32F, ksize=3)
    matte_lap = np.abs(matte_lap)
    if matte_lap.size:
        matte_lap = cv2.normalize(matte_lap, None, 0.0, 1.0, cv2.NORM_MINMAX)

    gray_f = frame_gray.astype(np.float32)
    if gray_f.max() > 1.0:
        gray_f /= 255.0
    gray_lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    gray_hi = np.abs(gray_lap)
    if gray_hi.size:
        gray_hi = cv2.normalize(gray_hi, None, 0.0, 1.0, cv2.NORM_MINMAX)

    hair_mask = np.maximum(matte_edges, matte_lap)
    hair_mask = np.maximum(hair_mask, gray_hi * 0.5)

    if edge_gate is not None:
        hair_mask = np.maximum(hair_mask, np.clip(edge_gate.astype(np.float32), 0.0, 1.0))

    if motion_gating is not None:
        motion_penalty = np.clip(1.0 - motion_gating.astype(np.float32), 0.0, 1.0)
        hair_mask *= motion_penalty

    blur = max(3, int(blur_radius) | 1)
    hair_mask = cv2.GaussianBlur(hair_mask, (blur, blur), 0)
    hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if hair_mask.size:
        hair_mask = cv2.normalize(hair_mask, None, 0.0, 1.0, cv2.NORM_MINMAX)

    return np.clip(hair_mask, 0.0, 1.0).astype(np.float32)


def _gradient_orientation(
    matte: Array,
    ksize: int = 3,
) -> Tuple[Array, Array]:
    """Return gradient orientation (radians) and magnitude."""

    matte_f = matte.astype(np.float32)
    if matte_f.max() > 1.0:
        matte_f /= 255.0

    kernel = max(3, int(ksize) | 1)
    dx = cv2.Sobel(matte_f, cv2.CV_32F, 1, 0, ksize=kernel)
    dy = cv2.Sobel(matte_f, cv2.CV_32F, 0, 1, ksize=kernel)
    orientation = np.arctan2(dy, dx)
    magnitude = np.sqrt(dx * dx + dy * dy)
    return orientation, magnitude


def compute_phase_residual_map(
    current_matte: Array,
    warped_matte: Array,
    *,
    hair_mask: Optional[Array] = None,
    blur_radius: int = 5,
    magnitude_floor: float = 0.02,
) -> Array:
    """Estimate edge-orientation disagreement between frames."""

    if current_matte.shape != warped_matte.shape:
        raise ValueError("compute_phase_residual_map requires matching matte shapes.")

    theta_cur, mag_cur = _gradient_orientation(current_matte)
    theta_prev, mag_prev = _gradient_orientation(warped_matte)
    delta = theta_cur - theta_prev

    # Wrap to [-pi, pi] and fold 180° flips to stay orientation-aware
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    delta = np.abs(delta)
    delta = np.minimum(delta, pi - delta)
    phase = delta / (pi / 2.0 + 1e-6)

    mag = np.minimum(mag_cur, mag_prev)
    if mag.size:
        mag_norm = mag / (mag.max() + 1e-6)
    else:
        mag_norm = np.zeros_like(phase, dtype=np.float32)
    mag_gate = np.clip((mag_norm - magnitude_floor) / (1.0 - magnitude_floor + 1e-6), 0.0, 1.0)

    residual = np.clip(phase, 0.0, 1.0) * mag_gate
    if hair_mask is not None:
        residual *= np.clip(hair_mask.astype(np.float32), 0.0, 1.0)

    kernel = max(3, int(blur_radius) | 1)
    residual = cv2.GaussianBlur(residual, (kernel, kernel), 0)
    if residual.size:
        residual = cv2.normalize(residual, None, 0.0, 1.0, cv2.NORM_MINMAX)
    return np.clip(residual, 0.0, 1.0).astype(np.float32)


__all__ = [
    "compute_edge_consistency_gate",
    "estimate_hairline_mask",
    "render_edge_gate_overlay",
    "write_edge_gate_animation",
]
