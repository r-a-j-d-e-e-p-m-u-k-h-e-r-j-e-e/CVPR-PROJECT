"""Shared optical-flow utilities for EC-TSS scripts.

These helpers centralize the Farnebäck flow computation, forward/backward
consistency checks, and motion-edge gating that were previously duplicated
across multiple evaluation/ablation drivers. Keeping them in one place ensures
we use identical parameters whenever we need a flow-only baseline outside the
stabilizer (e.g., metric computation for unstabilized predictions).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

try:  # Optional torch dependency for differentiable warps
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - torch may be unavailable for CPU-only tooling
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

Array = np.ndarray


def compute_farneback_flow(
    prev_gray: Array,
    next_gray: Array,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
    flags: int = 0,
) -> Array:
    """Compute dense Farnebäck optical flow between two grayscale frames."""

    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        flags,
    )


def warp_flow_field(
    field: Array,
    reference_flow: Array,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REFLECT,
) -> Array:
    """Warp a flow (or generic vector) field using a reference forward flow."""

    h, w = reference_flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + reference_flow[..., 0]).astype(np.float32)
    map_y = (grid_y + reference_flow[..., 1]).astype(np.float32)

    if field.ndim == 2:
        return cv2.remap(field, map_x, map_y, interpolation, borderMode=border_mode)

    channels = []
    for c in range(field.shape[2]):
        warped = cv2.remap(field[..., c], map_x, map_y, interpolation, borderMode=border_mode)
        channels.append(warped)
    return np.stack(channels, axis=-1)


def compute_occlusion_mask(
    flow_forward: Array,
    flow_backward: Array,
    threshold: float,
) -> Array:
    """Return a consistency-based occlusion mask (1 = reliable, 0 = occluded)."""

    warped_backward = warp_flow_field(flow_backward, flow_forward)
    consistency = flow_forward + warped_backward
    magnitude = np.linalg.norm(consistency, axis=-1)
    mask = (magnitude < threshold).astype(np.float32)
    return mask


def compute_motion_edge_mask(
    flow_forward: Array,
    current_gray: Array,
    canny_thresholds: Tuple[int, int] = (50, 150),
) -> Array:
    """Heuristic mask that highlights high-motion edges for gating."""

    flow_mag = cv2.magnitude(flow_forward[..., 0], flow_forward[..., 1])
    grad_x = cv2.Sobel(flow_mag, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(flow_mag, cv2.CV_32F, 0, 1, ksize=3)
    flow_edges = cv2.magnitude(grad_x, grad_y)
    flow_edges = cv2.normalize(flow_edges, None, 0.0, 1.0, cv2.NORM_MINMAX)

    canny = cv2.Canny(current_gray.astype(np.uint8), *canny_thresholds)
    canny = cv2.GaussianBlur(canny.astype(np.float32), (5, 5), 0)
    canny = cv2.normalize(canny, None, 0.0, 1.0, cv2.NORM_MINMAX)

    mask = np.clip(np.maximum(flow_edges, canny), 0.0, 1.0)
    return mask.astype(np.float32)


def warp_alpha_tensor(
    alpha: "torch.Tensor",
    flow: "torch.Tensor",
    mode: str = "bilinear",
    padding_mode: str = "border",
    align_corners: bool = True,
) -> "torch.Tensor":
    """Differentiably warp an alpha map using a pixel-domain flow field."""

    if torch is None or F is None:  # pragma: no cover - runtime guard
        raise ImportError("warp_alpha_tensor requires PyTorch to be installed.")
    if alpha.ndim != 4 or flow.ndim != 4:
        raise ValueError("alpha and flow must be 4D tensors (B, C, H, W).")
    if alpha.shape[0] != flow.shape[0]:
        raise ValueError("alpha and flow must have the same batch size.")
    if alpha.shape[2:] != flow.shape[2:]:
        raise ValueError("alpha and flow must share spatial dimensions.")
    if alpha.shape[1] != 1:
        raise ValueError("alpha is expected to have shape (B, 1, H, W).")
    if flow.shape[1] != 2:
        raise ValueError("flow must have shape (B, 2, H, W) with (dx, dy) displacement.")

    b, _, h, w = alpha.shape
    device = alpha.device
    dtype = alpha.dtype
    flow = flow.to(device=device, dtype=dtype)

    if h <= 0 or w <= 0:
        raise ValueError("Spatial dimensions must be positive.")

    ys = torch.linspace(0, h - 1, h, device=device, dtype=dtype)
    xs = torch.linspace(0, w - 1, w, device=device, dtype=dtype)
    base_y = ys.view(h, 1).expand(h, w)
    base_x = xs.view(1, w).expand(h, w)
    base_grid = torch.stack((base_x, base_y), dim=-1)  # (H, W, 2)
    base_grid = base_grid.unsqueeze(0).repeat(b, 1, 1, 1)  # (B, H, W, 2)

    flow_perm = flow.permute(0, 2, 3, 1)
    coords = base_grid + flow_perm
    if w > 1:
        coords_x = 2.0 * coords[..., 0] / (w - 1) - 1.0
    else:
        coords_x = torch.zeros_like(coords[..., 0])
    if h > 1:
        coords_y = 2.0 * coords[..., 1] / (h - 1) - 1.0
    else:
        coords_y = torch.zeros_like(coords[..., 1])
    grid = torch.stack((coords_x, coords_y), dim=-1)

    warped = F.grid_sample(
        alpha,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return warped


__all__ = [
    "compute_farneback_flow",
    "warp_flow_field",
    "compute_occlusion_mask",
    "compute_motion_edge_mask",
    "warp_alpha_tensor",
]
