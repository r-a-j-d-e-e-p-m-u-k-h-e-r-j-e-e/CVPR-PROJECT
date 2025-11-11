"""Shared optical-flow utilities for evaluation scripts."""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np


_DEFAULT_FARNEBACK_PARAMS: Dict[str, float | int] = {
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}


def compute_farneback_flow(
    prev_gray: np.ndarray,
    current_gray: np.ndarray,
    *,
    overrides: Optional[Dict[str, float | int]] = None,
) -> np.ndarray:
    """Compute dense Farnebäck optical flow with optional parameter overrides."""
    params = _DEFAULT_FARNEBACK_PARAMS.copy()
    if overrides:
        params.update(overrides)
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        current_gray,
        None,
        **params,
    )


def warp_flow_field(flow: np.ndarray, reference_flow: np.ndarray) -> np.ndarray:
    """Warp `flow` into the reference frame described by `reference_flow`."""
    h, w = reference_flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + reference_flow[..., 0]).astype(np.float32)
    map_y = (grid_y + reference_flow[..., 1]).astype(np.float32)
    warped_x = cv2.remap(flow[..., 0], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_y = cv2.remap(flow[..., 1], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.stack([warped_x, warped_y], axis=-1)


def compute_occlusion_mask(
    flow_forward: np.ndarray,
    flow_backward: np.ndarray,
    *,
    threshold: float,
) -> np.ndarray:
    """Forward–backward consistency check to mark occluded pixels (1 = valid)."""
    warped_backward = warp_flow_field(flow_backward, flow_forward)
    consistency = flow_forward + warped_backward
    magnitude = np.linalg.norm(consistency, axis=-1)
    return (magnitude < threshold).astype(np.float32)


def compute_motion_edge_mask(flow_forward: np.ndarray, current_gray: np.ndarray) -> np.ndarray:
    """Edge-aware mask that mixes motion (flow) edges with image gradients."""
    flow_mag = cv2.magnitude(flow_forward[..., 0], flow_forward[..., 1])
    flow_grad_x = cv2.Sobel(flow_mag, cv2.CV_32F, 1, 0, ksize=3)
    flow_grad_y = cv2.Sobel(flow_mag, cv2.CV_32F, 0, 1, ksize=3)
    flow_edge = cv2.magnitude(flow_grad_x, flow_grad_y)
    flow_edge = cv2.normalize(flow_edge, None, 0.0, 1.0, cv2.NORM_MINMAX)

    img_edges = cv2.Canny(current_gray.astype(np.uint8), 50, 150)
    img_edges = cv2.GaussianBlur(img_edges.astype(np.float32), (5, 5), 0)
    img_edges = cv2.normalize(img_edges, None, 0.0, 1.0, cv2.NORM_MINMAX)

    return np.clip(np.maximum(flow_edge, img_edges), 0.0, 1.0)


__all__ = [
    "compute_farneback_flow",
    "compute_motion_edge_mask",
    "compute_occlusion_mask",
    "warp_flow_field",
]
