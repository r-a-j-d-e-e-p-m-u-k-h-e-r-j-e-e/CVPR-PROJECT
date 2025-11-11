"""Evaluation metrics for matting models."""
from __future__ import annotations

import csv
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set

import cv2
import numpy as np

from .edge_utils import compute_phase_residual_map

Array = np.ndarray

EDGE_MEMORY_CONF_THRESHOLD = 0.6


def _safe_percentile(values: Array, percentile: float) -> float:
    """Return percentile for non-empty arrays, otherwise NaN."""

    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return float("nan")
    pct = float(np.clip(percentile, 0.0, 100.0))
    return float(np.percentile(arr, pct))


def _burst_ratio(tail_value: float, mean_value: float) -> float:
    """Ratio between a tail statistic (e.g., p95) and the mean."""

    if not np.isfinite(tail_value) or not np.isfinite(mean_value):
        return float("nan")
    if abs(mean_value) < 1e-6:
        return float("nan")
    return float(tail_value / mean_value)


def _edge_saliency_map(
    alpha: Array,
    sobel_ksize: int = 3,
    blur_ksize: int = 5,
) -> Array:
    """Return a normalized edge saliency mask derived from matte gradients."""

    alpha_norm = _ensure_float(alpha)
    sobel_ksize = max(1, int(sobel_ksize))
    if sobel_ksize % 2 == 0:
        sobel_ksize += 1
    grad_x = cv2.Sobel(alpha_norm, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    grad_y = cv2.Sobel(alpha_norm, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    blur_ksize = max(1, int(blur_ksize))
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    if blur_ksize > 1:
        magnitude = cv2.GaussianBlur(magnitude, (blur_ksize, blur_ksize), sigmaX=0.0)

    max_val = float(np.max(magnitude))
    if max_val < 1e-6:
        return np.zeros_like(magnitude, dtype=np.float32)
    return (magnitude / max_val).astype(np.float32)


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def _ensure_float(alpha: Array) -> Array:
    alpha = alpha.astype(np.float32)
    if alpha.max() > 1.0:
        alpha /= 255.0
    return np.clip(alpha, 0.0, 1.0)


def sum_absolute_difference(pred: Array, target: Array) -> float:
    pred = _ensure_float(pred)
    target = _ensure_float(target)
    return float(np.sum(np.abs(pred - target)))


def _auto_trimap(alpha: Array, fg_threshold: float = 0.95, bg_threshold: float = 0.05) -> Array:
    alpha = _ensure_float(alpha)
    trimap = np.full(alpha.shape, 128, dtype=np.uint8)
    trimap[alpha <= bg_threshold] = 0
    trimap[alpha >= fg_threshold] = 255
    return trimap


def _largest_connected_component(mask: Array) -> Array:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(mask)
    if num_labels <= 1:
        return mask.astype(bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    if counts.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    largest = counts.argmax()
    return labels == largest


def _connectivity_map(alpha: Array, trimap: Array, step: float = 0.1) -> Array:
    alpha = _ensure_float(alpha)
    trimap = trimap.astype(np.uint8)
    fg_mask = trimap == 255
    bg_mask = trimap == 0

    levels = np.arange(0.0, 1.0 + step, step, dtype=np.float32)
    connected = fg_mask.astype(bool)
    l_map = np.full(alpha.shape, -1.0, dtype=np.float32)
    l_map[fg_mask] = 1.0

    for level in reversed(levels):
        threshold_mask = alpha >= level
        threshold_mask &= ~bg_mask
        if not np.any(threshold_mask):
            continue
        cc_mask = _largest_connected_component(threshold_mask)
        connected |= cc_mask
        update_mask = (l_map < 0.0) & connected
        l_map[update_mask] = level

    l_map[l_map < 0.0] = 0.0
    phi = 1.0 - alpha + l_map
    return np.clip(phi, 0.0, 1.0)


def foreground_connectivity_error(
    pred: Array, target: Array, trimap: Optional[Array] = None
) -> float:
    pred = _ensure_float(pred)
    target = _ensure_float(target)
    if trimap is None:
        trimap = _auto_trimap(target)
    trimap = trimap.astype(np.uint8)
    unknown = trimap == 128
    if not np.any(unknown):
        return 0.0

    phi_pred = _connectivity_map(pred, trimap)
    phi_target = _connectivity_map(target, trimap)
    diff = np.abs(phi_pred - phi_target)
    return float(np.sum(diff[unknown]))


def high_frequency_trimap_error(
    pred: Array, target: Array, trimap: Optional[Array] = None
) -> float:
    pred = _ensure_float(pred)
    target = _ensure_float(target)
    if trimap is None:
        trimap = _auto_trimap(target)
    trimap = trimap.astype(np.uint8)
    unknown = trimap == 128
    if not np.any(unknown):
        return 0.0

    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    kernel_y = kernel_x.T
    pred_dx = cv2.filter2D(pred, -1, kernel_x)
    pred_dy = cv2.filter2D(pred, -1, kernel_y)
    target_dx = cv2.filter2D(target, -1, kernel_x)
    target_dy = cv2.filter2D(target, -1, kernel_y)
    pred_grad = np.sqrt(pred_dx**2 + pred_dy**2)
    target_grad = np.sqrt(target_dx**2 + target_dy**2)
    diff = np.abs(pred_grad - target_grad)
    return float(np.mean(diff[unknown]))


def mean_iou(pred: Array, target: Array, threshold: float = 0.5) -> float:
    pred_bin = (_ensure_float(pred) >= threshold).astype(np.uint8)
    target_bin = (_ensure_float(target) >= threshold).astype(np.uint8)
    intersection = np.logical_and(pred_bin, target_bin).sum()
    union = np.logical_or(pred_bin, target_bin).sum()
    return float(intersection / union) if union else 1.0


def mse(pred: Array, target: Array) -> float:
    pred = _ensure_float(pred)
    target = _ensure_float(target)
    return float(np.mean((pred - target) ** 2))


def _warp_with_flow(array: Array, flow: Array) -> Array:
    h, w = array.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    return cv2.remap(array, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def flow_occlusion_weight_map(
    flow_forward: Array,
    flow_backward: Array,
    *,
    alpha: float = 0.01,
    beta: float = 0.5,
) -> Array:
    """
    Estimate a *reliability* mask via forward-backward flow consistency.

    The returned mask is in [0, 1] where 1 denotes pixels whose forward/backward
    flows agree (high confidence) and 0 marks severe occlusions/disocclusions.
    """

    forward = flow_forward.astype(np.float32)
    backward = flow_backward.astype(np.float32)
    if forward.shape[:2] != backward.shape[:2]:
        raise ValueError("Forward/backward flows must share the same spatial resolution.")

    warped_backward_x = _warp_with_flow(backward[..., 0], forward)
    warped_backward_y = _warp_with_flow(backward[..., 1], forward)
    warped_backward = np.stack([warped_backward_x, warped_backward_y], axis=-1)

    fb_sum = forward + warped_backward
    fb_norm = np.linalg.norm(fb_sum, axis=-1)
    forward_norm = np.linalg.norm(forward, axis=-1)
    backward_norm = np.linalg.norm(warped_backward, axis=-1)
    threshold = alpha * (forward_norm + backward_norm) + beta

    excess = np.clip(fb_norm - threshold, 0.0, None)
    max_excess = float(np.max(excess))
    if max_excess > 1e-6:
        excess /= max_excess
    normalized = np.clip(excess, 0.0, 1.0).astype(np.float32)
    return 1.0 - normalized


def flow_compensated_delta(
    previous: Array,
    current: Array,
    flow_forward: Array,
    weight: Optional[Array] = None,
) -> float:
    """L1 residual between consecutive mattes after warping with optical flow."""

    prev = _ensure_float(previous)
    curr = _ensure_float(current)
    warped_prev = _warp_with_flow(prev, flow_forward.astype(np.float32))
    residual = np.abs(curr - warped_prev)

    if weight is None:
        return float(np.mean(residual))

    weight_f = np.clip(weight.astype(np.float32), 0.0, 1.0)
    denom = float(weight_f.sum() + 1e-6)
    return float((residual * weight_f).sum() / denom)


def edge_weighted_flow_delta(
    previous: Array,
    current: Array,
    flow_forward: Array,
    *,
    weight: Optional[Array] = None,
    sobel_ksize: int = 3,
    blur_ksize: int = 5,
) -> float:
    """Edge-aware flow-compensated delta that upweights hairline/edge pixels."""

    edge_weight = weight
    if edge_weight is None:
        edge_weight = _edge_saliency_map(current, sobel_ksize=sobel_ksize, blur_ksize=blur_ksize)
    else:
        edge_weight = np.clip(weight.astype(np.float32), 0.0, 1.0)
    return flow_compensated_delta(previous, current, flow_forward, weight=edge_weight)


def edge_weighted_high_frequency_temporal_energy(
    previous: Array,
    current: Array,
    flow_forward: Optional[Array] = None,
    *,
    weight: Optional[Array] = None,
    sobel_ksize: int = 3,
    blur_ksize: int = 5,
    laplacian_ksize: int = 3,
) -> float:
    """Edge-aware HFTE that emphasizes shimmer along matte boundaries."""

    edge_weight = weight
    if edge_weight is None:
        edge_weight = _edge_saliency_map(current, sobel_ksize=sobel_ksize, blur_ksize=blur_ksize)
    else:
        edge_weight = np.clip(weight.astype(np.float32), 0.0, 1.0)
    return high_frequency_temporal_energy(
        previous,
        current,
        flow_forward,
        weight=edge_weight,
        laplacian_ksize=laplacian_ksize,
    )


def edge_orientation_jitter(
    previous: Array,
    current: Array,
    flow_forward: Optional[Array] = None,
    *,
    weight: Optional[Array] = None,
    sobel_ksize: int = 3,
    epsilon: float = 1e-6,
) -> float:
    """
    Temporal edge-orientation jitter computed from gradient cosine similarity.

    Aligns the previous matte with optical flow, measures Sobel gradient orientations,
    and returns 1 - cos(theta) averaged over edge-confident pixels. Lower values
    indicate edges that keep their phase/alignment frame-to-frame.
    """

    prev = _ensure_float(previous)
    curr = _ensure_float(current)
    if flow_forward is not None:
        prev = _warp_with_flow(prev, flow_forward.astype(np.float32))

    sobel_ksize = max(1, int(sobel_ksize))
    if sobel_ksize % 2 == 0:
        sobel_ksize += 1

    prev_dx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    prev_dy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
    curr_dx = cv2.Sobel(curr, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    curr_dy = cv2.Sobel(curr, cv2.CV_32F, 0, 1, ksize=sobel_ksize)

    dot = prev_dx * curr_dx + prev_dy * curr_dy
    prev_mag = np.sqrt(prev_dx**2 + prev_dy**2)
    curr_mag = np.sqrt(curr_dx**2 + curr_dy**2)
    denom = prev_mag * curr_mag + epsilon
    cos_sim = np.clip(dot / denom, -1.0, 1.0)
    orientation_error = 1.0 - cos_sim

    grad_confidence = prev_mag * curr_mag
    if weight is not None:
        weight_f = np.clip(weight.astype(np.float32), 0.0, 1.0)
        combined_weight = grad_confidence * weight_f
    else:
        combined_weight = grad_confidence

    weight_sum = float(combined_weight.sum())
    if weight_sum < epsilon:
        return float(np.mean(orientation_error))
    return float((orientation_error * combined_weight).sum() / (weight_sum + epsilon))


def phase_residual_energy(
    previous: Array,
    current: Array,
    flow_forward: Optional[Array] = None,
    *,
    hair_mask: Optional[Array] = None,
    weight: Optional[Array] = None,
    blur_radius: int = 5,
    magnitude_floor: float = 0.02,
) -> float:
    """Averaged phase residual (orientation disagreement) between aligned mattes."""

    prev = _ensure_float(previous)
    curr = _ensure_float(current)
    if flow_forward is not None:
        prev = _warp_with_flow(prev, flow_forward.astype(np.float32))

    residual_map = compute_phase_residual_map(
        current_matte=curr,
        warped_matte=prev,
        hair_mask=hair_mask,
        blur_radius=blur_radius,
        magnitude_floor=magnitude_floor,
    )
    if weight is None:
        return float(np.mean(residual_map))

    weight_f = np.clip(weight.astype(np.float32), 0.0, 1.0)
    denom = float(weight_f.sum() + 1e-6)
    return float((residual_map * weight_f).sum() / denom)


def high_frequency_temporal_energy(
    previous: Array,
    current: Array,
    flow_forward: Optional[Array] = None,
    weight: Optional[Array] = None,
    laplacian_ksize: int = 3,
) -> float:
    """High-frequency energy of the temporal residual (HFTE)."""

    prev = _ensure_float(previous)
    curr = _ensure_float(current)
    if flow_forward is not None:
        prev = _warp_with_flow(prev, flow_forward.astype(np.float32))

    residual = curr - prev
    laplacian = cv2.Laplacian(residual.astype(np.float32), cv2.CV_32F, ksize=laplacian_ksize)
    hf_energy = np.square(laplacian)

    if weight is None:
        return float(np.mean(hf_energy))

    weight_f = np.clip(weight.astype(np.float32), 0.0, 1.0)
    denom = float(weight_f.sum() + 1e-6)
    return float((hf_energy * weight_f).sum() / denom)


def flow_compensated_temporal_error(
    current: Array,
    previous: Array,
    flow_forward: Array,
    occlusion: Optional[Array] = None,
    motion_mask: Optional[Array] = None,
) -> float:
    """Mean absolute residual after warping the previous matte using flow."""

    current_f = _ensure_float(current)
    previous_f = _ensure_float(previous)
    warped_prev = _warp_with_flow(previous_f, flow_forward.astype(np.float32))

    diff = np.abs(current_f - warped_prev)
    weight = np.ones_like(diff, dtype=np.float32)
    if occlusion is not None:
        weight *= occlusion.astype(np.float32)
    if motion_mask is not None:
        weight *= 1.0 - np.clip(motion_mask.astype(np.float32), 0.0, 1.0)

    weighted = diff * weight
    denom = float(weight.sum() + 1e-6)
    return float(weighted.sum() / denom)


def hairline_edge_mask(alpha: Array, image: Optional[Array] = None) -> Array:
    """Create a mask that highlights fine hairline structures."""

    alpha_u8 = (_ensure_float(alpha) * 255.0).astype(np.uint8)
    edges = cv2.Canny(alpha_u8, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

    if image is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        detail = np.abs(lap)
        detail = cv2.normalize(detail, None, 0.0, 1.0, cv2.NORM_MINMAX)
        hair_mask = (edges > 0) & (detail > 0.2)
    else:
        hair_mask = edges > 0

    hair_mask = cv2.morphologyEx(hair_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return hair_mask.astype(bool)


def boundary_edge_mask(
    alpha: Array,
    image: Optional[Array] = None,
    alpha_grad_threshold: float = 0.08,
    image_grad_threshold: float = 0.12,
) -> Array:
    """Highlight matte boundaries with strong alpha + image gradients."""

    alpha_f = _ensure_float(alpha)
    grad_x = cv2.Sobel(alpha_f, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(alpha_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    edge_mask = grad_mag > alpha_grad_threshold

    if image is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        lap_norm = np.abs(lap)
        if lap_norm.max() > 0:
            lap_norm /= lap_norm.max()
        edge_mask &= lap_norm > image_grad_threshold

    kernel = np.ones((3, 3), np.uint8)
    edge_mask = cv2.morphologyEx(edge_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    edge_mask = cv2.dilate(edge_mask, kernel, iterations=1)
    return edge_mask.astype(bool)


def hairline_edge_stability(mattes: Sequence[Array], mask: Array) -> float:
    """Temporal standard deviation restricted to hairline edges."""

    if not mattes:
        return 0.0
    mask_bool = mask.astype(bool)
    stacked = np.stack([_ensure_float(m) for m in mattes], axis=0)
    if stacked.ndim == 3:
        values = stacked[:, mask_bool]
    else:  # already sampled
        values = stacked
    if values.size == 0:
        return 0.0
    std = np.std(values, axis=0)
    return float(np.mean(std))


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

@dataclass
class MetricResult:
    sad: float
    conn: float
    hf_trimap: float
    mse: float
    miou: float


@dataclass
class MetricsAccumulator:
    """Accumulate per-sample metrics and compute dataset means."""

    sad: List[float] = field(default_factory=list)
    conn: List[float] = field(default_factory=list)
    hf_trimap: List[float] = field(default_factory=list)
    mse: List[float] = field(default_factory=list)
    miou: List[float] = field(default_factory=list)
    temporal_fcd: Dict[str, List[float]] = field(default_factory=dict)
    temporal_hfte: Dict[str, List[float]] = field(default_factory=dict)
    temporal_fcd_hair: Dict[str, List[float]] = field(default_factory=dict)
    temporal_hfte_hair: Dict[str, List[float]] = field(default_factory=dict)
    temporal_indices: Dict[str, List[int]] = field(default_factory=dict)
    temporal_gate_mean: Dict[str, List[float]] = field(default_factory=dict)
    temporal_gate_hair: Dict[str, List[float]] = field(default_factory=dict)
    temporal_hf_energy_mean: Dict[str, List[float]] = field(default_factory=dict)
    temporal_hf_energy_hair: Dict[str, List[float]] = field(default_factory=dict)
    temporal_tether_mean: Dict[str, List[float]] = field(default_factory=dict)
    temporal_tether_abs: Dict[str, List[float]] = field(default_factory=dict)
    temporal_spectral_energy: Dict[str, List[float]] = field(default_factory=dict)
    temporal_spectral_suppression: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_delta: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_delta_face: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_gain: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_gain_face: Dict[str, List[float]] = field(default_factory=dict)
    temporal_face_ratio: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_drift_pre: Dict[str, List[float]] = field(default_factory=dict)
    temporal_exposure_drift_post: Dict[str, List[float]] = field(default_factory=dict)
    temporal_stress: Dict[str, List[float]] = field(default_factory=dict)
    temporal_stress_fcd: Dict[str, List[float]] = field(default_factory=dict)
    temporal_stress_hf: Dict[str, List[float]] = field(default_factory=dict)
    temporal_stress_gate: Dict[str, List[float]] = field(default_factory=dict)
    temporal_edge_tether_gain: Dict[str, List[float]] = field(default_factory=dict)
    temporal_spectral_blend_gain: Dict[str, List[float]] = field(default_factory=dict)
    temporal_learned_alpha_mean: Dict[str, List[float]] = field(default_factory=dict)
    temporal_learned_alpha_std: Dict[str, List[float]] = field(default_factory=dict)
    temporal_learned_uncertainty_mean: Dict[str, List[float]] = field(default_factory=dict)
    temporal_edge_memory_violation: Dict[str, List[float]] = field(default_factory=dict)
    temporal_edge_memory_violation_hair: Dict[str, List[float]] = field(default_factory=dict)
    temporal_edge_memory_deviation: Dict[str, List[float]] = field(default_factory=dict)
    temporal_edge_memory_confidence: Dict[str, List[float]] = field(default_factory=dict)
    sequence_frames: Dict[str, List[Array]] = field(default_factory=dict)
    hair_masks: Dict[str, Array] = field(default_factory=dict)
    sequence_results: Dict[str, Mapping[str, float]] = field(default_factory=dict)
    _finalized: Set[str] = field(default_factory=set)

    def update(self, pred: Array, target: Array, trimap: Optional[Array] = None) -> MetricResult:
        sad = sum_absolute_difference(pred, target)
        conn_err = foreground_connectivity_error(pred, target)
        hf_trimap_err = high_frequency_trimap_error(pred, target)
        mse_val = mse(pred, target)
        miou = mean_iou(pred, target)

        self.sad.append(sad)
        self.conn.append(conn_err)
        self.hf_trimap.append(hf_trimap_err)
        self.mse.append(mse_val)
        self.miou.append(miou)

        return MetricResult(sad=sad, conn=conn_err, hf_trimap=hf_trimap_err, mse=mse_val, miou=miou)

    def update_temporal(
        self,
        sequence_id: str,
        pred: Array,
        prev_pred: Array,
        flow_forward: Array,
        occlusion: Optional[Array] = None,
        motion_mask: Optional[Array] = None,
        hair_mask: Optional[Array] = None,
        target: Optional[Array] = None,
        image: Optional[Array] = None,
        frame_index: Optional[int] = None,
        edge_gate: Optional[Array] = None,
        hf_energy_map: Optional[Array] = None,
        edge_tether_mean: Optional[float] = None,
        edge_tether_abs: Optional[float] = None,
        edge_spectral_energy: Optional[float] = None,
        edge_spectral_suppression: Optional[float] = None,
        exposure_delta: Optional[float] = None,
        exposure_delta_face: Optional[float] = None,
        exposure_gain: Optional[float] = None,
        exposure_gain_face: Optional[float] = None,
        face_mask_ratio: Optional[float] = None,
        exposure_drift_pre: Optional[float] = None,
        exposure_drift_post: Optional[float] = None,
        controller_stress: Optional[float] = None,
        controller_stress_fcd: Optional[float] = None,
        controller_stress_hf: Optional[float] = None,
        controller_stress_gate: Optional[float] = None,
        controller_edge_tether_gain: Optional[float] = None,
        controller_spectral_blend_gain: Optional[float] = None,
        learned_alpha_mean: Optional[float] = None,
        learned_alpha_std: Optional[float] = None,
        learned_uncertainty_mean: Optional[float] = None,
        edge_memory_prior: Optional[Array] = None,
        edge_memory_confidence: Optional[Array] = None,
        edge_memory_threshold: float = EDGE_MEMORY_CONF_THRESHOLD,
    ) -> float:
        current = _ensure_float(pred)
        previous = _ensure_float(prev_pred)
        flow = flow_forward.astype(np.float32)
        warped_prev = _warp_with_flow(previous, flow)

        residual = current - warped_prev
        abs_residual = np.abs(residual)

        weight = np.ones_like(abs_residual, dtype=np.float32)
        if occlusion is not None:
            weight *= occlusion.astype(np.float32)
        if motion_mask is not None:
            weight *= 1.0 - np.clip(motion_mask.astype(np.float32), 0.0, 1.0)

        denom = float(weight.sum() + 1e-6)
        fcd_value = float((abs_residual * weight).sum() / denom)

        laplacian = cv2.Laplacian(residual.astype(np.float32), cv2.CV_32F, ksize=3)
        hf_energy = np.square(laplacian)
        hfte_value = float((hf_energy * weight).sum() / denom)

        fcd_history = self.temporal_fcd.setdefault(sequence_id, [])
        hfte_history = self.temporal_hfte.setdefault(sequence_id, [])
        index_history = self.temporal_indices.setdefault(sequence_id, [])
        fcd_history.append(fcd_value)
        hfte_history.append(hfte_value)
        if frame_index is not None:
            index_history.append(int(frame_index))
        else:
            index_history.append(len(fcd_history))
        self.sequence_frames.setdefault(sequence_id, []).append(current)

        if hair_mask is not None:
            self.hair_masks[sequence_id] = hair_mask.astype(bool)
        elif sequence_id not in self.hair_masks:
            if target is not None:
                self.hair_masks[sequence_id] = hairline_edge_mask(target, image)

        mask = self.hair_masks.get(sequence_id)
        mask_bool: Optional[np.ndarray] = None
        if mask is not None:
            mask_bool = mask.astype(bool)
            if mask_bool.shape != current.shape:
                raise ValueError("hair_mask must match the matte resolution.")

        fcd_hair_history = self.temporal_fcd_hair.setdefault(sequence_id, [])
        hfte_hair_history = self.temporal_hfte_hair.setdefault(sequence_id, [])
        if mask_bool is not None:
            mask_weight = weight * mask_bool.astype(np.float32)
            denom_hair = float(mask_weight.sum())
            if denom_hair > 1e-6:
                fcd_hair_history.append(float((abs_residual * mask_weight).sum() / denom_hair))
                hfte_hair_history.append(float((hf_energy * mask_weight).sum() / denom_hair))
            else:
                fcd_hair_history.append(float("nan"))
                hfte_hair_history.append(float("nan"))
        else:
            fcd_hair_history.append(float("nan"))
            hfte_hair_history.append(float("nan"))

        gate_mean_history = self.temporal_gate_mean.setdefault(sequence_id, [])
        gate_hair_history = self.temporal_gate_hair.setdefault(sequence_id, [])
        gate_map: Optional[np.ndarray] = None
        if edge_gate is None:
            gate_mean_history.append(float("nan"))
            gate_hair_history.append(float("nan"))
        else:
            gate_map = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
            if gate_map.shape != current.shape:
                raise ValueError("edge_gate must match the matte resolution.")
            gate_mean_history.append(float(np.mean(gate_map)))
            if mask_bool is not None and np.any(mask_bool):
                gate_hair_history.append(float(np.mean(gate_map[mask_bool])))
            else:
                gate_hair_history.append(float("nan"))

        hf_mean_history = self.temporal_hf_energy_mean.setdefault(sequence_id, [])
        hf_hair_history = self.temporal_hf_energy_hair.setdefault(sequence_id, [])
        if hf_energy_map is None:
            hf_mean_history.append(float("nan"))
            hf_hair_history.append(float("nan"))
        else:
            hf_map = np.clip(hf_energy_map.astype(np.float32), 0.0, 1.0)
            if hf_map.shape != current.shape:
                raise ValueError("hf_energy_map must match the matte resolution.")
            hf_mean_history.append(float(np.mean(hf_map)))
            if mask_bool is not None and np.any(mask_bool):
                hf_hair_history.append(float(np.mean(hf_map[mask_bool])))
            else:
                hf_hair_history.append(float("nan"))

        mem_violation_history = self.temporal_edge_memory_violation.setdefault(sequence_id, [])
        mem_violation_hair_history = self.temporal_edge_memory_violation_hair.setdefault(sequence_id, [])
        mem_deviation_history = self.temporal_edge_memory_deviation.setdefault(sequence_id, [])
        mem_conf_history = self.temporal_edge_memory_confidence.setdefault(sequence_id, [])
        if edge_memory_prior is None or edge_memory_confidence is None:
            mem_violation_history.append(float("nan"))
            mem_violation_hair_history.append(float("nan"))
            mem_deviation_history.append(float("nan"))
            mem_conf_history.append(float("nan"))
        else:
            prior_map = np.clip(edge_memory_prior.astype(np.float32), 0.0, 1.0)
            conf_map = np.clip(edge_memory_confidence.astype(np.float32), 0.0, 1.0)
            if prior_map.shape != current.shape:
                raise ValueError("edge_memory_prior must match the matte resolution.")
            if conf_map.shape != current.shape:
                raise ValueError("edge_memory_confidence must match the matte resolution.")
            threshold = float(edge_memory_threshold)
            conf_mask = conf_map >= threshold
            mem_conf_history.append(float(np.mean(conf_map)))
            if np.any(conf_mask):
                conf_weight = conf_mask.astype(np.float32)
                denom_mem = float(conf_weight.sum())
                diff_map = np.abs(current - prior_map)
                mem_violation_history.append(float((diff_map * conf_weight).sum() / denom_mem))
                if mask_bool is not None:
                    hair_mask_combined = conf_mask & mask_bool
                    if np.any(hair_mask_combined):
                        hair_weight = hair_mask_combined.astype(np.float32)
                        denom_hair_mem = float(hair_weight.sum())
                        mem_violation_hair_history.append(float((diff_map * hair_weight).sum() / denom_hair_mem))
                    else:
                        mem_violation_hair_history.append(float("nan"))
                else:
                    mem_violation_hair_history.append(float("nan"))
                if gate_map is not None:
                    mem_deviation_history.append(float(np.mean(np.abs(gate_map[conf_mask] - prior_map[conf_mask]))))
                else:
                    mem_deviation_history.append(float("nan"))
            else:
                mem_violation_history.append(float("nan"))
                mem_violation_hair_history.append(float("nan"))
                mem_deviation_history.append(float("nan"))

        tether_mean_history = self.temporal_tether_mean.setdefault(sequence_id, [])
        tether_abs_history = self.temporal_tether_abs.setdefault(sequence_id, [])
        if edge_tether_mean is None:
            tether_mean_history.append(float("nan"))
        else:
            tether_mean_history.append(float(edge_tether_mean))
        if edge_tether_abs is None:
            tether_abs_history.append(float("nan"))
        else:
            tether_abs_history.append(float(edge_tether_abs))

        spectral_history = self.temporal_spectral_energy.setdefault(sequence_id, [])
        if edge_spectral_energy is None:
            spectral_history.append(float("nan"))
        else:
            spectral_history.append(float(edge_spectral_energy))
        spectral_suppression_history = self.temporal_spectral_suppression.setdefault(sequence_id, [])
        if edge_spectral_suppression is None:
            spectral_suppression_history.append(float("nan"))
        else:
            spectral_suppression_history.append(float(edge_spectral_suppression))

        def _append(history: Dict[str, List[float]], value: Optional[float]) -> None:
            seq_history = history.setdefault(sequence_id, [])
            seq_history.append(float(value) if value is not None else float("nan"))

        _append(self.temporal_exposure_delta, exposure_delta)
        _append(self.temporal_exposure_delta_face, exposure_delta_face)
        _append(self.temporal_exposure_gain, exposure_gain)
        _append(self.temporal_exposure_gain_face, exposure_gain_face)
        _append(self.temporal_face_ratio, face_mask_ratio)
        _append(self.temporal_exposure_drift_pre, exposure_drift_pre)
        _append(self.temporal_exposure_drift_post, exposure_drift_post)
        _append(self.temporal_stress, controller_stress)
        _append(self.temporal_stress_fcd, controller_stress_fcd)
        _append(self.temporal_stress_hf, controller_stress_hf)
        _append(self.temporal_stress_gate, controller_stress_gate)
        _append(self.temporal_edge_tether_gain, controller_edge_tether_gain)
        _append(self.temporal_spectral_blend_gain, controller_spectral_blend_gain)
        _append(self.temporal_learned_alpha_mean, learned_alpha_mean)
        _append(self.temporal_learned_alpha_std, learned_alpha_std)
        _append(self.temporal_learned_uncertainty_mean, learned_uncertainty_mean)

        return fcd_value

    def finalize_sequence(self, sequence_id: str) -> Mapping[str, float]:
        if sequence_id in self._finalized:
            return self.sequence_results.get(sequence_id, {})

        fcd_errors = np.array(self.temporal_fcd.get(sequence_id, []), dtype=np.float32)
        if fcd_errors.size:
            fcd_mean = float(fcd_errors.mean())
            if len(fcd_errors) > 1:
                fcd_ci = float(1.96 * fcd_errors.std(ddof=1) / np.sqrt(len(fcd_errors)))
            else:
                fcd_ci = 0.0
            fcd_std = float(fcd_errors.std(ddof=0))
            fcd_p95 = _safe_percentile(fcd_errors, 95.0)
        else:
            fcd_mean = 0.0
            fcd_ci = 0.0
            fcd_std = float("nan")
            fcd_p95 = float("nan")
        fcd_burst = _burst_ratio(fcd_p95, fcd_mean)

        hfte_errors = np.array(self.temporal_hfte.get(sequence_id, []), dtype=np.float32)
        if hfte_errors.size:
            hfte_mean = float(hfte_errors.mean())
            hfte_std = float(hfte_errors.std(ddof=0))
            hfte_p95 = _safe_percentile(hfte_errors, 95.0)
        else:
            hfte_mean = 0.0
            hfte_std = float("nan")
            hfte_p95 = float("nan")
        hfte_burst = _burst_ratio(hfte_p95, hfte_mean)

        def _nanmean(values: np.ndarray) -> float:
            if not values.size:
                return float("nan")
            finite = values[np.isfinite(values)]
            return float(finite.mean()) if finite.size else float("nan")

        hair_fcd = _nanmean(np.array(self.temporal_fcd_hair.get(sequence_id, []), dtype=np.float32))
        hair_hfte = _nanmean(np.array(self.temporal_hfte_hair.get(sequence_id, []), dtype=np.float32))
        gate_mean = _nanmean(np.array(self.temporal_gate_mean.get(sequence_id, []), dtype=np.float32))
        gate_hair_mean = _nanmean(np.array(self.temporal_gate_hair.get(sequence_id, []), dtype=np.float32))
        hf_mean = _nanmean(np.array(self.temporal_hf_energy_mean.get(sequence_id, []), dtype=np.float32))
        hf_hair_mean = _nanmean(np.array(self.temporal_hf_energy_hair.get(sequence_id, []), dtype=np.float32))
        emv_mean = _nanmean(np.array(self.temporal_edge_memory_violation.get(sequence_id, []), dtype=np.float32))
        emv_hair_mean = _nanmean(
            np.array(self.temporal_edge_memory_violation_hair.get(sequence_id, []), dtype=np.float32)
        )
        mem_dev_mean = _nanmean(np.array(self.temporal_edge_memory_deviation.get(sequence_id, []), dtype=np.float32))
        mem_conf_mean = _nanmean(
            np.array(self.temporal_edge_memory_confidence.get(sequence_id, []), dtype=np.float32)
        )

        hes = 0.0
        frames = self.sequence_frames.get(sequence_id, [])
        mask = self.hair_masks.get(sequence_id)
        if frames and mask is not None:
            hes = hairline_edge_stability(frames, mask)

        result = {
            "FCD": fcd_mean,
            "FCD_CI95": fcd_ci,
            "FCD_std": fcd_std,
            "FCD_p95": fcd_p95,
            "FCD_burst_ratio": fcd_burst,
            "HFTE": hfte_mean,
            "HFTE_std": hfte_std,
            "HFTE_p95": hfte_p95,
            "HFTE_burst_ratio": hfte_burst,
            "FCD_Hair": hair_fcd,
            "HFTE_Hair": hair_hfte,
            "HES": hes,
            "GateMean": gate_mean,
            "GateHairMean": gate_hair_mean,
            "EdgeHFMean": hf_mean,
            "EdgeHFHairMean": hf_hair_mean,
            "EMV": emv_mean,
            "EMV_Hair": emv_hair_mean,
            "EdgeMemDeviation": mem_dev_mean,
            "EdgeMemConfidence": mem_conf_mean,
        }
        self.sequence_results[sequence_id] = result
        self._finalized.add(sequence_id)
        return result

    def temporal_traces(self, sequence_id: str) -> Mapping[str, List[float]]:
        fcd = self.temporal_fcd.get(sequence_id, [])
        hfte = self.temporal_hfte.get(sequence_id, [])
        fcd_hair = self.temporal_fcd_hair.get(sequence_id, [])
        hfte_hair = self.temporal_hfte_hair.get(sequence_id, [])
        indices = self.temporal_indices.get(sequence_id)
        if not indices or len(indices) != len(fcd):
            indices = list(range(1, len(fcd) + 1))
        gate_mean = self.temporal_gate_mean.get(sequence_id, [])
        gate_hair = self.temporal_gate_hair.get(sequence_id, [])
        hf_mean = self.temporal_hf_energy_mean.get(sequence_id, [])
        hf_hair = self.temporal_hf_energy_hair.get(sequence_id, [])
        tether_mean = self.temporal_tether_mean.get(sequence_id, [])
        tether_abs = self.temporal_tether_abs.get(sequence_id, [])
        spectral_energy = self.temporal_spectral_energy.get(sequence_id, [])
        spectral_suppression = self.temporal_spectral_suppression.get(sequence_id, [])
        exposure_delta = self.temporal_exposure_delta.get(sequence_id, [])
        exposure_delta_face = self.temporal_exposure_delta_face.get(sequence_id, [])
        exposure_gain = self.temporal_exposure_gain.get(sequence_id, [])
        exposure_gain_face = self.temporal_exposure_gain_face.get(sequence_id, [])
        face_ratio = self.temporal_face_ratio.get(sequence_id, [])
        exposure_drift_pre = self.temporal_exposure_drift_pre.get(sequence_id, [])
        exposure_drift_post = self.temporal_exposure_drift_post.get(sequence_id, [])
        stress = self.temporal_stress.get(sequence_id, [])
        stress_fcd = self.temporal_stress_fcd.get(sequence_id, [])
        stress_hf = self.temporal_stress_hf.get(sequence_id, [])
        stress_gate = self.temporal_stress_gate.get(sequence_id, [])
        tether_gain = self.temporal_edge_tether_gain.get(sequence_id, [])
        spectral_gain = self.temporal_spectral_blend_gain.get(sequence_id, [])
        learned_alpha_mean = self.temporal_learned_alpha_mean.get(sequence_id, [])
        learned_alpha_std = self.temporal_learned_alpha_std.get(sequence_id, [])
        learned_uncertainty_mean = self.temporal_learned_uncertainty_mean.get(sequence_id, [])
        edge_mem_violation = self.temporal_edge_memory_violation.get(sequence_id, [])
        edge_mem_violation_hair = self.temporal_edge_memory_violation_hair.get(sequence_id, [])
        edge_mem_deviation = self.temporal_edge_memory_deviation.get(sequence_id, [])
        edge_mem_confidence = self.temporal_edge_memory_confidence.get(sequence_id, [])
        if len(fcd_hair) != len(fcd):
            fcd_hair = [float("nan")] * len(fcd)
        if len(hfte_hair) != len(fcd):
            hfte_hair = [float("nan")] * len(fcd)
        if len(gate_mean) != len(fcd):
            gate_mean = [float("nan")] * len(fcd)
        if len(gate_hair) != len(fcd):
            gate_hair = [float("nan")] * len(fcd)
        if len(hf_mean) != len(fcd):
            hf_mean = [float("nan")] * len(fcd)
        if len(hf_hair) != len(fcd):
            hf_hair = [float("nan")] * len(fcd)
        if len(tether_mean) != len(fcd):
            tether_mean = [float("nan")] * len(fcd)
        if len(tether_abs) != len(fcd):
            tether_abs = [float("nan")] * len(fcd)
        if len(spectral_energy) != len(fcd):
            spectral_energy = [float("nan")] * len(fcd)
        if len(spectral_suppression) != len(fcd):
            spectral_suppression = [float("nan")] * len(fcd)
        if len(exposure_delta) != len(fcd):
            exposure_delta = [float("nan")] * len(fcd)
        if len(exposure_delta_face) != len(fcd):
            exposure_delta_face = [float("nan")] * len(fcd)
        if len(exposure_gain) != len(fcd):
            exposure_gain = [float("nan")] * len(fcd)
        if len(exposure_gain_face) != len(fcd):
            exposure_gain_face = [float("nan")] * len(fcd)
        if len(face_ratio) != len(fcd):
            face_ratio = [float("nan")] * len(fcd)
        if len(exposure_drift_pre) != len(fcd):
            exposure_drift_pre = [float("nan")] * len(fcd)
        if len(exposure_drift_post) != len(fcd):
            exposure_drift_post = [float("nan")] * len(fcd)
        if len(stress) != len(fcd):
            stress = [float("nan")] * len(fcd)
        if len(stress_fcd) != len(fcd):
            stress_fcd = [float("nan")] * len(fcd)
        if len(stress_hf) != len(fcd):
            stress_hf = [float("nan")] * len(fcd)
        if len(stress_gate) != len(fcd):
            stress_gate = [float("nan")] * len(fcd)
        if len(tether_gain) != len(fcd):
            tether_gain = [float("nan")] * len(fcd)
        if len(spectral_gain) != len(fcd):
            spectral_gain = [float("nan")] * len(fcd)
        if len(learned_alpha_mean) != len(fcd):
            learned_alpha_mean = [float("nan")] * len(fcd)
        if len(learned_alpha_std) != len(fcd):
            learned_alpha_std = [float("nan")] * len(fcd)
        if len(learned_uncertainty_mean) != len(fcd):
            learned_uncertainty_mean = [float("nan")] * len(fcd)
        if len(edge_mem_violation) != len(fcd):
            edge_mem_violation = [float("nan")] * len(fcd)
        if len(edge_mem_violation_hair) != len(fcd):
            edge_mem_violation_hair = [float("nan")] * len(fcd)
        if len(edge_mem_deviation) != len(fcd):
            edge_mem_deviation = [float("nan")] * len(fcd)
        if len(edge_mem_confidence) != len(fcd):
            edge_mem_confidence = [float("nan")] * len(fcd)
        return {
            "frame": list(indices),
            "FCD": list(fcd),
            "HFTE": list(hfte),
            "FCDHair": list(fcd_hair),
            "HFTEHair": list(hfte_hair),
            "GateMean": list(gate_mean),
            "GateHairMean": list(gate_hair),
            "EdgeHFMean": list(hf_mean),
            "EdgeHFHairMean": list(hf_hair),
            "Stress": list(stress),
            "StressFCD": list(stress_fcd),
            "StressHF": list(stress_hf),
            "StressGate": list(stress_gate),
            "EdgeTetherMean": list(tether_mean),
            "EdgeTetherAbs": list(tether_abs),
            "EdgeTetherGain": list(tether_gain),
            "EdgeSpectralHF": list(spectral_energy),
            "EdgeSpectralSuppression": list(spectral_suppression),
            "SpectralBlendGain": list(spectral_gain),
            "LearnedAlphaMean": list(learned_alpha_mean),
            "LearnedAlphaStd": list(learned_alpha_std),
            "LearnedUncertaintyMean": list(learned_uncertainty_mean),
            "ExposureDelta": list(exposure_delta),
            "ExposureDeltaFace": list(exposure_delta_face),
            "ExposureGain": list(exposure_gain),
            "ExposureGainFace": list(exposure_gain_face),
            "FaceMaskRatio": list(face_ratio),
            "ExposureDriftPre": list(exposure_drift_pre),
            "ExposureDriftPost": list(exposure_drift_post),
            "EdgeMemViolation": list(edge_mem_violation),
            "EdgeMemViolationHair": list(edge_mem_violation_hair),
            "EdgeMemDeviation": list(edge_mem_deviation),
            "EdgeMemConfidence": list(edge_mem_confidence),
        }

    def _finalize_all(self) -> None:
        for sequence_id in list(self.sequence_frames.keys()):
            self.finalize_sequence(sequence_id)

    def compute(self) -> Mapping[str, float]:
        self._finalize_all()

        def _mean(values: List[float]) -> float:
            return float(np.mean(values)) if values else float("nan")

        summary = {
            "SAD": _mean(self.sad),
            "Conn": _mean(self.conn),
            "HF_Trimap": _mean(self.hf_trimap),
            "MSE": _mean(self.mse),
            "mIoU": _mean(self.miou),
        }

        if self.sequence_results:
            def _finite_values(key: str) -> List[float]:
                vals: List[float] = []
                for res in self.sequence_results.values():
                    value = res.get(key, float("nan"))
                    if np.isfinite(value):
                        vals.append(value)
                return vals

            fcd_vals = [res["FCD"] for res in self.sequence_results.values()]
            hfte_vals = [res["HFTE"] for res in self.sequence_results.values()]
            hes_vals = [res["HES"] for res in self.sequence_results.values()]
            summary["FCD"] = float(np.mean(fcd_vals)) if fcd_vals else float("nan")
            summary["HFTE"] = float(np.mean(hfte_vals)) if hfte_vals else float("nan")
            summary["HES"] = float(np.mean(hes_vals)) if hes_vals else float("nan")
            ci_vals = [res["FCD_CI95"] for res in self.sequence_results.values()]
            summary["FCD_CI95"] = float(np.mean(ci_vals)) if ci_vals else 0.0
            fcd_std_vals = _finite_values("FCD_std")
            summary["FCD_std"] = float(np.mean(fcd_std_vals)) if fcd_std_vals else float("nan")
            fcd_p95_vals = _finite_values("FCD_p95")
            summary["FCD_p95"] = float(np.mean(fcd_p95_vals)) if fcd_p95_vals else float("nan")
            fcd_burst_vals = _finite_values("FCD_burst_ratio")
            summary["FCD_burst_ratio"] = float(np.mean(fcd_burst_vals)) if fcd_burst_vals else float("nan")
            hfte_std_vals = _finite_values("HFTE_std")
            summary["HFTE_std"] = float(np.mean(hfte_std_vals)) if hfte_std_vals else float("nan")
            hfte_p95_vals = _finite_values("HFTE_p95")
            summary["HFTE_p95"] = float(np.mean(hfte_p95_vals)) if hfte_p95_vals else float("nan")
            hfte_burst_vals = _finite_values("HFTE_burst_ratio")
            summary["HFTE_burst_ratio"] = float(np.mean(hfte_burst_vals)) if hfte_burst_vals else float("nan")
            hair_fcd_vals = [res["FCD_Hair"] for res in self.sequence_results.values() if np.isfinite(res["FCD_Hair"])]
            hair_hfte_vals = [
                res["HFTE_Hair"] for res in self.sequence_results.values() if np.isfinite(res["HFTE_Hair"])
            ]
            summary["FCD_Hair"] = float(np.mean(hair_fcd_vals)) if hair_fcd_vals else float("nan")
            summary["HFTE_Hair"] = float(np.mean(hair_hfte_vals)) if hair_hfte_vals else float("nan")
            emv_vals = _finite_values("EMV")
            summary["EMV"] = float(np.mean(emv_vals)) if emv_vals else float("nan")
            emv_hair_vals = _finite_values("EMV_Hair")
            summary["EMV_Hair"] = float(np.mean(emv_hair_vals)) if emv_hair_vals else float("nan")
            mem_dev_vals = _finite_values("EdgeMemDeviation")
            summary["EdgeMemDeviation"] = float(np.mean(mem_dev_vals)) if mem_dev_vals else float("nan")
            mem_conf_vals = _finite_values("EdgeMemConfidence")
            summary["EdgeMemConfidence"] = float(np.mean(mem_conf_vals)) if mem_conf_vals else float("nan")
        return summary

    def summary(self) -> Mapping[str, float]:
        """Alias for compute() for backward compatibility."""
        return self.compute()


def write_temporal_traces_csv(destination: Path, traces: Mapping[str, Sequence[float]]) -> None:
    """Persist per-frame temporal metrics (FCD/HFTE + controller/tether diagnostics) to CSV."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = list(traces.get("frame", []))
    fcd = list(traces.get("FCD", []))
    hfte = list(traces.get("HFTE", []))
    fcd_hair = list(traces.get("FCDHair", []))
    hfte_hair = list(traces.get("HFTEHair", []))
    gate_mean = list(traces.get("GateMean", []))
    gate_hair = list(traces.get("GateHairMean", []))
    edge_hf_mean = list(traces.get("EdgeHFMean", []))
    edge_hf_hair = list(traces.get("EdgeHFHairMean", []))
    stress = list(traces.get("Stress", []))
    stress_fcd = list(traces.get("StressFCD", []))
    stress_hf = list(traces.get("StressHF", []))
    stress_gate = list(traces.get("StressGate", []))
    tether_mean = list(traces.get("EdgeTetherMean", []))
    tether_abs = list(traces.get("EdgeTetherAbs", []))
    tether_gain = list(traces.get("EdgeTetherGain", []))
    spectral_energy = list(traces.get("EdgeSpectralHF", []))
    spectral_suppression = list(traces.get("EdgeSpectralSuppression", []))
    spectral_gain = list(traces.get("SpectralBlendGain", []))
    learned_alpha_mean = list(traces.get("LearnedAlphaMean", []))
    learned_alpha_std = list(traces.get("LearnedAlphaStd", []))
    learned_uncertainty_mean = list(traces.get("LearnedUncertaintyMean", []))
    exposure_delta = list(traces.get("ExposureDelta", []))
    exposure_delta_face = list(traces.get("ExposureDeltaFace", []))
    exposure_gain = list(traces.get("ExposureGain", []))
    exposure_gain_face = list(traces.get("ExposureGainFace", []))
    face_ratio = list(traces.get("FaceMaskRatio", []))
    exposure_drift_pre = list(traces.get("ExposureDriftPre", []))
    exposure_drift_post = list(traces.get("ExposureDriftPost", []))
    edge_mem_violation = list(traces.get("EdgeMemViolation", []))
    edge_mem_violation_hair = list(traces.get("EdgeMemViolationHair", []))
    edge_mem_deviation = list(traces.get("EdgeMemDeviation", []))
    edge_mem_confidence = list(traces.get("EdgeMemConfidence", []))

    if not frames or len(frames) != len(fcd):
        frames = list(range(1, len(fcd) + 1))

    def _value(seq: Sequence[float], idx: int) -> float | str:
        if idx >= len(seq):
            return ""
        value = seq[idx]
        try:
            if np.isnan(value):  # type: ignore[arg-type]
                return ""
        except TypeError:
            pass
        return value

    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame",
                "FCD",
                "HFTE",
                "FCDHair",
                "HFTEHair",
                "GateMean",
                "GateHairMean",
                "EdgeHFMean",
                "EdgeHFHairMean",
                "Stress",
                "StressFCD",
                "StressHF",
                "StressGate",
                "EdgeTetherMean",
                "EdgeTetherAbs",
                "EdgeTetherGain",
                "EdgeSpectralHF",
                "EdgeSpectralSuppression",
                "SpectralBlendGain",
                "LearnedAlphaMean",
                "LearnedAlphaStd",
                "LearnedUncertaintyMean",
                "ExposureDelta",
                "ExposureDeltaFace",
                "ExposureGain",
                "ExposureGainFace",
                "FaceMaskRatio",
                "ExposureDriftPre",
                "ExposureDriftPost",
                "EdgeMemViolation",
                "EdgeMemViolationHair",
                "EdgeMemDeviation",
                "EdgeMemConfidence",
            ],
        )
        writer.writeheader()
        for idx, (frame, fcd_val, hfte_val) in enumerate(zip(frames, fcd, hfte)):
            writer.writerow(
                {
                    "frame": frame,
                    "FCD": fcd_val,
                    "HFTE": hfte_val,
                    "FCDHair": _value(fcd_hair, idx),
                    "HFTEHair": _value(hfte_hair, idx),
                    "GateMean": _value(gate_mean, idx),
                    "GateHairMean": _value(gate_hair, idx),
                    "EdgeHFMean": _value(edge_hf_mean, idx),
                    "EdgeHFHairMean": _value(edge_hf_hair, idx),
                    "Stress": _value(stress, idx),
                    "StressFCD": _value(stress_fcd, idx),
                    "StressHF": _value(stress_hf, idx),
                    "StressGate": _value(stress_gate, idx),
                    "EdgeTetherMean": _value(tether_mean, idx),
                    "EdgeTetherAbs": _value(tether_abs, idx),
                    "EdgeTetherGain": _value(tether_gain, idx),
                    "EdgeSpectralHF": _value(spectral_energy, idx),
                    "EdgeSpectralSuppression": _value(spectral_suppression, idx),
                    "SpectralBlendGain": _value(spectral_gain, idx),
                    "LearnedAlphaMean": _value(learned_alpha_mean, idx),
                    "LearnedAlphaStd": _value(learned_alpha_std, idx),
                    "LearnedUncertaintyMean": _value(learned_uncertainty_mean, idx),
                    "ExposureDelta": _value(exposure_delta, idx),
                    "ExposureDeltaFace": _value(exposure_delta_face, idx),
                    "ExposureGain": _value(exposure_gain, idx),
                    "ExposureGainFace": _value(exposure_gain_face, idx),
                    "FaceMaskRatio": _value(face_ratio, idx),
                    "ExposureDriftPre": _value(exposure_drift_pre, idx),
                    "ExposureDriftPost": _value(exposure_drift_post, idx),
                    "EdgeMemViolation": _value(edge_mem_violation, idx),
                    "EdgeMemViolationHair": _value(edge_mem_violation_hair, idx),
                    "EdgeMemDeviation": _value(edge_mem_deviation, idx),
                    "EdgeMemConfidence": _value(edge_mem_confidence, idx),
                }
            )


__all__ = [
    "MetricResult",
    "MetricsAccumulator",
    "write_temporal_traces_csv",
    "sum_absolute_difference",
    "foreground_connectivity_error",
    "high_frequency_trimap_error",
    "mean_iou",
    "mse",
    "flow_compensated_temporal_error",
    "hairline_edge_stability",
    "hairline_edge_mask",
    "boundary_edge_mask",
]
