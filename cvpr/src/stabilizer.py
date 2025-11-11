"""Edge-consistent temporal stabilizer for portrait matting."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .face_prior import FacePrior
from .edge_utils import (
    compute_edge_consistency_gate,
    compute_phase_residual_map,
    estimate_hairline_mask,
)
from .flow_utils import (
    compute_farneback_flow,
    compute_motion_edge_mask,
    compute_occlusion_mask,
    warp_flow_field,
)

try:
    from edge_aware_attention import EdgeAwareAttentionModule

    EDGE_ATTENTION_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    EdgeAwareAttentionModule = None  # type: ignore
    EDGE_ATTENTION_AVAILABLE = False

try:
    from .depth_stabilizer import DepthStabilizer, MiDaSDepthEstimator, compute_parallax_confidence
    DEPTH_AVAILABLE = True
except ImportError:
    DEPTH_AVAILABLE = False
    DepthStabilizer = None  # type: ignore
    MiDaSDepthEstimator = None  # type: ignore
    compute_parallax_confidence = None  # type: ignore

try:
    from .multiscale_fusion import MultiScaleFusion
    MULTISCALE_AVAILABLE = True
except ImportError:
    MULTISCALE_AVAILABLE = False
    MultiScaleFusion = None  # type: ignore

try:
    from .learned_fusion import AdaptiveTemporalFusion
    LEARNED_FUSION_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    AdaptiveTemporalFusion = None  # type: ignore
    LEARNED_FUSION_AVAILABLE = False

try:  # pragma: no cover - optional dependency
    from cv2 import ximgproc  # type: ignore
except Exception:  # pragma: no cover - gracefully degrade if unavailable
    ximgproc = None  # type: ignore

Array = np.ndarray


DEFAULT_OCCLUSION_THRESHOLD = 1.5


def _to_gray(frame_bgr: Array) -> Array:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def _histogram_match(source: Array, template: Array) -> Array:
    """Match the CDF of ``source`` to ``template`` (both uint8)."""

    src_hist, bins = np.histogram(source.ravel(), 256, [0, 256], density=True)
    tmpl_hist, _ = np.histogram(template.ravel(), 256, [0, 256], density=True)
    src_cdf = np.cumsum(src_hist)
    tmpl_cdf = np.cumsum(tmpl_hist)
    src_cdf /= src_cdf[-1] + 1e-6
    tmpl_cdf /= tmpl_cdf[-1] + 1e-6
    mapping = np.interp(src_cdf, tmpl_cdf, np.arange(256))
    matched = np.interp(source.ravel(), bins[:-1], mapping).reshape(source.shape)
    return np.clip(matched, 0, 255).astype(np.uint8)


def _histogram_match_masked(
    source: Array,
    template: Array,
    source_mask: Optional[Array] = None,
    template_mask: Optional[Array] = None,
) -> Array:
    """Histogram matching where the CDFs are estimated from masked regions."""

    def _masked_values(image: Array, mask: Optional[Array]) -> Array:
        if mask is None:
            return image.ravel()
        selection = image[mask > 0.2]
        if selection.size < 256:
            return image.ravel()
        return selection

    src_vals = _masked_values(source, source_mask)
    tmpl_vals = _masked_values(template, template_mask)
    src_hist, bins = np.histogram(src_vals, 256, [0, 256], density=True)
    tmpl_hist, _ = np.histogram(tmpl_vals, 256, [0, 256], density=True)

    src_cdf = np.cumsum(src_hist)
    tmpl_cdf = np.cumsum(tmpl_hist)
    src_cdf /= src_cdf[-1] + 1e-6
    tmpl_cdf /= tmpl_cdf[-1] + 1e-6
    mapping = np.interp(src_cdf, tmpl_cdf, np.arange(256))
    matched = np.interp(source.ravel(), bins[:-1], mapping).reshape(source.shape)
    return np.clip(matched, 0, 255).astype(np.uint8)


def _joint_bilateral_filter(guide_gray: Array, matte: Array, sigma_color: float = 25.0, sigma_space: float = 5.0) -> Array:
    """Edge-aware smoothing guided by the luminance channel."""

    if ximgproc is not None:  # pragma: no cover - requires opencv-contrib
        guided = ximgproc.guidedFilter(
            guide_gray.astype(np.float32) / 255.0,
            matte.astype(np.float32),
            radius=int(max(1, round(sigma_space))),
            eps=(sigma_color / 255.0) ** 2,
        )
        return np.clip(guided, 0.0, 1.0)

    # Fallback to bilateral filter with luminance guidance through modulation
    matte_u8 = (matte * 255).astype(np.uint8)
    bilateral = cv2.bilateralFilter(matte_u8, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return bilateral.astype(np.float32) / 255.0


def _extract_luminance(frame_bgr: Array) -> Array:
    """Return the LAB L-channel as float32 in [0, 1]."""

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[..., 0].astype(np.float32) / 255.0
    return l_channel


@dataclass
class EdgeSpectralFilter:
    """Edge-conditioned spectral filter that suppresses temporal shimmer."""

    window: int = 5
    edge_threshold: float = 0.35
    blend_strength: float = 0.85
    high_freq_residual: float = 0.2
    min_cutoff: float = 0.1
    max_cutoff: float = 0.6
    flow_reference: float = 4.5
    rolloff: float = 0.3
    trend_bias_strength: float = 0.45
    trend_stability_relax: float = 0.35
    trend_drift_tolerance: float = 0.18
    tefr_cutoff_gain: float = 0.65

    def __post_init__(self) -> None:
        self.window = max(2, int(round(self.window)))
        self.blend_strength = float(np.clip(self.blend_strength, 0.0, 1.0))
        self.high_freq_residual = float(np.clip(self.high_freq_residual, 0.0, 1.0))
        self.min_cutoff = float(np.clip(self.min_cutoff, 0.0, 1.0))
        self.max_cutoff = float(np.clip(self.max_cutoff, self.min_cutoff, 1.0))
        self.rolloff = max(0.0, float(self.rolloff))
        self.trend_bias_strength = float(np.clip(self.trend_bias_strength, 0.0, 2.0))
        self.trend_stability_relax = float(np.clip(self.trend_stability_relax, 0.0, 1.0))
        self.trend_drift_tolerance = float(np.clip(self.trend_drift_tolerance, 0.0, 1.0))
        self.tefr_cutoff_gain = float(np.clip(self.tefr_cutoff_gain, 0.0, 1.0))

    def warp_history(self, history: list[Array], flow: Array) -> list[Array]:
        """Advect the cached mattes so they stay aligned with the next frame."""

        if not history:
            return []
        max_len = max(0, self.window - 1)
        trimmed = history[-max_len:] if max_len else []
        if not trimmed:
            return []
        flow_f = flow.astype(np.float32)
        warped = [warp_flow_field(entry.astype(np.float32), flow_f) for entry in trimmed]
        return warped

    def _update_history(self, history: list[Array], current: Array) -> list[Array]:
        if self.window <= 1:
            return []
        updated = list(history)
        updated.append(current.astype(np.float32).copy())
        max_len = self.window - 1
        if len(updated) > max_len:
            updated = updated[-max_len:]
        return updated

    def seed(self, current: Array) -> list[Array]:
        """Initialize the buffer with the first refined matte."""

        if self.window <= 1:
            return []
        return [current.astype(np.float32).copy()]

    def filter(
        self,
        history: list[Array],
        current: Array,
        edge_gate: Optional[Array],
        flow_forward: Optional[Array],
        edge_luma_confidence: Optional[Array] = None,
        edge_luma_drift: Optional[Array] = None,
        tefr_map: Optional[Array] = None,
    ) -> Tuple[Array, float, float, list[Array]]:
        """Apply spectral attenuation along edge pixels."""

        current_f = current.astype(np.float32)
        max_len = max(0, self.window - 1)
        history_trimmed = list(history[-max_len:]) if max_len else []

        if edge_gate is None or flow_forward is None:
            updated = self._update_history(history_trimmed, current_f)
            return current_f, 0.0, 0.0, updated

        stack_list = history_trimmed + [current_f]
        if len(stack_list) < 3:
            updated = self._update_history(history_trimmed, current_f)
            return current_f, 0.0, 0.0, updated

        gate = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
        mask = gate >= self.edge_threshold
        if not np.any(mask):
            updated = self._update_history(history_trimmed, current_f)
            return current_f, 0.0, 0.0, updated

        stack = np.stack(stack_list, axis=0)
        selected = stack[:, mask]
        if selected.shape[1] == 0:
            updated = self._update_history(history_trimmed, current_f)
            return current_f, 0.0, 0.0, updated

        centered = selected - selected.mean(axis=0, keepdims=True)
        coeffs = np.fft.rfft(centered, axis=0)
        raw_coeffs = coeffs.copy()
        freqs = np.fft.rfftfreq(stack.shape[0], d=1.0)
        if not freqs.size or freqs[-1] <= 0.0:
            updated = self._update_history(history_trimmed, current_f)
            return current_f, 0.0, 0.0, updated
        freqs_norm = freqs / (freqs[-1] + 1e-6)

        flow_mag = np.linalg.norm(flow_forward.astype(np.float32), axis=-1)
        flow_samples = flow_mag[mask]
        flow_norm = np.clip(flow_samples / (self.flow_reference + 1e-6), 0.0, 1.0)
        cutoff = self.min_cutoff + (self.max_cutoff - self.min_cutoff) * flow_norm
        cutoff = np.clip(cutoff, 0.0, 1.0)

        if tefr_map is not None and tefr_map.shape == gate.shape and self.tefr_cutoff_gain > 1e-6:
            tefr_values = np.clip(tefr_map.astype(np.float32), 0.0, 1.0)
            tefr_samples = tefr_values[mask]
            if tefr_samples.size:
                gain = self.tefr_cutoff_gain
                cutoff = cutoff * (1.0 - gain * tefr_samples) + self.min_cutoff * gain * tefr_samples
                cutoff = np.clip(cutoff, 0.0, 1.0)

        freq_mask = freqs_norm[:, None] > cutoff[None, :]
        spectral_energy = 0.0
        post_energy = 0.0
        if freq_mask.any():
            spectral_energy = float(np.mean(np.abs(raw_coeffs[freq_mask]) ** 2))

        if self.rolloff > 0.0:
            ramp = np.clip((freqs_norm[:, None] - cutoff[None, :]) / (self.rolloff + 1e-6), 0.0, 1.0)
            scale = 1.0 - (1.0 - self.high_freq_residual) * ramp
        else:
            scale = np.where(freq_mask, self.high_freq_residual, 1.0)
        coeffs *= scale

        if freq_mask.any():
            post_energy = float(np.mean(np.abs(coeffs[freq_mask]) ** 2))
        suppression = 0.0
        if spectral_energy > 1e-6:
            ratio = post_energy / (spectral_energy + 1e-6)
            suppression = float(np.clip(1.0 - ratio, 0.0, 1.0))

        filtered = np.fft.irfft(coeffs, n=stack.shape[0], axis=0)
        filtered += selected.mean(axis=0, keepdims=True)
        filtered_current = filtered[-1]

        gate_values = gate[mask]
        edge_strength = np.clip(
            (gate_values - self.edge_threshold) / (1.0 - self.edge_threshold + 1e-6),
            0.0,
            1.0,
        )
        blend = edge_strength * self.blend_strength

        if edge_luma_confidence is not None and edge_luma_drift is not None:
            conf_map = np.clip(edge_luma_confidence.astype(np.float32), 0.0, 1.0)
            drift_map = np.clip(edge_luma_drift.astype(np.float32), 0.0, 1.0)
            if conf_map.shape == gate.shape and drift_map.shape == gate.shape:
                conf_values = conf_map[mask]
                drift_values = drift_map[mask]
                if conf_values.size and drift_values.size:
                    bias = np.clip(drift_values - self.trend_drift_tolerance, 0.0, 1.0)
                    stability = np.clip(self.trend_drift_tolerance - drift_values, 0.0, 1.0)
                    bias_term = self.trend_bias_strength * conf_values * bias
                    relax_term = self.trend_stability_relax * conf_values * stability
                    if bias_term.size:
                        blend = np.clip(blend * (1.0 + bias_term), 0.0, 1.0)
                    if relax_term.size:
                        blend = np.clip(blend * (1.0 - relax_term), 0.0, 1.0)

        original_current = stack[-1, mask]
        stack[-1, mask] = original_current * (1.0 - blend) + filtered_current * blend

        filtered_current_full = stack[-1]
        updated_history = self._update_history(history_trimmed, filtered_current_full)
        return filtered_current_full, spectral_energy, suppression, updated_history


@dataclass
class ExposureDiagnostics:
    """Summaries describing how aggressive the exposure tether operated."""

    delta_mean: float = 0.0
    delta_face: float = float("nan")
    gain_mean: float = 1.0
    gain_face: float = float("nan")
    face_ratio: float = 0.0
    drift_pre: float = 0.0
    drift_post: float = 0.0
    delta_ab: float = 0.0
    delta_ab_face: float = float("nan")
    gain_ab: float = 0.0
    gain_ab_face: float = float("nan")
    drift_ab_pre: float = 0.0
    drift_ab_post: float = 0.0
    face_anchor_confidence: float = 0.0
    face_anchor_drift_l: float = float("nan")
    face_anchor_drift_ab: float = float("nan")
    face_anchor_target_l: float = float("nan")


@dataclass
class FaceExposureMemory:
    """Persistent LAB statistics for face-guided exposure anchoring."""

    ema_decay: float = 0.82
    spread_decay: float = 0.6
    confidence_decay: float = 0.9
    min_pixels: int = 96
    min_ratio: float = 0.004
    anchor_lab: Optional[np.ndarray] = None
    spread_lab: Optional[np.ndarray] = None
    confidence: float = 0.0
    coverage: float = 0.0

    def reset(self) -> None:
        self.anchor_lab = None
        self.spread_lab = None
        self.confidence = 0.0
        self.coverage = 0.0

    def _extract_face_values(self, lab_image: Array, face_mask: Array) -> Optional[np.ndarray]:
        mask = np.clip(face_mask.astype(np.float32), 0.0, 1.0)
        selection = mask > 0.3
        if np.count_nonzero(selection) < self.min_pixels:
            selection = mask > 0.1
        pixels = lab_image[selection]
        if pixels.size == 0:
            return None
        return pixels.astype(np.float32)

    def _mad(self, values: Array, median: float) -> float:
        return float(np.median(np.abs(values - median)) * 1.4826 + 1e-4)

    def update(self, lab_image: Array, face_mask: Optional[Array]) -> dict[str, float]:
        """Update LAB anchor statistics from the current frame."""

        summary = {
            "anchor_confidence": float(self.confidence),
            "anchor_drift_l": float("nan"),
            "anchor_drift_ab": float("nan"),
            "anchor_target_l": float(self.anchor_lab[0]) if self.anchor_lab is not None else float("nan"),
        }

        if face_mask is None:
            self.confidence *= self.confidence_decay
            summary["anchor_confidence"] = float(self.confidence)
            return summary

        mask = np.clip(face_mask.astype(np.float32), 0.0, 1.0)
        mask_sum = float(mask.sum())
        coverage = mask_sum / (mask.size + 1e-6)
        self.coverage = coverage

        if mask_sum < self.min_pixels and coverage < self.min_ratio:
            self.confidence *= self.confidence_decay
            summary["anchor_confidence"] = float(self.confidence)
            return summary

        selected = self._extract_face_values(lab_image, mask)
        if selected is None or selected.shape[0] < self.min_pixels:
            self.confidence *= self.confidence_decay
            summary["anchor_confidence"] = float(self.confidence)
            return summary

        l_vals = selected[:, 0] / 255.0
        a_vals = (selected[:, 1] - 128.0) / 128.0
        b_vals = (selected[:, 2] - 128.0) / 128.0

        l_q = np.percentile(l_vals, [25, 50, 75])
        l_median = float(l_q[1])
        l_spread = float(max(l_q[2] - l_q[0], 1e-4))
        a_median = float(np.median(a_vals))
        b_median = float(np.median(b_vals))
        a_spread = self._mad(a_vals, a_median)
        b_spread = self._mad(b_vals, b_median)

        anchor = np.array([l_median, a_median, b_median], dtype=np.float32)
        spread = np.array([l_spread, a_spread, b_spread], dtype=np.float32)

        prev_anchor = self.anchor_lab.copy() if self.anchor_lab is not None else None

        if self.anchor_lab is None:
            self.anchor_lab = anchor
        else:
            self.anchor_lab = self.ema_decay * self.anchor_lab + (1.0 - self.ema_decay) * anchor

        if self.spread_lab is None:
            self.spread_lab = spread
        else:
            self.spread_lab = self.spread_decay * self.spread_lab + (1.0 - self.spread_decay) * spread

        coverage_term = float(
            np.clip((coverage - self.min_ratio) / max(1e-3, 0.25 - self.min_ratio), 0.0, 1.0)
        )
        stability_term = float(np.clip(1.0 - l_spread * 2.0, 0.0, 1.0))
        target_conf = 0.6 * coverage_term + 0.4 * stability_term
        self.confidence = float(
            np.clip(
                self.confidence * self.confidence_decay + (1.0 - self.confidence_decay) * target_conf,
                0.0,
                1.0,
            )
        )

        drift_l = float("nan")
        drift_ab = float("nan")
        if prev_anchor is not None:
            drift_l = float(np.abs(anchor[0] - prev_anchor[0]))
            drift_ab = float(np.linalg.norm(anchor[1:] - prev_anchor[1:]))

        summary.update(
            {
                "anchor_confidence": float(self.confidence),
                "anchor_drift_l": drift_l,
                "anchor_drift_ab": drift_ab,
                "anchor_target_l": float(self.anchor_lab[0]),
            }
        )
        return summary

    def reference_template(
        self,
        fallback_l: Array,
        current_face_mask: Optional[Array],
        previous_face_mask: Optional[Array],
    ) -> tuple[Array, Optional[Array]]:
        """Blend the fallback L-channel with the anchor inside the detected face."""

        reference_mask: Optional[Array]
        if previous_face_mask is not None:
            reference_mask = np.clip(previous_face_mask.astype(np.float32), 0.0, 1.0)
        else:
            reference_mask = None

        if (
            self.anchor_lab is None
            or current_face_mask is None
            or self.confidence < 1e-3
        ):
            return fallback_l, reference_mask

        mask = np.clip(current_face_mask.astype(np.float32), 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (9, 9), 0)
        weight = np.clip(mask * self.confidence, 0.0, 1.0)

        anchor_value = float(np.clip(self.anchor_lab[0], 0.0, 1.0))
        anchor_map = np.full(fallback_l.shape, anchor_value * 255.0, dtype=np.float32)
        fallback = fallback_l.astype(np.float32)
        blended = weight * anchor_map + (1.0 - weight) * fallback

        template_mask = weight
        if reference_mask is not None:
            template_mask = np.clip(np.maximum(template_mask, reference_mask), 0.0, 1.0)

        return np.clip(blended, 0, 255).astype(np.uint8), template_mask


@dataclass
class TemporalStabilizerState:
    prev_frame: Optional[Array] = None
    prev_gray: Optional[Array] = None
    prev_matte: Optional[Array] = None
    ema_matte: Optional[Array] = None
    last_flow_forward: Optional[Array] = None
    last_occlusion: Optional[Array] = None
    last_motion_gating: Optional[Array] = None
    last_edge_gate: Optional[Array] = None
    edge_flip_sign_map: Optional[Array] = None
    edge_flip_probability_map: Optional[Array] = None
    edge_flip_suppression_map: Optional[Array] = None
    last_edge_flip_prob_mean: float = 0.0
    last_edge_flip_prob_hair: float = float("nan")
    last_edge_debounce_mask_mean: float = 0.0
    last_edge_debounce_mask_hair: float = float("nan")
    last_edge_debounce_pull_mean: float = 0.0
    last_edge_debounce_pull_hair: float = float("nan")
    last_hf_energy_map: Optional[Array] = None
    last_hf_energy_valid: bool = False
    edge_memory_prior: Optional[Array] = None
    edge_memory_confidence: Optional[Array] = None
    last_edge_memory_prior: Optional[Array] = None
    last_edge_memory_confidence: Optional[Array] = None
    hf_energy_median: float = 0.0
    hf_energy_iqr: float = 1.0
    hf_energy_stats_valid: bool = False
    last_parallax_confidence: Optional[Array] = None
    last_parallax_valid: bool = False
    parallax_relax_map: Optional[Array] = None
    shimmer_bias_map: Optional[Array] = None
    last_parallax_relax_mean: float = float("nan")
    last_parallax_relax_hair: float = float("nan")
    last_shimmer_bias_mean: float = float("nan")
    last_shimmer_bias_hair: float = float("nan")
    prev_face_mask: Optional[Array] = None
    prev_l_raw: Optional[Array] = None
    prev_l_normalized: Optional[Array] = None
    face_exposure_memory: FaceExposureMemory = field(default_factory=FaceExposureMemory)
    last_edge_tether_mean: float = 0.0
    last_edge_tether_abs: float = 0.0
    edge_luma_confidence_map: Optional[Array] = None
    edge_luma_drift_map: Optional[Array] = None
    edge_drift_median: float = 0.0
    edge_drift_mad: float = 1.0
    edge_drift_stats_valid: bool = False
    last_edge_drift_mean: float = 0.0
    last_edge_drift_face: float = float("nan")
    hair_cache: Optional[Array] = None
    hair_cache_confidence: Optional[Array] = None
    last_hair_cache_weight: float = 0.0
    last_hair_cache_coverage: float = 0.0
    last_phase_residual_map: Optional[Array] = None
    last_phase_residual_mean: float = 0.0
    last_phase_residual_hair: float = float("nan")
    tefr_fast_buffer: Optional[Array] = None
    tefr_slow_buffer: Optional[Array] = None
    tefr_median: float = 0.0
    tefr_mad: float = 1.0
    tefr_stats_valid: bool = False
    last_tefr_map: Optional[Array] = None
    last_tefr_budget_mean: float = 0.0
    last_tefr_budget_hair: float = float("nan")
    spectral_history: list[Array] = field(default_factory=list)
    last_spectral_energy: float = 0.0
    last_spectral_suppression: float = 0.0
    last_exposure_delta_mean: float = 0.0
    last_exposure_delta_face: float = float("nan")
    last_exposure_gain_mean: float = 1.0
    last_exposure_gain_face: float = float("nan")
    last_face_mask_ratio: float = 0.0
    last_exposure_drift_pre: float = 0.0
    last_exposure_drift_post: float = 0.0
    last_chroma_delta_mean: float = 0.0
    last_chroma_delta_face: float = float("nan")
    last_chroma_gain_mean: float = 0.0
    last_chroma_gain_face: float = float("nan")
    last_chroma_drift_pre: float = 0.0
    last_chroma_drift_post: float = 0.0
    last_chroma_bias: tuple[float, float] = (0.0, 0.0)
    last_learned_alpha_mean: float = float("nan")
    last_learned_alpha_std: float = float("nan")
    last_learned_uncertainty_mean: float = float("nan")
    last_face_anchor_confidence: float = 0.0
    last_face_anchor_drift_l: float = float("nan")
    last_face_anchor_drift_ab: float = float("nan")
    last_face_anchor_target_l: float = float("nan")
    # Depth-related state for 3D-aware matting
    prev_depth: Optional[Array] = None
    last_depth: Optional[Array] = None
    # Controller state for stress-aware adaptation
    stress_fcd_history: list[float] = field(default_factory=list)
    stress_hf_history: list[float] = field(default_factory=list)
    stress_gate_history: list[float] = field(default_factory=list)
    stress_tefr_history: list[float] = field(default_factory=list)
    temporal_edge_stress: float = 0.0
    edge_tether_gain: float = 1.0
    spectral_blend_gain: float = 1.0
    edge_attention_gain: float = 1.0
    last_stress_fcd: float = 0.0
    last_stress_hf: float = 0.0
    last_stress_gate: float = 0.0
    last_stress_tefr: float = 0.0
    last_temporal_edge_stress: float = 0.0
    last_edge_tether_gain_applied: float = 1.0
    last_spectral_blend_gain_applied: float = 1.0
    last_edge_attention_gain_applied: float = 1.0


@dataclass
class TemporalStabilizer:
    """Edge-consistent temporal stabilizer (EC-TSS)."""

    exposure_hist_clip: float = 2.0
    exposure_smoothing: float = 0.6
    enable_chroma_tether: bool = True
    chroma_tether_strength: float = 0.65
    chroma_tether_clip: float = 18.0
    chroma_face_min_ratio: float = 0.01
    chroma_background_floor: float = 0.2
    chroma_mask_blur: int = 15
    chroma_tether_temporal: float = 0.5
    fusion_alpha: float = 0.7
    flow_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15
    flow_iterations: int = 3
    flow_poly_n: int = 5
    flow_poly_sigma: float = 1.2
    confidence_sigma: float = 10.0
    confidence_floor: float = 0.05
    uncertainty_window: int = 9
    ema_strength: float = 0.85
    clamp_percentile: float = 0.995
    clamp_max_change: float = 0.2
    occlusion_threshold: float = DEFAULT_OCCLUSION_THRESHOLD
    motion_gate_strength: float = 0.75
    edge_gate_strength: float = 0.6
    parallax_relax_threshold: float = 0.35
    parallax_relax_gain: float = 7.0
    parallax_relax_sigma: float = 1.4
    parallax_relax_gate_scale: float = 0.45
    shimmer_bias_gate_scale: float = 0.6
    shimmer_bias_sigma: float = 1.8
    shimmer_bias_hair_weight: float = 0.85
    shimmer_bias_face_weight: float = 0.3
    hair_mask_threshold: float = 0.25
    spectral_relax_discount: float = 0.35
    spectral_shimmer_boost: float = 0.55
    enable_edge_tether: bool = True
    edge_tether_strength: float = 0.12
    edge_tether_threshold: float = 0.45
    edge_tether_clip: float = 0.12
    edge_tether_sigma: float = 1.1
    edge_tether_bandwidth: float = 2.2
    edge_tether_clahe_clip: float = 2.0
    edge_tether_clahe_weight: float = 0.35
    edge_tether_mad_smoothing: float = 0.25
    enable_histogram: bool = True
    enable_face_prior: bool = True
    enable_occlusion: bool = True
    enable_motion_gating: bool = True
    enable_edge_gating: bool = True
    enable_edge_memory: bool = True
    enable_edge_debounce: bool = True
    enable_edge_attention: bool = True
    enable_edge_attention_autogain: bool = True
    edge_attention_base_alpha: float = 0.85
    edge_attention_mix: float = 0.55
    edge_attention_gain_range: float = 0.25
    enable_uncertainty: bool = True
    enable_guided_refinement: bool = True
    enable_halo_cleanup: bool = True
    halo_cleanup_strength: float = 0.12
    halo_cleanup_blur: int = 9
    halo_cleanup_edge_threshold: float = 0.02
    halo_cleanup_low_threshold: int = 35
    halo_cleanup_high_threshold: int = 140
    enable_clamping: bool = True
    enable_edge_spectral: bool = True
    enable_hair_cache: bool = True
    hair_cache_decay: float = 0.85
    hair_cache_confidence_decay: float = 0.75
    hair_cache_strength: float = 0.55
    hair_cache_threshold: float = 0.25
    hair_cache_max_boost: float = 0.65
    hair_cache_motion_sensitivity: float = 0.5
    hair_cache_confidence_boost: float = 0.3
    edge_memory_decay: float = 0.82
    edge_memory_confidence_decay: float = 0.9
    edge_memory_gate_sensitivity: float = 0.65
    edge_memory_edge_threshold: float = 0.08
    edge_memory_blend: float = 0.35
    edge_memory_confidence_boost: float = 0.6
    edge_memory_push: float = 0.4
    edge_memory_grad_weight: float = 0.6
    edge_debounce_decay: float = 0.88
    edge_debounce_threshold: float = 0.03
    edge_debounce_strength: float = 0.6
    edge_debounce_sigma: float = 1.15
    edge_debounce_gate: float = 0.35
    edge_debounce_motion_threshold: float = 0.4
    spectral_window: int = 5
    spectral_edge_threshold: float = 0.35
    spectral_blend: float = 0.85
    spectral_highfreq_residual: float = 0.2
    spectral_min_cutoff: float = 0.1
    spectral_max_cutoff: float = 0.6
    spectral_flow_reference: float = 4.5
    spectral_rolloff: float = 0.3
    enable_tefr: bool = True
    tefr_fast_alpha: float = 0.55
    tefr_slow_alpha: float = 0.18
    tefr_stats_smoothing: float = 0.35
    tefr_mad_scale: float = 1.6
    tefr_budget_smoothing: float = 0.45
    tefr_blur_sigma: float = 1.2
    tefr_motion_sensitivity: float = 0.7
    tefr_gate_floor: float = 0.15
    tefr_min_coverage: float = 5e-4
    hf_energy_smoothing: float = 0.35
    hf_energy_iqr_scale: float = 2.5
    # Stress-aware controller parameters
    stress_window: int = 12
    stress_weight_fcd: float = 0.45
    stress_weight_hf: float = 0.35
    stress_weight_gate: float = 0.20
    stress_weight_tefr: float = 0.25
    stress_max_deviation: float = 3.0
    stress_mad_scale: float = 1.4826
    stress_mad_epsilon: float = 1e-6
    stress_smoothing: float = 0.35
    stress_gain_smoothing: float = 0.4
    stress_neutral: float = 0.45
    stress_edge_mix: float = 0.5
    edge_tether_gain_range: float = 0.4
    spectral_blend_gain_range: float = 0.35
    # Depth-aware 3D matting parameters
    enable_depth: bool = False
    depth_model_path: Optional[Path] = None
    depth_weight: float = 0.3  # Weight for depth-based foreground/background separation
    depth_threshold: float = 0.5  # Depth threshold for foreground detection
    # Multi-scale fusion parameters
    enable_multiscale: bool = True
    multiscale_levels: int = 3  # Number of pyramid levels
    multiscale_coarse_alpha: float = 0.90  # Aggressive fusion at coarse scales
    multiscale_fine_alpha: float = 0.70  # Conservative fusion at fine scales
    # Learned fusion parameters
    enable_learned_fusion: bool = False
    learned_fusion_device: str = "cuda"
    learned_fusion_weights: Optional[Path] = None
    learned_uncertainty_weights: Optional[Path] = None
    learned_fusion_uncertainty_weight: float = 0.3
    state: TemporalStabilizerState = field(default_factory=TemporalStabilizerState)
    _depth_estimator: Optional[object] = field(default=None, init=False, repr=False)
    _depth_stabilizer: Optional[object] = field(default=None, init=False, repr=False)
    _multiscale_fusion: Optional[object] = field(default=None, init=False, repr=False)
    _face_prior: Optional[FacePrior] = field(default=None, init=False, repr=False)
    _edge_spectral_filter: Optional[EdgeSpectralFilter] = field(default=None, init=False, repr=False)
    _learned_fusion: Optional[object] = field(default=None, init=False, repr=False)
    _edge_attention_module: Optional[object] = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self.state = TemporalStabilizerState()
        if self._depth_stabilizer is not None and hasattr(self._depth_stabilizer, 'reset'):
            self._depth_stabilizer.reset()
        if self._face_prior is not None:
            self._face_prior.reset()

    def _init_multiscale_fusion(self) -> None:
        """Initialize multi-scale fusion module."""
        if not self.enable_multiscale:
            return

        if not MULTISCALE_AVAILABLE:
            import warnings
            warnings.warn(
                "Multi-scale fusion requested but module not available. "
                "Falling back to single-scale fusion.",
                RuntimeWarning
            )
            self.enable_multiscale = False
            return

        if self._multiscale_fusion is None:
            self._multiscale_fusion = MultiScaleFusion(
                num_levels=self.multiscale_levels,
                coarse_alpha=self.multiscale_coarse_alpha,
                fine_alpha=self.multiscale_fine_alpha,
            )

    def _init_learned_fusion(self) -> None:
        """Initialize the learned adaptive fusion module if requested."""
        if not self.enable_learned_fusion or self._learned_fusion is not None:
            return

        if not LEARNED_FUSION_AVAILABLE:
            import warnings

            warnings.warn(
                "Learned fusion requested but dependencies are unavailable. "
                "Falling back to hand-crafted fusion.",
                RuntimeWarning,
            )
            self.enable_learned_fusion = False
            return

        try:
            fusion = AdaptiveTemporalFusion(
                device=self.learned_fusion_device,
                use_learned_fusion=True,
                uncertainty_weight=self.learned_fusion_uncertainty_weight,
            )
            if self.learned_fusion_weights or self.learned_uncertainty_weights:
                fusion.load_models(
                    fusion_path=str(self.learned_fusion_weights) if self.learned_fusion_weights else None,
                    uncertainty_path=(
                        str(self.learned_uncertainty_weights) if self.learned_uncertainty_weights else None
                    ),
                )
            self._learned_fusion = fusion
        except Exception as exc:  # pragma: no cover - defensive guard
            import warnings

            warnings.warn(
                f"Failed to initialize learned fusion ({exc}). "
                "Falling back to classical adaptive fusion.",
                RuntimeWarning,
            )
            self._learned_fusion = None
            self.enable_learned_fusion = False

    def _get_edge_attention_module(self) -> Optional["EdgeAwareAttentionModule"]:
        """Return (and lazily initialize) the analytic edge attention helper."""
        if not self.enable_edge_attention or not EDGE_ATTENTION_AVAILABLE:
            return None
        if self._edge_attention_module is None:
            self._edge_attention_module = EdgeAwareAttentionModule()
        return self._edge_attention_module

    def _init_depth_modules(self) -> None:
        """Initialize depth estimation and stabilization modules."""
        if not self.enable_depth:
            return

        if not DEPTH_AVAILABLE:
            import warnings
            warnings.warn(
                "Depth-aware matting requested but depth_stabilizer module not available. "
                "Proceeding without depth features. Install with: pip install torch torchvision",
                RuntimeWarning
            )
            self.enable_depth = False  # Disable to avoid repeated warnings
            return

        if self._depth_estimator is None:
            try:
                self._depth_estimator = MiDaSDepthEstimator(model_path=self.depth_model_path)
            except Exception as e:
                import warnings
                warnings.warn(
                    f"Failed to initialize depth estimator: {e}\n"
                    "Proceeding without depth features.",
                    RuntimeWarning
                )
                self.enable_depth = False
                return

        if self._depth_stabilizer is None:
                self._depth_stabilizer = DepthStabilizer(
                    flow_scale=self.flow_scale,
                    flow_levels=self.flow_levels,
                    flow_winsize=self.flow_winsize,
                    flow_iterations=self.flow_iterations,
                    flow_poly_n=self.flow_poly_n,
                    flow_poly_sigma=self.flow_poly_sigma,
                )

    def _get_edge_spectral_filter(self) -> Optional[EdgeSpectralFilter]:
        if not self.enable_edge_spectral:
            return None
        if self._edge_spectral_filter is None:
            self._edge_spectral_filter = EdgeSpectralFilter(
                window=self.spectral_window,
                edge_threshold=self.spectral_edge_threshold,
                blend_strength=self.spectral_blend,
                high_freq_residual=self.spectral_highfreq_residual,
                min_cutoff=self.spectral_min_cutoff,
                max_cutoff=self.spectral_max_cutoff,
                flow_reference=self.spectral_flow_reference,
                rolloff=self.spectral_rolloff,
            )
        return self._edge_spectral_filter

    # Temporal stress controller --------------------------------------------
    def _append_stress_history(self, history: list[float], value: float) -> None:
        history.append(float(value))
        window = max(1, int(round(self.stress_window)))
        if len(history) > window:
            del history[:-window]

    def _normalize_stress_signal(self, value: float, history: list[float]) -> float:
        if len(history) < 3:
            return 0.0
        window = max(1, int(round(self.stress_window)))
        recent = np.array(history[-window:], dtype=np.float32)
        median = float(np.median(recent))
        mad = float(np.median(np.abs(recent - median)))
        scale = max(mad * self.stress_mad_scale, self.stress_mad_epsilon)
        if scale <= 0.0:
            return 0.0
        normalized = (value - median) / scale
        if normalized < 0.0:
            return 0.0
        return float(np.clip(normalized, 0.0, self.stress_max_deviation))

    def _compute_controller_gain(self, stress: float, previous: float, gain_range: float) -> float:
        if gain_range <= 0.0:
            return 1.0
        offset = np.clip(stress - self.stress_neutral, -0.5, 0.5)
        target = 1.0 + (offset / 0.5) * gain_range
        lower = 1.0 - gain_range
        upper = 1.0 + gain_range
        target = float(np.clip(target, lower, upper))
        alpha = np.clip(self.stress_gain_smoothing, 0.0, 1.0)
        gain = (1.0 - alpha) * float(previous) + alpha * target
        return float(np.clip(gain, lower, upper))

    def _update_temporal_stress(
        self,
        current_matte: Array,
        warped_prev: Optional[Array],
        edge_gate: Optional[Array],
    ) -> None:
        if warped_prev is None:
            self.state.temporal_edge_stress = 0.0
            self.state.edge_tether_gain = 1.0
            self.state.spectral_blend_gain = 1.0
            self.state.edge_attention_gain = 1.0
            self.state.last_stress_fcd = 0.0
            self.state.last_stress_hf = 0.0
            self.state.last_stress_gate = 0.0
            self.state.last_temporal_edge_stress = 0.0
            self.state.last_edge_tether_gain_applied = 1.0
            self.state.last_spectral_blend_gain_applied = 1.0
            self.state.last_edge_attention_gain_applied = 1.0
            return

        current = current_matte.astype(np.float32)
        prev = np.nan_to_num(warped_prev.astype(np.float32), nan=0.0)
        diff = current - prev
        abs_diff = np.abs(diff)
        fcd_value = float(np.mean(abs_diff))
        laplacian = cv2.Laplacian(diff, cv2.CV_32F, ksize=3)
        hf_energy = np.square(laplacian)
        hf_value = float(np.mean(hf_energy))

        gate_metric = 0.0
        if edge_gate is not None:
            gate_map = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
            gate_metric = float(np.mean(gate_map))
            gate_sum = float(gate_map.sum())
            if gate_sum > 1e-6:
                mixed = np.clip(self.stress_edge_mix, 0.0, 1.0)
                fcd_edges = float((abs_diff * gate_map).sum() / (gate_sum + 1e-6))
                hf_edges = float((hf_energy * gate_map).sum() / (gate_sum + 1e-6))
                fcd_value = (1.0 - mixed) * fcd_value + mixed * fcd_edges
                hf_value = (1.0 - mixed) * hf_value + mixed * hf_edges

        self.state.last_stress_fcd = fcd_value
        self.state.last_stress_hf = hf_value
        self.state.last_stress_gate = gate_metric

        self._append_stress_history(self.state.stress_fcd_history, fcd_value)
        self._append_stress_history(self.state.stress_hf_history, hf_value)
        self._append_stress_history(self.state.stress_gate_history, gate_metric)

        norm_fcd = self._normalize_stress_signal(fcd_value, self.state.stress_fcd_history)
        norm_hf = self._normalize_stress_signal(hf_value, self.state.stress_hf_history)
        norm_gate = self._normalize_stress_signal(gate_metric, self.state.stress_gate_history)

        weights = np.array(
            [
                max(self.stress_weight_fcd, 0.0),
                max(self.stress_weight_hf, 0.0),
                max(self.stress_weight_gate, 0.0),
            ],
            dtype=np.float32,
        )
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            weights = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            weight_sum = 1.0
        weights /= weight_sum

        denom = max(self.stress_max_deviation, 1e-3)
        stress_components = np.array(
            [
                norm_fcd / denom,
                norm_hf / denom,
                norm_gate / denom,
            ],
            dtype=np.float32,
        )
        stress = float(np.clip(np.dot(weights, stress_components), 0.0, 1.0))

        alpha = np.clip(self.stress_smoothing, 0.0, 1.0)
        if len(self.state.stress_fcd_history) > 1:
            stress = (1.0 - alpha) * self.state.temporal_edge_stress + alpha * stress
        self.state.temporal_edge_stress = stress
        self.state.last_temporal_edge_stress = stress

        edge_gain = self._compute_controller_gain(
            stress,
            self.state.edge_tether_gain,
            max(self.edge_tether_gain_range, 0.0),
        )
        spectral_gain = self._compute_controller_gain(
            stress,
            self.state.spectral_blend_gain,
            max(self.spectral_blend_gain_range, 0.0),
        )
        attn_gain = 1.0
        if self.enable_edge_attention and self.enable_edge_attention_autogain:
            prev_attn = getattr(self.state, "edge_attention_gain", 1.0)
            attn_gain = self._compute_controller_gain(
                stress,
                prev_attn,
                max(self.edge_attention_gain_range, 0.0),
            )
        self.state.edge_tether_gain = edge_gain
        self.state.spectral_blend_gain = spectral_gain
        self.state.edge_attention_gain = attn_gain
        self.state.last_edge_tether_gain_applied = edge_gain
        self.state.last_spectral_blend_gain_applied = spectral_gain
        self.state.last_edge_attention_gain_applied = attn_gain

    def _compute_edge_frequency_map(
        self,
        current_matte: Array,
        warped_prev: Optional[Array],
        edge_gate: Optional[Array],
        occlusion: Optional[Array],
    ) -> Optional[Array]:
        """Compute a normalized high-frequency energy proxy for fragile edges."""

        if warped_prev is None:
            self.state.last_hf_energy_map = None
            self.state.last_hf_energy_valid = False
            return None

        current = np.nan_to_num(current_matte.astype(np.float32), nan=0.0)
        prev = np.nan_to_num(warped_prev.astype(np.float32), nan=0.0)
        diff = current - prev

        laplacian = cv2.Laplacian(diff, cv2.CV_32F, ksize=3)
        hf_energy = np.square(laplacian)
        hf_energy = cv2.GaussianBlur(hf_energy, (3, 3), 0)

        finite = hf_energy[np.isfinite(hf_energy)]
        if finite.size == 0:
            self.state.last_hf_energy_map = None
            self.state.last_hf_energy_valid = False
            return None

        sample_median = float(np.median(finite))
        q1 = float(np.percentile(finite, 25.0))
        q3 = float(np.percentile(finite, 75.0))
        sample_iqr = max(q3 - q1, 1e-6)

        alpha = float(np.clip(self.hf_energy_smoothing, 0.0, 1.0))
        if not self.state.hf_energy_stats_valid:
            median = sample_median
            iqr = sample_iqr
            self.state.hf_energy_stats_valid = True
        else:
            median = (1.0 - alpha) * float(self.state.hf_energy_median) + alpha * sample_median
            iqr = (1.0 - alpha) * float(self.state.hf_energy_iqr) + alpha * sample_iqr

        iqr = max(iqr, 1e-6)
        self.state.hf_energy_median = median
        self.state.hf_energy_iqr = iqr

        scale = max(self.hf_energy_iqr_scale * iqr, 1e-6)
        normalized = (hf_energy - median) / scale
        normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)

        if occlusion is not None:
            occ = np.clip(occlusion.astype(np.float32), 0.0, 1.0)
            normalized *= occ

        if edge_gate is not None:
            gate = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
            normalized *= gate

        normalized = cv2.GaussianBlur(normalized, (3, 3), 0)
        normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)

        self.state.last_hf_energy_map = normalized
        self.state.last_hf_energy_valid = True
        return normalized

    def _temporal_edge_frequency_regulator(
        self,
        matte: Array,
        flow_forward: Optional[Array],
        *,
        motion_gating: Optional[Array],
        edge_gate: Optional[Array],
        occlusion: Optional[Array],
        hair_mask: Optional[Array],
    ) -> Optional[Array]:
        """Estimate sustained shimmer and return a per-pixel damping map."""

        if not self.enable_tefr or flow_forward is None:
            self.state.last_tefr_map = None
            self.state.last_tefr_budget_mean = 0.0
            self.state.last_tefr_budget_hair = float("nan")
            return None

        current = np.clip(matte.astype(np.float32), 0.0, 1.0)
        fast_prev = self.state.tefr_fast_buffer
        slow_prev = self.state.tefr_slow_buffer
        if fast_prev is None or fast_prev.shape != current.shape:
            fast_advected = current.copy()
        else:
            fast_advected = self.warp(fast_prev.astype(np.float32), flow_forward)
        if slow_prev is None or slow_prev.shape != current.shape:
            slow_advected = current.copy()
        else:
            slow_advected = self.warp(slow_prev.astype(np.float32), flow_forward)

        fast_alpha = float(np.clip(self.tefr_fast_alpha, 0.0, 1.0))
        slow_alpha = float(np.clip(self.tefr_slow_alpha, 0.0, 1.0))
        fast_track = fast_advected + fast_alpha * (current - fast_advected)
        slow_track = slow_advected + slow_alpha * (current - slow_advected)
        response = np.abs(fast_track - slow_track)

        gate = np.ones_like(current, dtype=np.float32)
        if edge_gate is not None and edge_gate.shape == gate.shape:
            gate *= np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
        if motion_gating is not None and motion_gating.shape == gate.shape:
            motion_term = np.clip(1.0 - motion_gating.astype(np.float32), 0.0, 1.0)
            motion_power = max(self.tefr_motion_sensitivity, 1e-3)
            gate *= np.power(motion_term + 1e-6, motion_power)
        if occlusion is not None and occlusion.shape == gate.shape:
            gate *= np.clip(occlusion.astype(np.float32), 0.0, 1.0)
        hair_term = None
        if hair_mask is not None and hair_mask.shape == gate.shape:
            hair_term = np.clip(hair_mask.astype(np.float32), 0.0, 1.0)
            gate *= np.clip(hair_term + self.tefr_gate_floor, 0.0, 1.0)
        else:
            gate *= 1.0
        gate = np.clip(gate + float(self.tefr_gate_floor), 0.0, 1.0)

        stats_mask = gate > 0.05
        selection = response[stats_mask]
        if selection.size < 64:
            selection = response.ravel()
        if selection.size == 0:
            self.state.last_tefr_map = None
            self.state.last_tefr_budget_mean = 0.0
            self.state.last_tefr_budget_hair = float("nan")
            self.state.tefr_fast_buffer = fast_track.astype(np.float32)
            self.state.tefr_slow_buffer = slow_track.astype(np.float32)
            return None

        sample_median = float(np.median(selection))
        deviations = np.abs(selection - sample_median)
        sample_mad = float(np.median(deviations) * self.tefr_mad_scale + 1e-6)

        stats_alpha = float(np.clip(self.tefr_stats_smoothing, 0.0, 1.0))
        if not self.state.tefr_stats_valid:
            median = sample_median
            mad = sample_mad
            self.state.tefr_stats_valid = True
        else:
            median = (1.0 - stats_alpha) * float(self.state.tefr_median) + stats_alpha * sample_median
            mad = (1.0 - stats_alpha) * float(self.state.tefr_mad) + stats_alpha * sample_mad
        mad = max(mad, 1e-4)

        normalized = np.clip((response - median) / mad, 0.0, 1.0)
        normalized *= gate
        if self.tefr_blur_sigma > 0.0:
            normalized = cv2.GaussianBlur(normalized, (0, 0), float(self.tefr_blur_sigma))
            normalized = np.clip(normalized, 0.0, 1.0)

        weight = gate
        denom = float(weight.sum())
        if denom > 1e-6:
            budget_raw = float((normalized * weight).sum() / denom)
        else:
            budget_raw = 0.0

        if hair_term is not None:
            hair_sum = float(hair_term.sum())
            if hair_sum > 1e-6:
                budget_hair_raw = float((normalized * hair_term).sum() / hair_sum)
            else:
                budget_hair_raw = float("nan")
        else:
            budget_hair_raw = float("nan")

        budget_smooth = float(np.clip(self.tefr_budget_smoothing, 0.0, 1.0))
        prev_budget = self.state.last_tefr_budget_mean
        if np.isfinite(prev_budget):
            budget = (1.0 - budget_smooth) * prev_budget + budget_smooth * budget_raw
        else:
            budget = budget_raw
        prev_hair_budget = self.state.last_tefr_budget_hair
        if np.isnan(prev_hair_budget):
            budget_hair = budget_hair_raw
        else:
            budget_hair = (
                (1.0 - budget_smooth) * prev_hair_budget + budget_smooth * budget_hair_raw
                if np.isfinite(budget_hair_raw)
                else prev_hair_budget
            )

        self.state.tefr_fast_buffer = fast_track.astype(np.float32)
        self.state.tefr_slow_buffer = slow_track.astype(np.float32)
        self.state.tefr_median = float(median)
        self.state.tefr_mad = float(mad)
        self.state.last_tefr_map = normalized.astype(np.float32)
        self.state.last_tefr_budget_mean = budget
        self.state.last_tefr_budget_hair = budget_hair
        return self.state.last_tefr_map

    # Hairline reservoir ---------------------------------------------------
    def _apply_hairline_reservoir(
        self,
        stabilized: Array,
        raw_matte: Array,
        frame_gray: Array,
        edge_gate: Optional[Array],
        motion_gating: Optional[Array],
        occlusion: Optional[Array],
        face_mask: Optional[Array],
        hair_mask_override: Optional[Array] = None,
    ) -> Array:
        """Cache high-confidence hairlines and re-inject them when shimmer spikes."""

        if not self.enable_hair_cache:
            self.state.last_hair_cache_weight = 0.0
            self.state.last_hair_cache_coverage = 0.0
            return stabilized

        matte_src = raw_matte.astype(np.float32)
        gray_src = frame_gray.astype(np.float32)
        if hair_mask_override is not None:
            hair_mask = hair_mask_override.astype(np.float32)
        else:
            hair_mask = estimate_hairline_mask(
                matte_src,
                gray_src,
                edge_gate=edge_gate,
                motion_gating=motion_gating,
            )

        # Restrict to the face/hair band if a face prior is available
        if face_mask is not None:
            face = np.clip(face_mask.astype(np.float32), 0.0, 1.0)
            if face.size:
                kernel = np.ones((5, 5), np.uint8)
                band = cv2.morphologyEx(face, cv2.MORPH_GRADIENT, kernel)
                band = cv2.GaussianBlur(band, (9, 9), 0)
                hair_mask *= np.clip(band * 2.0 + 0.1, 0.0, 1.0)

        hair_mask = np.clip(hair_mask, 0.0, 1.0).astype(np.float32)
        coverage = float(np.mean(hair_mask)) if hair_mask.size else 0.0
        if coverage < 1e-4:
            if self.state.hair_cache_confidence is not None:
                decay = float(np.clip(self.hair_cache_confidence_decay, 0.0, 1.0))
                self.state.hair_cache_confidence *= decay
            self.state.last_hair_cache_weight = 0.0
            self.state.last_hair_cache_coverage = coverage
            return stabilized

        ones = np.ones_like(hair_mask, dtype=np.float32)
        occlusion_map = (
            np.clip(occlusion.astype(np.float32), 0.0, 1.0)
            if occlusion is not None
            else ones
        )
        motion_map = (
            np.clip(motion_gating.astype(np.float32), 0.0, 1.0)
            if motion_gating is not None
            else np.zeros_like(hair_mask, dtype=np.float32)
        )
        edge_map = (
            np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
            if edge_gate is not None
            else np.zeros_like(hair_mask, dtype=np.float32)
        )

        motion_block = np.clip(1.0 - self.hair_cache_motion_sensitivity * motion_map, 0.0, 1.0)
        stable_band = np.clip(1.0 - edge_map, 0.0, 1.0)
        update_weight = hair_mask * occlusion_map * motion_block * stable_band
        update_weight = cv2.GaussianBlur(update_weight, (5, 5), 0)
        update_weight = np.clip(update_weight, 0.0, 1.0)

        apply_weight = hair_mask * occlusion_map * motion_block
        apply_weight = np.clip(apply_weight, 0.0, 1.0)
        if edge_gate is not None:
            apply_weight = apply_weight * np.clip(edge_map, 0.0, 1.0)
        apply_weight = cv2.GaussianBlur(apply_weight, (5, 5), 0)
        apply_weight = np.clip(apply_weight, 0.0, 1.0)

        conf_prev = self.state.hair_cache_confidence
        if conf_prev is None or conf_prev.shape != hair_mask.shape:
            conf_prev = np.zeros_like(hair_mask, dtype=np.float32)
        conf_decay = float(np.clip(self.hair_cache_confidence_decay, 0.0, 1.0))
        conf_target = np.clip(
            update_weight * (1.0 + self.hair_cache_confidence_boost * hair_mask),
            0.0,
            1.0,
        )
        confidence = conf_decay * conf_prev + (1.0 - conf_decay) * conf_target

        cache_prev = self.state.hair_cache
        if cache_prev is None or cache_prev.shape != stabilized.shape:
            cache_prev = stabilized.astype(np.float32).copy()
        else:
            cache_prev = cache_prev.astype(np.float32)
        cache_decay = float(np.clip(self.hair_cache_decay, 0.0, 1.0))
        alpha = np.clip((1.0 - cache_decay) * update_weight, 0.0, 1.0)
        cache = cache_prev * (1.0 - alpha) + stabilized * alpha

        limited_delta = cache - stabilized
        threshold = max(self.hair_cache_threshold, 1e-3)
        max_boost = max(self.hair_cache_max_boost, threshold + 1e-3)
        magnitude = np.abs(limited_delta)
        scaled = np.clip((magnitude - threshold) / (max_boost - threshold + 1e-6), 0.0, 1.0)
        correction = np.sign(limited_delta) * magnitude * scaled
        correction *= self.hair_cache_strength
        correction *= confidence * apply_weight
        correction = np.clip(correction, -max_boost, max_boost)

        applied = np.abs(correction) > 1e-4
        if np.any(applied):
            weight = float(np.mean((confidence * apply_weight)[applied]))
        else:
            weight = 0.0

        result = np.clip(stabilized + correction, 0.0, 1.0).astype(np.float32)
        self.state.hair_cache = cache.astype(np.float32)
        self.state.hair_cache_confidence = confidence.astype(np.float32)
        self.state.last_hair_cache_weight = weight
        self.state.last_hair_cache_coverage = coverage
        return result

    # Parallax-aware gating ------------------------------------------------
    def _resize_map_like(self, source: Array, target_shape: Tuple[int, int]) -> Array:
        """Resize ``source`` to ``target_shape`` (H, W) using bilinear sampling."""

        if source.shape == target_shape:
            return source.astype(np.float32)
        height, width = target_shape
        return cv2.resize(
            source.astype(np.float32),
            (int(width), int(height)),
            interpolation=cv2.INTER_LINEAR,
        )

    def _update_parallax_relaxation_maps(
        self,
        parallax_confidence: Optional[Array],
        matte: Array,
        frame_gray: Array,
        *,
        edge_gate: Optional[Array],
        motion_gating: Optional[Array],
        face_mask: Optional[Array],
    ) -> None:
        """Cache soft relax/bias maps that describe depth-supported parallax."""

        def _clear() -> None:
            self.state.parallax_relax_map = None
            self.state.shimmer_bias_map = None
            self.state.last_parallax_relax_mean = float("nan")
            self.state.last_parallax_relax_hair = float("nan")
            self.state.last_shimmer_bias_mean = float("nan")
            self.state.last_shimmer_bias_hair = float("nan")

        if (
            parallax_confidence is None
            or not self.enable_depth
            or not DEPTH_AVAILABLE
            or not self.state.last_parallax_valid
        ):
            _clear()
            return

        matte_ref = matte.astype(np.float32)
        if matte_ref.ndim != 2:
            matte_ref = np.squeeze(matte_ref)
        parallax = np.clip(parallax_confidence.astype(np.float32), 0.0, 1.0)
        if parallax.shape != matte_ref.shape:
            parallax = self._resize_map_like(parallax, matte_ref.shape)

        hair_mask = estimate_hairline_mask(
            matte_ref,
            frame_gray,
            edge_gate=edge_gate,
            motion_gating=motion_gating,
        )
        if face_mask is not None:
            face_mask_f = self._resize_map_like(face_mask.astype(np.float32), matte_ref.shape)
            hair_mask = np.clip(hair_mask * (0.6 + 0.4 * face_mask_f), 0.0, 1.0)
        else:
            face_mask_f = None
        hair_mask = np.clip(hair_mask, 0.0, 1.0).astype(np.float32)

        logits = (parallax - float(self.parallax_relax_threshold)) * float(self.parallax_relax_gain)
        relax = 1.0 / (1.0 + np.exp(-logits))
        if self.parallax_relax_sigma > 0.0:
            relax = cv2.GaussianBlur(relax, (0, 0), float(self.parallax_relax_sigma))
        relax = np.clip(relax, 0.0, 1.0).astype(np.float32)

        shimmer = np.clip(1.0 - parallax, 0.0, 1.0)
        shimmer *= 1.0 + float(self.shimmer_bias_hair_weight) * hair_mask
        if face_mask_f is not None:
            shimmer *= 1.0 + float(self.shimmer_bias_face_weight) * face_mask_f
        if self.shimmer_bias_sigma > 0.0:
            shimmer = cv2.GaussianBlur(shimmer, (0, 0), float(self.shimmer_bias_sigma))
        shimmer = np.clip(shimmer, 0.0, 1.0).astype(np.float32)

        self.state.parallax_relax_map = relax
        self.state.shimmer_bias_map = shimmer

        def _hair_mean(values: Array) -> float:
            mask_bool = hair_mask > float(self.hair_mask_threshold)
            if not np.any(mask_bool):
                return float("nan")
            return float(np.mean(values[mask_bool]))

        self.state.last_parallax_relax_mean = float(np.mean(relax)) if relax.size else float("nan")
        self.state.last_parallax_relax_hair = _hair_mean(relax)
        self.state.last_shimmer_bias_mean = float(np.mean(shimmer)) if shimmer.size else float("nan")
        self.state.last_shimmer_bias_hair = _hair_mean(shimmer)

    # Edge memory ----------------------------------------------------------
    def _edge_memory_features(self, matte: Array, gray_u8: Array) -> Tuple[Array, Array, Array]:
        matte_f = np.clip(matte.astype(np.float32), 0.0, 1.0)
        grad_x = cv2.Sobel(matte_f, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(matte_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        grad_norm = cv2.normalize(grad_mag, None, 0.0, 1.0, cv2.NORM_MINMAX) if grad_mag.size else grad_mag

        gray_f = gray_u8.astype(np.float32) / 255.0
        lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
        lap_abs = np.abs(lap)
        lap_norm = cv2.normalize(lap_abs, None, 0.0, 1.0, cv2.NORM_MINMAX) if lap_abs.size else lap_abs

        grad_norm = cv2.GaussianBlur(grad_norm, (3, 3), 0)
        lap_norm = cv2.GaussianBlur(lap_norm, (3, 3), 0)
        grad_norm = np.clip(grad_norm, 0.0, 1.0).astype(np.float32)
        lap_norm = np.clip(lap_norm, 0.0, 1.0).astype(np.float32)
        grad_weight = float(np.clip(self.edge_memory_grad_weight, 0.0, 1.0))
        combined = np.clip(grad_weight * grad_norm + (1.0 - grad_weight) * lap_norm, 0.0, 1.0)
        combined = cv2.GaussianBlur(combined, (3, 3), 0)
        combined = np.clip(combined, 0.0, 1.0).astype(np.float32)
        return combined, grad_norm, lap_norm

    def _update_edge_memory(
        self,
        matte: Array,
        gray_u8: Array,
        flow_forward: Optional[Array],
        edge_gate: Optional[Array],
        motion_gating: Optional[Array],
        occlusion: Optional[Array],
    ) -> Tuple[Optional[Array], Optional[Array], Optional[Array], Optional[Array]]:
        """Maintain a flow-aligned prior over stable edge intensities."""

        if not self.enable_edge_memory:
            self.state.edge_memory_prior = None
            self.state.edge_memory_confidence = None
            self.state.last_edge_memory_prior = None
            self.state.last_edge_memory_confidence = None
            return None, None, None, None

        matte_f = np.clip(matte.astype(np.float32), 0.0, 1.0)
        combined, _, _ = self._edge_memory_features(matte_f, gray_u8)

        confidence_map = combined.copy()
        if edge_gate is not None:
            gate = np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
            confidence_map *= np.clip(1.0 - self.edge_memory_gate_sensitivity * gate, 0.0, 1.0)
        if occlusion is not None:
            confidence_map *= np.clip(occlusion.astype(np.float32), 0.0, 1.0)
        if motion_gating is not None:
            confidence_map *= np.clip(1.0 - motion_gating.astype(np.float32), 0.0, 1.0)

        threshold = float(np.clip(self.edge_memory_edge_threshold, 0.0, 1.0))
        update_mask = confidence_map > threshold

        prior = self.state.edge_memory_prior
        confidence = self.state.edge_memory_confidence
        if prior is None or confidence is None:
            prior = matte_f.copy()
            confidence = np.zeros_like(matte_f, dtype=np.float32)

        if flow_forward is not None:
            prior = self.warp(prior.astype(np.float32), flow_forward.astype(np.float32))
            confidence = self.warp(confidence.astype(np.float32), flow_forward.astype(np.float32))

        conf_decay = float(np.clip(self.edge_memory_confidence_decay, 0.0, 1.0))
        confidence = np.clip(confidence * conf_decay, 0.0, 1.0)

        if np.any(update_mask):
            blend = float(np.clip(self.edge_memory_decay, 0.0, 1.0))
            boost = float(np.clip(self.edge_memory_confidence_boost, 0.0, 1.0))
            prior_update = prior
            conf_update = confidence
            idx = update_mask
            prior_update[idx] = blend * prior[idx] + (1.0 - blend) * matte_f[idx]
            conf_update[idx] = np.clip(confidence[idx] + boost * confidence_map[idx], 0.0, 1.0)
            prior = prior_update
            confidence = conf_update

        correction = None
        penalty = None
        if prior is not None and confidence is not None:
            pull = float(np.clip(self.edge_memory_blend, 0.0, 1.0))
            if pull > 0.0:
                correction = pull * confidence * (prior - matte_f)
            push = float(np.clip(self.edge_memory_push, 0.0, 1.0))
            deviation = np.abs(matte_f - prior)
            if push > 0.0:
                penalty = np.clip(confidence * np.clip(deviation - push, 0.0, 1.0), 0.0, 1.0)
            else:
                penalty = np.clip(confidence * deviation, 0.0, 1.0)

        self.state.edge_memory_prior = prior.astype(np.float32) if prior is not None else None
        self.state.edge_memory_confidence = confidence.astype(np.float32) if confidence is not None else None
        self.state.last_edge_memory_prior = (
            self.state.edge_memory_prior.copy() if self.state.edge_memory_prior is not None else None
        )
        self.state.last_edge_memory_confidence = (
            self.state.edge_memory_confidence.copy()
            if self.state.edge_memory_confidence is not None
            else None
        )

        return self.state.last_edge_memory_prior, self.state.last_edge_memory_confidence, correction, penalty

    # Exposure normalization -------------------------------------------------
    def _get_face_prior(self) -> Optional[FacePrior]:
        if not self.enable_face_prior:
            return None

        if self._face_prior is None:
            try:
                self._face_prior = FacePrior()
            except Exception as exc:  # pragma: no cover - depends on cv2 data files
                import warnings
                warnings.warn(f"Face prior unavailable ({exc}); disabling face-guided exposure.", RuntimeWarning)
                self.enable_face_prior = False
                return None
        return self._face_prior

    def _estimate_face_mask(self, frame_bgr: Array) -> Optional[Array]:
        prior = self._get_face_prior()
        if prior is None:
            return None
        return prior.estimate_mask(frame_bgr)

    def _apply_face_guided_chroma_tether(
        self,
        current_lab: Array,
        previous_lab: Array,
        current_mask: Optional[Array],
        previous_mask: Optional[Array],
    ) -> dict[str, float]:
        """Clamp LAB chroma drift using face-guided statistics."""

        chroma_diag = {
            "delta_ab": 0.0,
            "delta_ab_face": float("nan"),
            "gain_ab": 0.0,
            "gain_ab_face": float("nan"),
            "drift_ab_pre": 0.0,
            "drift_ab_post": 0.0,
        }

        if not self.enable_chroma_tether:
            return chroma_diag

        ab_before = current_lab[..., 1:].astype(np.float32)
        ab_after = ab_before.copy()
        prev_ab = previous_lab[..., 1:].astype(np.float32)

        def _mask_info(raw_mask: Optional[Array]) -> tuple[Optional[Array], float, float]:
            if raw_mask is None:
                return None, 0.0, 0.0
            mask_f = np.clip(raw_mask.astype(np.float32), 0.0, 1.0)
            mask_sum = float(mask_f.sum())
            ratio = float(mask_sum / (mask_f.size + 1e-6))
            return mask_f, mask_sum, ratio

        current_mask_f, current_mask_sum, current_ratio = _mask_info(current_mask)
        prev_mask_f, prev_mask_sum, prev_ratio = _mask_info(previous_mask)

        def _masked_mean(values: Array, mask_f: Optional[Array], mask_sum: float) -> np.ndarray:
            if mask_f is not None and mask_sum > 1e-5:
                weighted = values * mask_f[..., None]
                norm = mask_sum + 1e-6
                return np.sum(weighted, axis=(0, 1)) / norm
            return np.mean(values.reshape(-1, 2), axis=0)

        current_mean = _masked_mean(ab_before, current_mask_f, current_mask_sum)
        prev_mean = _masked_mean(prev_ab, prev_mask_f, prev_mask_sum)

        def _lab_norm(values: Array) -> Array:
            return (values - 128.0) / 128.0

        chroma_diag["drift_ab_pre"] = float(np.mean(np.abs(_lab_norm(ab_before) - _lab_norm(prev_ab))))

        coverage_ratio = min(current_ratio, prev_ratio)
        min_ratio = max(self.chroma_face_min_ratio, 1e-4)
        coverage_conf = float(np.clip(coverage_ratio / (min_ratio + 1e-6), 0.0, 1.0))
        confidence = max(coverage_conf, self.chroma_background_floor)
        confidence = float(np.clip(confidence, 0.0, 1.0))

        clip_value = max(self.chroma_tether_clip, 1.0)
        delta = prev_mean - current_mean
        delta_clipped = np.clip(delta, -clip_value, clip_value)
        target_shift = delta_clipped * (self.chroma_tether_strength * confidence)

        temporal = float(np.clip(self.chroma_tether_temporal, 0.0, 1.0))
        prev_bias = np.array(self.state.last_chroma_bias, dtype=np.float32)
        applied_shift = temporal * prev_bias + (1.0 - temporal) * target_shift

        if np.allclose(applied_shift, 0.0, atol=1e-3):
            chroma_diag["drift_ab_post"] = chroma_diag["drift_ab_pre"]
            self.state.last_chroma_bias = (float(applied_shift[0]), float(applied_shift[1]))
            return chroma_diag

        if current_mask_f is None:
            weight_map = np.ones(ab_before.shape[:2], dtype=np.float32)
        else:
            kernel = max(int(self.chroma_mask_blur), 1)
            if kernel % 2 == 0:
                kernel += 1
            weight_map = cv2.GaussianBlur(current_mask_f, (kernel, kernel), 0)
            weight_map = np.clip(weight_map, 0.0, 1.0)
            if self.chroma_background_floor > 0.0:
                weight_map = (
                    (1.0 - self.chroma_background_floor) * weight_map + self.chroma_background_floor
                )

        shift = applied_shift.reshape(1, 1, 2)
        ab_after = ab_after + shift * weight_map[..., None]
        ab_after = np.clip(ab_after, 0.0, 255.0)
        current_lab[..., 1:] = ab_after.astype(np.uint8)

        delta_map = np.mean(np.abs(ab_after - ab_before), axis=2) / 255.0
        chroma_diag["delta_ab"] = float(np.mean(delta_map))
        if current_mask_f is not None and current_mask_sum > 1e-5:
            chroma_diag["delta_ab_face"] = float(np.sum(delta_map * current_mask_f) / (current_mask_sum + 1e-6))
        chroma_diag["gain_ab"] = float(
            np.linalg.norm(applied_shift) / (np.sqrt(2.0) * clip_value + 1e-6)
        )
        chroma_diag["gain_ab_face"] = chroma_diag["gain_ab"]
        chroma_diag["drift_ab_post"] = float(np.mean(np.abs(_lab_norm(ab_after) - _lab_norm(prev_ab))))
        self.state.last_chroma_bias = (float(applied_shift[0]), float(applied_shift[1]))
        return chroma_diag

    def normalize_exposure(
        self,
        current: Array,
        previous: Array,
        current_mask: Optional[Array] = None,
        previous_mask: Optional[Array] = None,
    ) -> Tuple[Array, Array, Array, Array, ExposureDiagnostics]:
        """Histogram-match luminance with face-guided CLAHE-style gain.

        Returns:
            normalized_frame: Histogram-corrected BGR frame.
            current_l_pre: Current frame L-channel before normalization (float32 [0, 1]).
            current_l_post: Current frame L-channel after normalization (float32 [0, 1]).
            previous_l: Previous frame L-channel (float32 [0, 1]).
            diagnostics: ExposureDiagnostics describing the applied gains.
        """

        current_lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)
        previous_lab = cv2.cvtColor(previous, cv2.COLOR_BGR2LAB)
        current_l_u8 = current_lab[..., 0].copy()
        previous_l_u8 = previous_lab[..., 0].copy()
        current_l_pre = current_l_u8.astype(np.float32) / 255.0
        previous_l = previous_l_u8.astype(np.float32) / 255.0

        face_mask: Optional[Array] = None
        mask_sum = 0.0
        face_ratio = 0.0
        if current_mask is not None:
            face_mask = np.clip(current_mask.astype(np.float32), 0.0, 1.0)
            mask_sum = float(face_mask.sum())
            face_ratio = float(mask_sum / (face_mask.size + 1e-6))

        face_memory = self.state.face_exposure_memory
        if face_memory is None:
            face_memory = FaceExposureMemory()
            self.state.face_exposure_memory = face_memory
        anchor_diag = face_memory.update(current_lab, face_mask)

        def _diagnostics(
            post_l: Array,
            gain_map: Array,
            chroma_diag: dict[str, float],
            anchor_diag: dict[str, float],
        ) -> ExposureDiagnostics:
            delta = np.abs(post_l - current_l_pre)
            delta_mean = float(np.mean(delta))
            gain_mean = float(np.mean(gain_map))
            drift_pre = float(np.mean(np.abs(current_l_pre - previous_l)))
            drift_post = float(np.mean(np.abs(post_l - previous_l)))
            delta_face = float("nan")
            gain_face = float("nan")
            if face_mask is not None and mask_sum > 1e-5:
                norm = mask_sum + 1e-6
                delta_face = float(np.sum(delta * face_mask) / norm)
                gain_face = float(np.sum(gain_map * face_mask) / norm)
            return ExposureDiagnostics(
                delta_mean=delta_mean,
                delta_face=delta_face,
                gain_mean=gain_mean,
                gain_face=gain_face,
                face_ratio=face_ratio,
                drift_pre=drift_pre,
                drift_post=drift_post,
                delta_ab=chroma_diag["delta_ab"],
                delta_ab_face=chroma_diag["delta_ab_face"],
                gain_ab=chroma_diag["gain_ab"],
                gain_ab_face=chroma_diag["gain_ab_face"],
                drift_ab_pre=chroma_diag["drift_ab_pre"],
                drift_ab_post=chroma_diag["drift_ab_post"],
                face_anchor_confidence=anchor_diag["anchor_confidence"],
                face_anchor_drift_l=anchor_diag["anchor_drift_l"],
                face_anchor_drift_ab=anchor_diag["anchor_drift_ab"],
                face_anchor_target_l=anchor_diag["anchor_target_l"],
            )

        identity_gain = np.ones_like(current_l_pre, dtype=np.float32)
        gain_map = identity_gain.copy()
        current_l_post = current_l_pre.copy()

        reference_l_u8 = previous_l_u8
        reference_mask = previous_mask
        if self.enable_histogram:
            reference_l_u8, reference_mask = face_memory.reference_template(
                previous_l_u8,
                face_mask,
                previous_mask,
            )
            matched_l = _histogram_match_masked(current_l_u8, reference_l_u8, current_mask, reference_mask)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            matched_clahe = clahe.apply(matched_l)
            ref_clahe = clahe.apply(reference_l_u8)

            ref_clahe_f = ref_clahe.astype(np.float32) + 1e-3
            gain = ref_clahe_f / (matched_clahe.astype(np.float32) + 1e-3)
            gain = np.clip(gain, 1.0 / self.exposure_hist_clip, self.exposure_hist_clip)

            gain = cv2.GaussianBlur(gain, (5, 5), 0)

            if face_mask is not None:
                mask_blurred = cv2.GaussianBlur(face_mask.astype(np.float32), (9, 9), 0)
                gain = mask_blurred * gain + (1.0 - mask_blurred) * 1.0

            normalized = np.clip(matched_l.astype(np.float32) * gain, 0, 255)
            normalized = (
                self.exposure_smoothing * current_l_u8.astype(np.float32)
                + (1.0 - self.exposure_smoothing) * normalized
            )
            normalized_l_u8 = np.clip(normalized, 0, 255).astype(np.uint8)
            current_lab[..., 0] = normalized_l_u8
            current_l_post = normalized_l_u8.astype(np.float32) / 255.0
            gain_map = gain
        else:
            gain_map = identity_gain
            current_l_post = current_l_pre.copy()

        chroma_diag = self._apply_face_guided_chroma_tether(
            current_lab,
            previous_lab,
            current_mask,
            previous_mask,
        )
        normalized_frame = cv2.cvtColor(current_lab, cv2.COLOR_LAB2BGR)
        diagnostics = _diagnostics(current_l_post, gain_map, chroma_diag, anchor_diag)
        return normalized_frame, current_l_pre, current_l_post, previous_l, diagnostics

    # Optical flow ----------------------------------------------------------
    def compute_flow_fb(self, previous_gray: Array, current_gray: Array) -> Tuple[Array, Array]:
        """Compute forward and backward Farneback optical flow."""

        flow_forward = compute_farneback_flow(
            previous_gray,
            current_gray,
            pyr_scale=self.flow_scale,
            levels=self.flow_levels,
            winsize=self.flow_winsize,
            iterations=self.flow_iterations,
            poly_n=self.flow_poly_n,
            poly_sigma=self.flow_poly_sigma,
        )
        flow_backward = compute_farneback_flow(
            current_gray,
            previous_gray,
            pyr_scale=self.flow_scale,
            levels=self.flow_levels,
            winsize=self.flow_winsize,
            iterations=self.flow_iterations,
            poly_n=self.flow_poly_n,
            poly_sigma=self.flow_poly_sigma,
        )
        return flow_forward, flow_backward

    def warp(self, array: Array, flow: Array) -> Array:
        """Warp an ``array`` according to ``flow`` (H, W, 2)."""

        return warp_flow_field(array, flow)

    # Confidence gating -----------------------------------------------------
    def occlusion_mask(
        self,
        flow_forward: Array,
        flow_backward: Array,
        threshold: Optional[float] = None,
    ) -> Array:
        if not self.enable_occlusion:
            return np.ones(flow_forward.shape[:2], dtype=np.float32)

        if threshold is None:
            threshold = self.occlusion_threshold

        mask = compute_occlusion_mask(flow_forward, flow_backward, threshold)
        return mask.astype(np.float32)

    def motion_edge_mask(self, flow_forward: Array, current_gray: Array) -> Array:
        if not self.enable_motion_gating:
            return np.zeros(flow_forward.shape[:2], dtype=np.float32)

        gating = compute_motion_edge_mask(flow_forward, current_gray)
        return gating

    def _compute_edge_exposure_tether(
        self,
        current_l_post: Array,
        prev_l_post: Optional[Array],
        warped_prev_l: Optional[Array],
        edge_gate: Optional[Array],
        face_mask: Optional[Array],
        tether_strength: Optional[float] = None,
    ) -> Tuple[
        Array,
        float,
        float,
        Optional[Array],
        Optional[Array],
        float,
        float,
    ]:
        """Estimate a luminance correction and expose FEET confidence/drift maps."""

        if (
            not self.enable_edge_tether
            or prev_l_post is None
            or warped_prev_l is None
        ):
            zeros = np.zeros_like(current_l_post, dtype=np.float32)
            return zeros, 0.0, 0.0, None, None, 0.0, float("nan")

        current_l = current_l_post.astype(np.float32)
        warped_prev = np.nan_to_num(warped_prev_l.astype(np.float32), nan=0.0)

        def _difference_of_gaussians(image: Array) -> Array:
            sigma_small = max(0.1, self.edge_tether_sigma)
            sigma_large = max(sigma_small * self.edge_tether_bandwidth, sigma_small + 0.1)
            blur_small = cv2.GaussianBlur(image, (0, 0), sigma_small)
            blur_large = cv2.GaussianBlur(image, (0, 0), sigma_large)
            return blur_small - blur_large

        dog_current = _difference_of_gaussians(current_l)
        dog_prev = _difference_of_gaussians(warped_prev)

        def _clahe_from_magnitude(magnitude: Array) -> Array:
            abs_mag = np.abs(magnitude)
            max_val = float(abs_mag.max())
            if max_val < 1e-6:
                scaled = np.zeros_like(abs_mag, dtype=np.uint8)
            else:
                scaled = np.clip(abs_mag / max_val, 0.0, 1.0)
                scaled = (scaled * 255.0).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=self.edge_tether_clahe_clip, tileGridSize=(4, 4))
            clahe_map = clahe.apply(scaled)
            return clahe_map.astype(np.float32) / 255.0

        clahe_current = _clahe_from_magnitude(dog_current)
        clahe_prev = _clahe_from_magnitude(dog_prev)

        mask = np.ones_like(current_l, dtype=np.float32)
        if face_mask is not None:
            face = cv2.GaussianBlur(face_mask.astype(np.float32), (9, 9), 0)
            mask *= np.clip(face, 0.0, 1.0)

        if edge_gate is not None:
            gate = (edge_gate > self.edge_tether_threshold).astype(np.uint8)
            if np.any(gate):
                kernel = np.ones((3, 3), np.uint8)
                dilated = cv2.dilate(gate, kernel, iterations=1)
                smoothed = cv2.GaussianBlur(dilated.astype(np.float32), (5, 5), 0)
                mask *= np.clip(smoothed, 0.0, 1.0)
            else:
                mask *= 0.0

        mask = np.clip(mask, 0.0, 1.0)
        if float(mask.sum()) < 1e-3:
            zeros = np.zeros_like(current_l_post, dtype=np.float32)
            return zeros, 0.0, 0.0, None, None, 0.0, float("nan")

        dog_delta = dog_current - dog_prev
        clahe_delta = clahe_current - clahe_prev
        correction = dog_delta + self.edge_tether_clahe_weight * clahe_delta
        correction *= mask
        correction = np.clip(correction, -self.edge_tether_clip, self.edge_tether_clip)
        correction = cv2.GaussianBlur(correction, (3, 3), 0)
        correction *= mask
        strength = self.edge_tether_strength if tether_strength is None else max(float(tether_strength), 0.0)
        correction *= strength

        mask_sum = float(mask.sum()) + 1e-6
        mean_val = float((correction * mask).sum() / mask_sum)
        mean_abs = float((np.abs(correction) * mask).sum() / mask_sum)

        # FEET confidence derived from CLAHE response anchored by the face prior
        clahe_energy = np.maximum(clahe_current, clahe_prev)
        clahe_energy = cv2.GaussianBlur(clahe_energy, (5, 5), 0)
        confidence_map = np.clip(clahe_energy * mask, 0.0, 1.0)
        conf_max = float(confidence_map.max())
        if conf_max > 1e-6:
            confidence_map /= conf_max

        # Drift normalized by a running MAD to stay scale-free across exposure swings
        running_median = float(self.state.edge_drift_median)
        running_mad = float(self.state.edge_drift_mad)
        stats_valid = self.state.edge_drift_stats_valid
        samples = dog_delta[mask > 0.05]
        if samples.size >= 16:
            instant_median = float(np.median(samples))
            instant_mad = float(np.median(np.abs(samples - instant_median)))
            alpha = float(np.clip(self.edge_tether_mad_smoothing, 0.0, 1.0))
            if stats_valid:
                running_median = (1.0 - alpha) * running_median + alpha * instant_median
                running_mad = (1.0 - alpha) * running_mad + alpha * instant_mad
            else:
                running_median = instant_median
                running_mad = instant_mad
            stats_valid = True
        elif not stats_valid:
            running_median = 0.0
            running_mad = 1.0

        mad_floor = 1e-4
        mad_value = max(abs(running_mad), mad_floor)
        scale = 3.0 * mad_value + 1e-6
        drift_raw = np.abs(dog_delta - running_median)
        drift_map = np.clip(drift_raw / scale, 0.0, 1.0) * mask

        self.state.edge_drift_median = running_median
        self.state.edge_drift_mad = mad_value
        self.state.edge_drift_stats_valid = stats_valid

        drift_mean = float((drift_map * mask).sum() / (mask_sum + 1e-6))
        drift_face_mean = float("nan")
        if face_mask is not None:
            face = np.clip(face_mask.astype(np.float32), 0.0, 1.0) * mask
            face_sum = float(face.sum())
            if face_sum > 1e-6:
                drift_face_mean = float((drift_map * face).sum() / (face_sum + 1e-6))

        return (
            correction.astype(np.float32),
            mean_val,
            mean_abs,
            confidence_map.astype(np.float32),
            drift_map.astype(np.float32),
            drift_mean,
            drift_face_mean,
        )

    def compute_confidence(
        self,
        previous_gray: Array,
        current_gray: Array,
        warped_gray: Array,
        occlusion: Array,
        motion_gating: Array,
    ) -> Array:
        prev = previous_gray.astype(np.float32)
        curr = current_gray.astype(np.float32)
        warp = warped_gray.astype(np.float32)
        diff_prev = cv2.absdiff(prev, curr)
        diff_warp = cv2.absdiff(warp, curr)
        combined = 0.5 * diff_prev + 0.5 * diff_warp
        confidence = np.exp(-(combined ** 2) / (2 * self.confidence_sigma ** 2))
        confidence = confidence * occlusion * (1.0 - self.motion_gate_strength * motion_gating)
        return np.clip(confidence, self.confidence_floor, 1.0)

    # Adaptive fusion -------------------------------------------------------
    def uncertainty_map(
        self,
        current_matte: Array,
        warped_matte: Array,
        current_gray: Array,
        warped_gray: Array,
        occlusion: Array,
    ) -> Array:
        if not self.enable_uncertainty:
            return np.ones_like(current_matte, dtype=np.float32)

        win = max(3, self.uncertainty_window | 1)
        kernel = (win, win)

        matte_stack = np.stack([warped_matte, current_matte], axis=-1)
        mean = cv2.blur(matte_stack, kernel)
        mean_sq = cv2.blur(matte_stack ** 2, kernel)
        variance = np.maximum(mean_sq - mean ** 2, 0.0)
        local_var = np.mean(variance, axis=-1)

        photometric = cv2.absdiff(current_gray.astype(np.float32), warped_gray.astype(np.float32)) / 255.0
        photometric = cv2.blur(photometric, kernel)

        uncertainty = np.sqrt(local_var + photometric ** 2)
        uncertainty /= uncertainty.max() + 1e-6
        uncertainty = uncertainty / (occlusion + 1e-3)
        return np.clip(uncertainty, 0.0, 1.0)

    def adaptive_fusion(
        self,
        current: Array,
        warped: Array,
        confidence: Array,
        uncertainty: Array,
        flow_forward: Optional[Array] = None,
        occlusion: Optional[Array] = None,
        frame_bgr: Optional[Array] = None,
        edge_gate: Optional[Array] = None,
        hf_energy: Optional[Array] = None,
    ) -> Array:
        """Blend current and warped mattes, optionally using the learned module."""

        # Default telemetry to NaN unless learned fusion overrides it
        self.state.last_learned_alpha_mean = float("nan")
        self.state.last_learned_alpha_std = float("nan")
        self.state.last_learned_uncertainty_mean = float("nan")

        use_learned = (
            self.enable_learned_fusion
            and self._learned_fusion is not None
            and flow_forward is not None
            and occlusion is not None
        )
        if use_learned:
            image_rgb: Optional[Array] = None
            if frame_bgr is not None and self.enable_uncertainty:
                image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            fused, alpha_map, learned_uncertainty = self._learned_fusion.fuse(
                current=current,
                warped=warped,
                flow=flow_forward.astype(np.float32),
                occlusion=np.clip(occlusion.astype(np.float32), 0.0, 1.0),
                image=image_rgb,
                edge_gate=edge_gate,
                hf_energy=hf_energy,
                return_details=True,
            )
            self.state.last_learned_alpha_mean = float(np.mean(alpha_map))
            self.state.last_learned_alpha_std = float(np.std(alpha_map))
            if learned_uncertainty is not None:
                self.state.last_learned_uncertainty_mean = float(np.mean(learned_uncertainty))
            return fused

        # Use multi-scale fusion if enabled
        if self.enable_multiscale and self._multiscale_fusion is not None:
            # Combine confidence and uncertainty into a single confidence map
            combined_conf = confidence * (1.0 - 0.7 * uncertainty)
            combined_conf = np.clip(combined_conf, 0.0, 1.0)
            # Use multi-scale fusion
            return self._multiscale_fusion.fuse_multiscale(current, warped, combined_conf)

        # Fall back to single-scale fusion
        base_weight = self.fusion_alpha * confidence + (1.0 - self.fusion_alpha)
        weight = base_weight * (1.0 - 0.7 * uncertainty)
        weight = np.clip(weight, 0.0, 1.0)
        base_result = (weight * warped + (1.0 - weight) * current).astype(np.float32)

        edge_module = self._get_edge_attention_module()
        if (
            edge_module is None
            or flow_forward is None
            or current.shape != warped.shape
        ):
            return base_result

        try:
            current_clip = np.clip(current.astype(np.float32), 0.0, 1.0)
            warped_clip = np.clip(warped.astype(np.float32), 0.0, 1.0)
            flow_clip = flow_forward.astype(np.float32)
            attention_map = edge_module.compute_attention_map(current_clip, warped_clip, flow_clip)
        except Exception:
            # Disable edge attention if the helper raises to avoid repeated failures.
            self._edge_attention_module = None
            self.enable_edge_attention = False
            return base_result

        modulation = np.ones_like(attention_map, dtype=np.float32)
        if occlusion is not None:
            modulation *= np.clip(occlusion.astype(np.float32), 0.0, 1.0)
        if edge_gate is not None:
            modulation *= np.clip(edge_gate.astype(np.float32), 0.0, 1.0)
        if hf_energy is not None:
            modulation *= 0.5 + 0.5 * np.clip(hf_energy.astype(np.float32), 0.0, 1.0)
        attention_map = np.clip(attention_map * modulation, 0.0, 1.0)
        # Edge attention highlights uncertain edges; invert to suppress blending where flow is unstable.
        attention_map = 1.0 - attention_map

        base_alpha = float(np.clip(self.edge_attention_base_alpha, 0.0, 1.0))
        if self.enable_edge_attention_autogain:
            gain = float(np.clip(self.state.edge_attention_gain, 0.0, 2.0))
            base_alpha = float(np.clip(base_alpha * gain, 0.0, 1.0))
        temporal_weight = base_alpha * attention_map
        edge_guided = temporal_weight * warped_clip + (1.0 - temporal_weight) * current_clip

        mix = float(np.clip(self.edge_attention_mix, 0.0, 1.0))
        refined = mix * edge_guided + (1.0 - mix) * base_result
        return np.clip(refined, 0.0, 1.0)

    # Depth-aware matting ---------------------------------------------------
    def depth_aware_refinement(
        self,
        matte: Array,
        depth: Array,
        frame_bgr: Array,
    ) -> Array:
        """Refine matte using depth information for 3D scene understanding.

        Uses depth to improve foreground/background separation:
        - Closer objects (higher depth) are more likely foreground
        - Depth discontinuities align with matte edges
        - Occlusions in 3D are handled via depth ordering

        Args:
            matte: Alpha matte (H, W) in [0, 1]
            depth: Stabilized depth map (H, W) in [0, 1], higher = closer
            frame_bgr: Original RGB frame for edge detection

        Returns:
            Depth-refined matte (H, W) in [0, 1]
        """
        # Compute depth-based foreground probability
        # Assume closer objects (higher depth values) are more likely foreground
        depth_fg_prob = depth  # Already normalized to [0, 1]

        # Detect depth discontinuities (potential object boundaries)
        depth_edges = cv2.Canny((depth * 255).astype(np.uint8), 30, 100).astype(np.float32) / 255.0
        depth_edges = cv2.GaussianBlur(depth_edges, (5, 5), 0)

        # Compute adaptive depth weight based on matte uncertainty
        # High depth weight where matte is uncertain (around 0.5)
        matte_uncertainty = 1.0 - np.abs(2.0 * matte - 1.0)  # Peak at 0.5, low at 0 and 1
        adaptive_weight = self.depth_weight * matte_uncertainty

        # Depth-guided refinement
        # Where depth suggests foreground and matte is uncertain, push toward foreground
        depth_bias = (depth_fg_prob - self.depth_threshold) * adaptive_weight

        refined = matte + depth_bias
        refined = np.clip(refined, 0.0, 1.0)

        # Edge-aware smoothing guided by depth discontinuities
        # Preserve edges where depth changes significantly
        edge_strength = 1.0 - depth_edges
        smooth_kernel = 5
        smoothed = cv2.GaussianBlur(refined, (smooth_kernel, smooth_kernel), 0)
        refined = edge_strength * refined + (1.0 - edge_strength) * smoothed

        return np.clip(refined, 0.0, 1.0)

    # Guided refinement -----------------------------------------------------
    def guided_refinement(self, frame_bgr: Array, matte: Array) -> Array:
        if not self.enable_guided_refinement:
            return np.clip(matte, 0.0, 1.0)

        gray = _to_gray(frame_bgr)
        refined = _joint_bilateral_filter(gray, matte, sigma_color=35.0, sigma_space=4.0)
        return np.clip(refined, 0.0, 1.0)

    def halo_cleanup(self, frame_bgr: Array, matte: Array) -> Array:
        """Suppress halos where matte edges extend beyond image edges."""

        matte = np.clip(matte, 0.0, 1.0).astype(np.float32)
        if not self.enable_halo_cleanup:
            return matte

        gray = _to_gray(frame_bgr)
        matte_u8 = (matte * 255.0).astype(np.uint8)
        low = max(1, int(self.halo_cleanup_low_threshold))
        high = max(low + 1, int(self.halo_cleanup_high_threshold))
        image_edges = cv2.Canny(gray, low, high).astype(np.float32) / 255.0
        matte_edges = cv2.Canny(matte_u8, low, high).astype(np.float32) / 255.0
        halo_mask = np.clip(matte_edges - image_edges, 0.0, 1.0)

        if not np.isfinite(halo_mask).any():
            return matte
        halo_max = float(np.max(halo_mask))
        if halo_max < float(self.halo_cleanup_edge_threshold):
            return matte

        kernel = max(1, int(self.halo_cleanup_blur))
        if kernel % 2 == 0:
            kernel += 1
        halo_mask = cv2.GaussianBlur(halo_mask, (kernel, kernel), 0)
        anti_edge = np.clip(1.0 - image_edges, 0.0, 1.0)
        suppression = halo_mask * anti_edge * float(self.halo_cleanup_strength)

        refined = np.clip(matte - suppression, 0.0, 1.0)
        return refined

    def clamp_changes(
        self,
        current: Array,
        refined: Array,
        motion_gating: Array,
        edge_gate: Optional[Array] = None,
    ) -> Array:
        if not self.enable_clamping:
            return np.clip(refined, 0.0, 1.0)

        delta = refined - current
        low_motion_mask = motion_gating < 0.3
        if edge_gate is not None:
            low_motion_mask &= edge_gate < 0.4
        if low_motion_mask.any():
            magnitude = np.abs(delta[low_motion_mask])
            if magnitude.size:
                threshold = np.minimum(
                    self.clamp_max_change,
                    np.percentile(magnitude, self.clamp_percentile * 100.0),
                )
                delta[low_motion_mask] = np.clip(delta[low_motion_mask], -threshold, threshold)
        refined = current + delta
        return np.clip(refined, 0.0, 1.0)

    # Public API ------------------------------------------------------------
    def stabilize(self, frame_bgr: Array, matte: Array) -> Array:
        """Apply EC-TSS temporal stabilization to a raw alpha matte.

        With depth enabled, this also performs 3D-aware matting using depth estimation
        and NVDS-style temporal depth stabilization.

        Args:
            frame_bgr: Input RGB frame (H, W, 3)
            matte: Raw alpha matte (H, W) or (H, W, 1)

        Returns:
            Stabilized alpha matte (H, W) in [0, 1]
        """
        # Initialize modules if enabled
        if self.enable_multiscale and MULTISCALE_AVAILABLE:
            self._init_multiscale_fusion()

        if self.enable_depth and DEPTH_AVAILABLE:
            self._init_depth_modules()

        if self.enable_learned_fusion:
            self._init_learned_fusion()

        if not (self.enable_depth and DEPTH_AVAILABLE):
            self.state.last_parallax_confidence = None
            self.state.last_parallax_valid = False

        spectral_filter = self._get_edge_spectral_filter()
        if spectral_filter is None:
            self.state.spectral_history = []
            self.state.last_spectral_energy = 0.0
            self.state.last_spectral_suppression = 0.0

        if matte.ndim == 3:
            matte = cv2.cvtColor(matte, cv2.COLOR_BGR2GRAY)
        matte = matte.astype(np.float32)
        matte /= 255.0 if matte.max() > 1.0 else 1.0

        current_face_mask = self._estimate_face_mask(frame_bgr)

        if self.state.prev_frame is None or self.state.prev_matte is None:
            refined = self.guided_refinement(frame_bgr, matte)
            refined = self.halo_cleanup(frame_bgr, refined)
            if spectral_filter is not None:
                self.state.spectral_history = spectral_filter.seed(refined)
            else:
                self.state.spectral_history = []
            self.state.last_spectral_energy = 0.0
            self.state.last_spectral_suppression = 0.0
            self.state.last_exposure_delta_mean = 0.0
            self.state.last_exposure_delta_face = float("nan")
            self.state.last_exposure_gain_mean = 1.0
            self.state.last_exposure_gain_face = float("nan")
            self.state.last_face_mask_ratio = (
                float(np.mean(current_face_mask)) if current_face_mask is not None else 0.0
            )
            self.state.last_exposure_drift_pre = 0.0
            self.state.last_exposure_drift_post = 0.0
            self.state.last_chroma_delta_mean = 0.0
            self.state.last_chroma_delta_face = float("nan")
            self.state.last_chroma_gain_mean = 0.0
            self.state.last_chroma_gain_face = float("nan")
            self.state.last_chroma_drift_pre = 0.0
            self.state.last_chroma_drift_post = 0.0
            self.state.last_chroma_bias = (0.0, 0.0)
            self.state.stress_fcd_history = []
            self.state.stress_hf_history = []
            self.state.stress_gate_history = []
            self.state.temporal_edge_stress = 0.0
            self.state.edge_tether_gain = 1.0
            self.state.spectral_blend_gain = 1.0
            self.state.last_stress_fcd = 0.0
            self.state.last_stress_hf = 0.0
            self.state.last_stress_gate = 0.0

            # Initialize depth on first frame if enabled
            if self.enable_depth and DEPTH_AVAILABLE and self._depth_estimator is not None:
                depth_raw = self._depth_estimator.predict(frame_bgr)
                depth_norm = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)
                self.state.prev_depth = depth_norm
                self.state.last_depth = depth_norm
                if compute_parallax_confidence is not None:
                    self.state.last_parallax_confidence = compute_parallax_confidence(
                        depth_norm,
                        current_face_mask,
                    )
                    self.state.last_parallax_valid = True
                else:
                    self.state.last_parallax_confidence = None
                    self.state.last_parallax_valid = False
            else:
                self.state.last_parallax_confidence = None
                self.state.last_parallax_valid = False

            self.state.prev_frame = frame_bgr.copy()
            self.state.prev_gray = _to_gray(frame_bgr)
            self.state.prev_matte = refined
            self.state.ema_matte = refined.copy()
            self.state.last_flow_forward = None
            self.state.last_occlusion = None
            self.state.last_motion_gating = None
            self.state.prev_face_mask = current_face_mask
            initial_l = _extract_luminance(frame_bgr)
            self.state.prev_l_raw = initial_l.copy()
            self.state.prev_l_normalized = initial_l.copy()
            self.state.last_edge_tether_mean = 0.0
            self.state.last_edge_tether_abs = 0.0
            self.state.edge_luma_confidence_map = None
            self.state.edge_luma_drift_map = None
            self.state.edge_drift_median = 0.0
            self.state.edge_drift_mad = 1.0
            self.state.edge_drift_stats_valid = False
            self.state.last_edge_drift_mean = 0.0
            self.state.last_edge_drift_face = float("nan")
            self.state.last_hf_energy_map = None
            self.state.last_hf_energy_valid = False
            self.state.hf_energy_stats_valid = False
            self.state.hf_energy_median = 0.0
            self.state.hf_energy_iqr = 1.0
            return refined

        (
            normalized_frame,
            current_l_pre,
            current_l_post,
            _,
            exposure_diag,
        ) = self.normalize_exposure(
            frame_bgr,
            self.state.prev_frame,
            current_face_mask,
            self.state.prev_face_mask,
        )
        self.state.last_exposure_delta_mean = exposure_diag.delta_mean
        self.state.last_exposure_delta_face = exposure_diag.delta_face
        self.state.last_exposure_gain_mean = exposure_diag.gain_mean
        self.state.last_exposure_gain_face = exposure_diag.gain_face
        self.state.last_face_mask_ratio = exposure_diag.face_ratio
        self.state.last_exposure_drift_pre = exposure_diag.drift_pre
        self.state.last_exposure_drift_post = exposure_diag.drift_post
        self.state.last_chroma_delta_mean = exposure_diag.delta_ab
        self.state.last_chroma_delta_face = exposure_diag.delta_ab_face
        self.state.last_chroma_gain_mean = exposure_diag.gain_ab
        self.state.last_chroma_gain_face = exposure_diag.gain_ab_face
        self.state.last_chroma_drift_pre = exposure_diag.drift_ab_pre
        self.state.last_chroma_drift_post = exposure_diag.drift_ab_post
        current_gray_u8 = _to_gray(normalized_frame)
        prev_gray_f = self.state.prev_gray.astype(np.float32)
        current_gray_f = current_gray_u8.astype(np.float32)

        flow_forward, flow_backward = self.compute_flow_fb(prev_gray_f, current_gray_f)
        warped_matte = self.warp(self.state.prev_matte, flow_forward)
        warped_gray = self.warp(prev_gray_f, flow_forward)
        warped_prev_l = None
        if self.state.prev_l_normalized is not None:
            warped_prev_l = self.warp(self.state.prev_l_normalized, flow_forward)

        occlusion = self.occlusion_mask(flow_forward, flow_backward)
        motion_gating = self.motion_edge_mask(flow_forward, current_gray_u8)
        confidence = self.compute_confidence(prev_gray_f, current_gray_f, warped_gray, occlusion, motion_gating)
        uncertainty = self.uncertainty_map(matte, warped_matte, current_gray_f, warped_gray, occlusion)

        if spectral_filter is not None and self.state.spectral_history:
            self.state.spectral_history = spectral_filter.warp_history(self.state.spectral_history, flow_forward)

        edge_gate = None
        if self.enable_edge_gating:
            edge_gate = compute_edge_consistency_gate(matte, warped_matte, current_gray_u8)
            confidence = confidence * (1.0 - self.edge_gate_strength * edge_gate)
            confidence = np.clip(confidence, self.confidence_floor, 1.0)
            uncertainty = np.clip(uncertainty + self.edge_gate_strength * edge_gate, 0.0, 1.0)

        tether_correction: Optional[Array] = None
        tether_mean = 0.0
        tether_abs = 0.0
        luma_conf_map: Optional[Array] = None
        drift_map: Optional[Array] = None
        drift_mean = 0.0
        drift_face_mean = float("nan")
        prev_l_norm = self.state.prev_l_normalized
        if (
            self.enable_edge_tether
            and prev_l_norm is not None
            and warped_prev_l is not None
        ):
            tether_strength = self.edge_tether_strength * self.state.edge_tether_gain
            (
                tether_correction,
                tether_mean,
                tether_abs,
                luma_conf_map,
                drift_map,
                drift_mean,
                drift_face_mean,
            ) = self._compute_edge_exposure_tether(
                current_l_post,
                prev_l_norm,
                warped_prev_l,
                edge_gate,
                current_face_mask,
                tether_strength=tether_strength,
            )

        self.state.edge_luma_confidence_map = (
            luma_conf_map.astype(np.float32) if luma_conf_map is not None else None
        )
        self.state.edge_luma_drift_map = (
            drift_map.astype(np.float32) if drift_map is not None else None
        )
        self.state.last_edge_drift_mean = drift_mean
        self.state.last_edge_drift_face = drift_face_mean

        hf_energy_map = self._compute_edge_frequency_map(
            matte,
            warped_matte,
            edge_gate=edge_gate,
            occlusion=occlusion,
        )

        fused = self.adaptive_fusion(
            matte,
            warped_matte,
            confidence,
            uncertainty,
            flow_forward=flow_forward,
            occlusion=occlusion,
            frame_bgr=frame_bgr,
            edge_gate=edge_gate,
            hf_energy=hf_energy_map,
        )

        self._update_temporal_stress(matte, warped_matte, edge_gate)

        if self.state.ema_matte is None:
            self.state.ema_matte = fused.copy()
        high_conf_mask = (confidence > 0.85) & (motion_gating < 0.2)
        if np.any(high_conf_mask):
            ema = self.state.ema_matte
            ema[high_conf_mask] = (
                self.ema_strength * ema[high_conf_mask]
                + (1.0 - self.ema_strength) * fused[high_conf_mask]
            )
            fused = np.where(high_conf_mask, ema, fused)
            self.state.ema_matte = ema

        if spectral_filter is not None:
            spectral_filter.blend_strength = float(
                np.clip(self.spectral_blend * self.state.spectral_blend_gain, 0.0, 1.0)
            )
            fused, spectral_energy, spectral_suppression, updated_history = spectral_filter.filter(
                self.state.spectral_history,
                fused,
                edge_gate=edge_gate,
                flow_forward=flow_forward,
                edge_luma_confidence=self.state.edge_luma_confidence_map,
                edge_luma_drift=self.state.edge_luma_drift_map,
            )
            self.state.spectral_history = updated_history
            self.state.last_spectral_energy = spectral_energy
            self.state.last_spectral_suppression = spectral_suppression
        else:
            self.state.last_spectral_energy = 0.0
            self.state.last_spectral_suppression = 0.0

        if tether_correction is not None:
            fused = np.clip(fused + tether_correction, 0.0, 1.0)
            self.state.last_edge_tether_mean = tether_mean
            self.state.last_edge_tether_abs = tether_abs
        else:
            self.state.last_edge_tether_mean = 0.0
            self.state.last_edge_tether_abs = 0.0

        fused = self._apply_hairline_reservoir(
            fused,
            matte,
            current_gray_u8,
            edge_gate=edge_gate,
            motion_gating=motion_gating,
            occlusion=occlusion,
            face_mask=current_face_mask,
        )

        refined = self.guided_refinement(frame_bgr, fused)
        refined = self.halo_cleanup(frame_bgr, refined)

        # Apply depth-aware refinement if enabled
        if self.enable_depth and DEPTH_AVAILABLE and self._depth_estimator is not None:
            # Estimate depth for current frame
            depth_raw = self._depth_estimator.predict(frame_bgr)

            # Stabilize depth using NVDS-style temporal smoothing
            if self._depth_stabilizer is not None:
                depth_stabilized = self._depth_stabilizer.stabilize_depth(
                    frame_bgr, depth_raw, flow_forward, flow_backward
                )
            else:
                # Fallback: normalize without stabilization
                depth_stabilized = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)

            # Refine matte using depth information
            refined = self.depth_aware_refinement(refined, depth_stabilized, frame_bgr)
            refined = self.halo_cleanup(frame_bgr, refined)

            # Store depth for visualization/debugging
            self.state.last_depth = depth_stabilized

            if compute_parallax_confidence is not None:
                self.state.last_parallax_confidence = compute_parallax_confidence(
                    depth_stabilized,
                    current_face_mask,
                )
                self.state.last_parallax_valid = True
            else:
                self.state.last_parallax_confidence = None
                self.state.last_parallax_valid = False

        refined = self.clamp_changes(matte, refined, motion_gating, edge_gate)

        self.state.prev_frame = frame_bgr.copy()
        self.state.prev_gray = current_gray_u8
        self.state.prev_matte = refined
        self.state.prev_face_mask = current_face_mask
        self.state.last_flow_forward = flow_forward
        self.state.last_occlusion = occlusion
        self.state.last_motion_gating = motion_gating
        self.state.last_edge_gate = edge_gate
        self.state.prev_l_raw = current_l_pre.copy()
        self.state.prev_l_normalized = current_l_post.copy()
        return refined


__all__ = ["TemporalStabilizer", "TemporalStabilizerState", "DEFAULT_OCCLUSION_THRESHOLD"]
