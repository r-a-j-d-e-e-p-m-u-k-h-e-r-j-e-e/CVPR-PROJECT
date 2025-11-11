"""Temporal trimap propagation with confidence-aware gating.

This module implements the ``TrimapPropagator`` feature proposed in
``IMPROVEMENTS.md``. Given sparse keyframe trimaps, it warps them across a
video using optical flow, forward/backward occlusion reasoning, motion-edge
penalties, and lightweight hair/face priors. Pixels with unreliable evidence
automatically fall back to the unknown band so downstream matting models can
refine them without inheriting incorrect hard assignments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import cv2
import numpy as np

from .face_prior import FacePrior
from .flow_utils import (
    compute_farneback_flow,
    compute_motion_edge_mask,
    compute_occlusion_mask,
    warp_flow_field,
)
from .metrics import hairline_edge_mask
from .stabilizer import DEFAULT_OCCLUSION_THRESHOLD

Array = np.ndarray


@dataclass
class TrimapPropagationResult:
    """Container for a propagated trimap and its confidence statistics."""

    trimap: Array
    confidence: Array
    source_index: int
    temporal_distance: int
    occlusion_mean: float = 1.0
    motion_edge_mean: float = 0.0

    def trimap_uint8(self) -> Array:
        """Return the discrete trimap as uint8 values {0, 128, 255}."""

        quantized = np.full(self.trimap.shape, 128, dtype=np.uint8)
        quantized[self.trimap >= 0.75] = 255
        quantized[self.trimap <= 0.25] = 0
        return quantized

    def summary(self, confidence_threshold: float = 0.6) -> Dict[str, float]:
        """Return lightweight metadata for logging/serialization."""

        confidence_clip = np.clip(self.confidence, 0.0, 1.0)
        known = confidence_clip >= confidence_threshold
        mean_conf = float(confidence_clip.mean())
        coverage = float(known.mean())
        return {
            "mean_confidence": mean_conf,
            "coverage_ratio": coverage,
            "source_index": float(self.source_index),
            "temporal_distance": float(self.temporal_distance),
            "occlusion_mean": float(self.occlusion_mean),
            "motion_edge_mean": float(self.motion_edge_mean),
        }


class TrimapPropagator:
    """Propagate sparse trimaps across a clip with temporal consistency checks."""

    def __init__(
        self,
        occlusion_threshold: float = DEFAULT_OCCLUSION_THRESHOLD,
        motion_edge_penalty: float = 0.35,
        motion_edge_unknown_threshold: float = 0.4,
        edge_confidence_ceiling: float = 0.85,
        temporal_confidence_halflife: float = 45.0,
        unknown_confidence_threshold: float = 0.45,
        unknown_value: float = 0.5,
        unknown_min_confidence: float = 0.05,
        unknown_dilate_iterations: int = 1,
        hair_unknown_dilate: int = 1,
        use_hair_prior: bool = True,
        use_face_prior: bool = True,
        face_confidence_threshold: float = 0.6,
        face_min_confidence: float = 0.35,
        flow_kwargs: Optional[Dict[str, float]] = None,
        face_prior: Optional[FacePrior] = None,
    ) -> None:
        self.occlusion_threshold = occlusion_threshold
        self.motion_edge_penalty = motion_edge_penalty
        self.motion_edge_unknown_threshold = motion_edge_unknown_threshold
        self.edge_confidence_ceiling = edge_confidence_ceiling
        self.temporal_confidence_halflife = max(1.0, temporal_confidence_halflife)
        self.unknown_confidence_threshold = unknown_confidence_threshold
        self.unknown_value = unknown_value
        self.unknown_min_confidence = unknown_min_confidence
        self.unknown_dilate_iterations = max(0, int(unknown_dilate_iterations))
        self.hair_unknown_dilate = max(0, int(hair_unknown_dilate))
        self.use_hair_prior = use_hair_prior
        self.use_face_prior = use_face_prior
        self.face_confidence_threshold = face_confidence_threshold
        self.face_min_confidence = face_min_confidence
        self.flow_kwargs = flow_kwargs or {}
        self.face_prior = face_prior
        if self.face_prior is None and use_face_prior:
            try:
                self.face_prior = FacePrior()
            except RuntimeError as exc:  # pragma: no cover - depends on OpenCV runtime files
                warnings.warn(f"Face prior unavailable ({exc}); disabling face-guided trimap control.", RuntimeWarning)
                self.face_prior = None
                self.use_face_prior = False
        self.bg_threshold = 0.25
        self.fg_threshold = 0.75
        self._face_masks: List[Optional[Array]] = []
        self._frames_gray: List[Array] = []
        self._frame_shapes: Optional[Tuple[int, int]] = None

    def propagate(
        self,
        frames_bgr: Sequence[Array],
        keyframe_trimaps: Mapping[int, Array],
    ) -> Dict[int, TrimapPropagationResult]:
        """Propagate user-provided trimaps to every frame.

        Args:
            frames_bgr: Sequence of video frames (BGR uint8).
            keyframe_trimaps: Mapping from frame index to trimap array (0/128/255).

        Returns:
            Dict mapping frame index to propagated trimap result.
        """

        if not frames_bgr:
            raise ValueError("frames_bgr must contain at least one frame.")
        if not keyframe_trimaps:
            raise ValueError("keyframe_trimaps must contain at least one entry.")

        num_frames = len(frames_bgr)
        height, width = frames_bgr[0].shape[:2]
        self._frame_shapes = (height, width)
        self._frames_gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames_bgr]
        self._prepare_face_masks(frames_bgr)

        for idx, trimap in keyframe_trimaps.items():
            if idx < 0 or idx >= num_frames:
                raise IndexError(f"Keyframe index {idx} is outside the video range [0, {num_frames}).")
            if trimap.shape[:2] != (height, width):
                raise ValueError(f"Trimap for frame {idx} has shape {trimap.shape[:2]}, expected {(height, width)}.")

        forward = self._propagate_direction(frames_bgr, keyframe_trimaps, direction=1)
        backward = self._propagate_direction(frames_bgr, keyframe_trimaps, direction=-1)

        results: Dict[int, TrimapPropagationResult] = {}
        for idx in range(num_frames):
            combined = self._combine_results(forward[idx], backward[idx])
            if combined is None:
                combined = self._unknown_result(idx)
            results[idx] = combined
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_face_masks(self, frames_bgr: Sequence[Array]) -> None:
        """Pre-compute face prior masks for the current clip."""

        self._face_masks = [None for _ in frames_bgr]
        if not self.use_face_prior or self.face_prior is None:
            return
        self.face_prior.reset()
        for idx, frame in enumerate(frames_bgr):
            mask = self.face_prior.estimate_mask(frame)
            self._face_masks[idx] = mask.astype(np.float32) if mask is not None else None
        self.face_prior.reset()

    def _propagate_direction(
        self,
        frames_bgr: Sequence[Array],
        keyframe_trimaps: Mapping[int, Array],
        direction: int,
    ) -> List[Optional[TrimapPropagationResult]]:
        """Propagate trimaps in a single temporal direction."""

        num_frames = len(frames_bgr)
        results: List[Optional[TrimapPropagationResult]] = [None] * num_frames
        ordered_indices = sorted(keyframe_trimaps.keys(), reverse=(direction < 0))

        for start_idx in ordered_indices:
            trimap = self._prepare_trimap(keyframe_trimaps[start_idx])
            confidence = self._initial_confidence(trimap)
            anchor_index = start_idx
            results[start_idx] = TrimapPropagationResult(
                trimap=trimap,
                confidence=confidence,
                source_index=anchor_index,
                temporal_distance=0,
                occlusion_mean=1.0,
                motion_edge_mean=0.0,
            )

            idx = start_idx
            temporal_distance = 0
            prev_trimap = trimap
            prev_confidence = confidence

            while True:
                next_idx = idx + direction
                if next_idx < 0 or next_idx >= num_frames:
                    break
                if next_idx in keyframe_trimaps:
                    manual = self._prepare_trimap(keyframe_trimaps[next_idx])
                    manual_conf = self._initial_confidence(manual)
                    results[next_idx] = TrimapPropagationResult(
                        trimap=manual,
                        confidence=manual_conf,
                        source_index=next_idx,
                        temporal_distance=0,
                        occlusion_mean=1.0,
                        motion_edge_mean=0.0,
                    )
                    break

                temporal_distance += 1
                propagated = self._propagate_step(
                    prev_trimap,
                    prev_confidence,
                    idx,
                    next_idx,
                    temporal_distance,
                    frames_bgr[next_idx],
                    source_index=anchor_index,
                )
                results[next_idx] = propagated
                prev_trimap = propagated.trimap
                prev_confidence = propagated.confidence
                idx = next_idx

        return results

    def _propagate_step(
        self,
        trimap: Array,
        confidence: Array,
        src_idx: int,
        dst_idx: int,
        temporal_distance: int,
        frame_dst_bgr: Array,
        source_index: int,
    ) -> TrimapPropagationResult:
        """Warp trimap/confidence to the destination frame and apply gating."""

        gray_src = self._frames_gray[src_idx]
        gray_dst = self._frames_gray[dst_idx]

        flow = compute_farneback_flow(gray_src, gray_dst, **self.flow_kwargs)
        backward = compute_farneback_flow(gray_dst, gray_src, **self.flow_kwargs)
        occlusion = compute_occlusion_mask(flow, backward, self.occlusion_threshold)
        motion_edges = compute_motion_edge_mask(flow, gray_dst)

        warped_trimap = warp_flow_field(trimap, flow)
        warped_confidence = warp_flow_field(confidence, flow)

        refined_trimap, refined_confidence = self._regularize(
            warped_trimap,
            warped_confidence,
            occlusion,
            motion_edges,
            frame_dst_bgr,
            dst_idx,
            temporal_distance,
        )

        return TrimapPropagationResult(
            trimap=refined_trimap,
            confidence=refined_confidence,
            source_index=source_index,
            temporal_distance=temporal_distance,
            occlusion_mean=float(np.mean(occlusion)),
            motion_edge_mean=float(np.mean(motion_edges)),
        )

    def _regularize(
        self,
        trimap: Array,
        confidence: Array,
        occlusion: Array,
        motion_edges: Array,
        frame_bgr: Array,
        frame_index: int,
        temporal_distance: int,
    ) -> Tuple[Array, Array]:
        """Apply occlusion, motion, and prior-based confidence adjustments."""

        trimap_clamped = np.clip(trimap.astype(np.float32), 0.0, 1.0)
        confidence_clamped = np.clip(confidence.astype(np.float32), 0.0, 1.0)

        confidence_clamped *= occlusion.astype(np.float32)
        confidence_clamped *= np.clip(1.0 - self.motion_edge_penalty * motion_edges, 0.0, 1.0)

        decay = np.exp(-temporal_distance / self.temporal_confidence_halflife)
        confidence_clamped *= float(decay)
        confidence_clamped = np.clip(confidence_clamped, 0.0, 1.0)

        unknown_mask = confidence_clamped < self.unknown_confidence_threshold

        if self.use_hair_prior:
            hair_mask = self._hair_mask(trimap_clamped, frame_bgr)
            if hair_mask is not None:
                dilated_hair = self._dilate_mask(hair_mask.astype(np.uint8), self.hair_unknown_dilate)
                unknown_mask |= dilated_hair.astype(bool)

        motion_seed = (motion_edges >= self.motion_edge_unknown_threshold) & (
            confidence_clamped <= self.edge_confidence_ceiling
        )
        if np.any(motion_seed) and self.unknown_dilate_iterations > 0:
            dilated_motion = self._dilate_mask(motion_seed.astype(np.uint8), self.unknown_dilate_iterations)
            unknown_mask |= dilated_motion.astype(bool)
        else:
            unknown_mask |= motion_seed

        face_mask = self._face_mask(frame_index)
        if face_mask is not None:
            confident_face = (face_mask >= self.face_confidence_threshold) & (
                confidence_clamped >= self.face_min_confidence
            )
            unknown_mask[confident_face] = False

        confidence_clamped = np.where(unknown_mask, np.minimum(confidence_clamped, self.unknown_min_confidence), confidence_clamped)
        trimap_clamped = np.where(unknown_mask, self.unknown_value, trimap_clamped)

        quantized_trimap = self._quantize_trimap(trimap_clamped)
        confidence_final = np.clip(confidence_clamped, 0.0, 1.0)
        return quantized_trimap, confidence_final

    def _combine_results(
        self,
        primary: Optional[TrimapPropagationResult],
        secondary: Optional[TrimapPropagationResult],
    ) -> Optional[TrimapPropagationResult]:
        """Merge forward/backward hypotheses using confidence as a gate."""

        if primary is None:
            return secondary
        if secondary is None:
            return primary

        conf_primary = primary.confidence
        conf_secondary = secondary.confidence
        take_primary = conf_primary >= conf_secondary

        trimap = np.where(take_primary, primary.trimap, secondary.trimap)
        confidence = np.where(take_primary, conf_primary, conf_secondary)

        mean_primary = float(conf_primary.mean())
        mean_secondary = float(conf_secondary.mean())
        if mean_primary >= mean_secondary:
            source_index = primary.source_index
            temporal_distance = primary.temporal_distance
            occlusion_mean = primary.occlusion_mean
            motion_edge_mean = primary.motion_edge_mean
        else:
            source_index = secondary.source_index
            temporal_distance = secondary.temporal_distance
            occlusion_mean = secondary.occlusion_mean
            motion_edge_mean = secondary.motion_edge_mean

        return TrimapPropagationResult(
            trimap=trimap.astype(np.float32),
            confidence=confidence.astype(np.float32),
            source_index=source_index,
            temporal_distance=temporal_distance,
            occlusion_mean=occlusion_mean,
            motion_edge_mean=motion_edge_mean,
        )

    def _unknown_result(self, frame_idx: int) -> TrimapPropagationResult:
        """Fallback unknown trimap when propagation failed."""

        if self._frame_shapes is None:
            raise RuntimeError("Propagator has no cached frame shape.")
        h, w = self._frame_shapes
        trimap = np.full((h, w), self.unknown_value, dtype=np.float32)
        confidence = np.full((h, w), self.unknown_min_confidence, dtype=np.float32)
        return TrimapPropagationResult(
            trimap=trimap,
            confidence=confidence,
            source_index=frame_idx,
            temporal_distance=0,
            occlusion_mean=0.0,
            motion_edge_mean=0.0,
        )

    def _prepare_trimap(self, trimap: Array) -> Array:
        """Normalize trimap input to float32 in [0, 1] with discrete states."""

        arr = np.asarray(trimap)
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = arr.astype(np.float32)
        if arr.max() > 1.5:
            arr /= 255.0
        if arr.shape != self._frame_shapes:
            raise ValueError(f"Expected trimap shape {self._frame_shapes}, but received {arr.shape}.")
        return self._quantize_trimap(arr)

    def _initial_confidence(self, trimap: Array) -> Array:
        """Assign high confidence to definite FG/BG, low to unknown."""

        known = (trimap <= self.bg_threshold) | (trimap >= self.fg_threshold)
        confidence = np.where(known, 1.0, self.unknown_min_confidence).astype(np.float32)
        return confidence

    def _quantize_trimap(self, values: Array) -> Array:
        """Snap values to {0, unknown_value, 1}."""

        trimap = np.full(values.shape, self.unknown_value, dtype=np.float32)
        trimap[values <= self.bg_threshold] = 0.0
        trimap[values >= self.fg_threshold] = 1.0
        return trimap

    def _dilate_mask(self, mask: Array, iterations: int) -> Array:
        """Dilate a binary mask using an elliptical kernel."""

        if iterations <= 0:
            return mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.dilate(mask.astype(np.uint8), kernel, iterations=iterations)

    def _hair_mask(self, trimap: Array, frame_bgr: Array) -> Optional[Array]:
        """Estimate fine-detail hair regions to preserve unknown band."""

        if not self.use_hair_prior:
            return None
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mask = hairline_edge_mask(trimap, frame_rgb)
        return mask.astype(np.uint8) if mask is not None else None

    def _face_mask(self, frame_index: int) -> Optional[Array]:
        """Return cached face prior mask for the given frame."""

        if not self.use_face_prior or not self._face_masks:
            return None
        if frame_index < 0 or frame_index >= len(self._face_masks):
            return None
        return self._face_masks[frame_index]


__all__ = ["TrimapPropagator", "TrimapPropagationResult"]
