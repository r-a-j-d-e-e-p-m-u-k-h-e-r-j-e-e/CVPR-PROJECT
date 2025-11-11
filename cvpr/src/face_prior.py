"""Lightweight face prior used for exposure normalization."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

Array = np.ndarray


def _default_cascade_path() -> Path:
    cascades_root = getattr(cv2.data, "haarcascades", "")
    if not cascades_root:
        raise RuntimeError(
            "OpenCV haar cascades are unavailable; install opencv-data or provide cascade_path."
        )
    return Path(cascades_root) / "haarcascade_frontalface_default.xml"


def _to_bbox_array(bbox: Tuple[float, float, float, float]) -> np.ndarray:
    return np.asarray(bbox, dtype=np.float32)


@dataclass
class FacePrior:
    """Tracks a smoothed face location and yields soft masks for luminance stats."""

    cascade_path: Optional[Path] = None
    min_face: int = 80
    smoothing: float = 0.6
    dilation: float = 1.25
    mask_blur: int = 9

    def __post_init__(self) -> None:
        cascade_path = self.cascade_path or _default_cascade_path()
        self._classifier = cv2.CascadeClassifier(str(cascade_path))
        if self._classifier.empty():  # pragma: no cover - depends on runtime files
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        self._prev_bbox: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_bbox = None

    def estimate_mask(self, frame_bgr: Array) -> Optional[Array]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        bbox = self._detect_face(gray)
        if bbox is None:
            bbox = self._prev_bbox
        else:
            if self._prev_bbox is None:
                self._prev_bbox = bbox
            else:
                self._prev_bbox = self._smooth_bbox(self._prev_bbox, bbox)

        if bbox is None:
            return None

        h, w = gray.shape
        mask = np.zeros((h, w), dtype=np.float32)
        x, y, bw, bh = bbox
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        ax = bw * self.dilation * 0.5
        ay = bh * self.dilation * 0.55
        axes = (int(max(1, ax)), int(max(1, ay)))
        center = (int(cx), int(cy))

        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, thickness=-1)
        if self.mask_blur > 0:
            ksize = max(1, self.mask_blur | 1)
            mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
        return np.clip(mask, 0.0, 1.0)

    def _detect_face(self, gray: Array) -> Optional[np.ndarray]:
        faces = self._classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=(self.min_face, self.min_face),
        )
        if len(faces) == 0:
            return None
        # Use the most confident (largest) face
        areas = faces[:, 2] * faces[:, 3]
        best_idx = int(np.argmax(areas))
        bbox = _to_bbox_array(tuple(faces[best_idx]))
        return bbox

    def _smooth_bbox(self, prev: np.ndarray, current: np.ndarray) -> np.ndarray:
        alpha = np.clip(self.smoothing, 0.0, 0.99)
        return alpha * prev + (1.0 - alpha) * current


__all__ = ["FacePrior"]
