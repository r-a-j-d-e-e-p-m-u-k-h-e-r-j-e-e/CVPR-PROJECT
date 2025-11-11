"""Disk-backed cache for Farnebäck optical flows and auxiliary masks.

The comprehensive benchmark evaluates multiple methods (per-frame, EMA, EC-TSS)
over the same dataset. Without caching, every run recomputes dense optical flow
for each consecutive frame pair purely to score FCD/HFTE, which becomes the
bottleneck on VideoMatting108. This lightweight cache stores the forward flow,
occlusion mask, and motion edge cue so future passes can simply reload them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

Array = np.ndarray


def _empty_array() -> Array:
    return np.empty((0,), dtype=np.float32)


@dataclass
class FlowCache:
    """Persist / reload metric-only flow fields between benchmark runs."""

    root: Path
    version: int = 1

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sequence: str, prev_idx: int, curr_idx: int) -> Path:
        return self.root / sequence / f"{prev_idx:05d}_{curr_idx:05d}.npz"

    def load(
        self,
        sequence: str,
        prev_idx: int,
        curr_idx: int,
    ) -> Optional[Tuple[Array, Optional[Array], Optional[Array]]]:
        """Return cached (flow, occlusion, motion) or None if missing/stale."""

        path = self._path(sequence, prev_idx, curr_idx)
        if not path.exists():
            return None
        with np.load(path) as data:
            meta_version = int(data.get("version", np.array([0], dtype=np.int32))[0])
            if meta_version != self.version:
                return None
            flow = data["flow"]
            occlusion = data["occlusion"]
            motion = data["motion"]
        occlusion_arr = None if occlusion.size == 0 else occlusion
        motion_arr = None if motion.size == 0 else motion
        return flow, occlusion_arr, motion_arr

    def save(
        self,
        sequence: str,
        prev_idx: int,
        curr_idx: int,
        flow: Array,
        occlusion: Optional[Array],
        motion: Optional[Array],
    ) -> None:
        """Persist the latest flow tuple for reuse by future benchmarks."""

        path = self._path(sequence, prev_idx, curr_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": np.array([self.version], dtype=np.int32),
            "flow": flow.astype(np.float32),
            "occlusion": occlusion.astype(np.float32) if occlusion is not None else _empty_array(),
            "motion": motion.astype(np.float32) if motion is not None else _empty_array(),
        }
        np.savez_compressed(path, **payload)


__all__ = ["FlowCache"]
