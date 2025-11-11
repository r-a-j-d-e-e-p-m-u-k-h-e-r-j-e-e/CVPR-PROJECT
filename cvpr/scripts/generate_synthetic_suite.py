#!/usr/bin/env python
"""Generate synthetic jitter and exposure sweeps from still images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from tqdm import tqdm

from src.dataset import MattingDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic video generator for matting benchmarks")
    parser.add_argument("dataset", type=Path, help="Path to still-image dataset root")
    parser.add_argument("output", type=Path, help="Output directory for generated sequences")
    parser.add_argument("--frames", type=int, default=16, help="Number of frames per synthetic clip")
    parser.add_argument("--max-jitter", type=float, default=15.0, help="Maximum pixel jitter per axis")
    parser.add_argument("--exposure-range", type=float, default=1.5, help="Exposure gain range in EV")
    parser.add_argument(
        "--ab-shift-range",
        type=float,
        default=0.0,
        help="Maximum LAB chroma offset magnitude; set to 0 to disable chroma shifts",
    )
    parser.add_argument(
        "--ab-shift-mode",
        choices=("sin", "ramp", "noise"),
        default="sin",
        help="Temporal pattern for chroma shifts when ab-shift-range > 0",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed controlling jitter phasing")
    return parser.parse_args()


def apply_transform(
    image: np.ndarray,
    alpha: np.ndarray,
    dx: float,
    dy: float,
    exposure: float,
    chroma_shift: Tuple[float, float] | None,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    warped_img = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_alpha = cv2.warpAffine(alpha, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    lab = cv2.cvtColor(warped_img, cv2.COLOR_BGR2LAB)
    l = lab[..., 0].astype(np.float32)
    gain = 2.0 ** exposure
    l = np.clip(l * gain, 0, 255).astype(np.uint8)
    lab[..., 0] = l

    if chroma_shift is not None:
        da, db = chroma_shift
        ab = lab[..., 1:].astype(np.float32)
        ab[..., 0] = np.clip(ab[..., 0] + da, 0, 255)
        ab[..., 1] = np.clip(ab[..., 1] + db, 0, 255)
        lab[..., 1:] = ab.astype(np.uint8)
    exposed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return exposed, warped_alpha


def sample_ab_offsets(
    num_frames: int,
    shift_range: float,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if shift_range <= 0:
        return np.zeros((num_frames, 2), dtype=np.float32)

    t = np.linspace(0, 2 * np.pi, num_frames)
    if mode == "sin":
        phase_a = rng.random() * 2 * np.pi
        phase_b = rng.random() * 2 * np.pi
        da = shift_range * np.sin(t + phase_a)
        db = shift_range * np.cos(t + phase_b)
    elif mode == "ramp":
        da = np.linspace(-shift_range, shift_range, num_frames)
        db = np.linspace(shift_range, -shift_range, num_frames)
    elif mode == "noise":
        offsets = rng.uniform(-shift_range, shift_range, size=(num_frames, 2))
        da, db = offsets[:, 0], offsets[:, 1]
    else:
        raise ValueError(f"Unsupported ab-shift-mode: {mode}")

    return np.stack([da, db], axis=-1).astype(np.float32)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    dataset = MattingDataset.from_root(args.dataset)

    args.output.mkdir(parents=True, exist_ok=True)

    metadata = []
    for idx, sample in enumerate(tqdm(dataset, desc="Generating", unit="clip")):
        clip_dir = args.output / f"synthetic_{idx:04d}"
        (clip_dir / "images").mkdir(parents=True, exist_ok=True)
        (clip_dir / "alpha").mkdir(parents=True, exist_ok=True)

        t = np.linspace(0, 2 * np.pi, args.frames)
        jitter_x = args.max_jitter * np.sin(t + rng.random())
        jitter_y = args.max_jitter * np.cos(t + rng.random())
        exposure_curve = np.linspace(-args.exposure_range, args.exposure_range, args.frames)
        ab_offsets = sample_ab_offsets(args.frames, args.ab_shift_range, args.ab_shift_mode, rng)

        clip_meta = {
            "clip": clip_dir.name,
            "source_image": str(sample.image_path),
            "source_alpha": str(sample.alpha_path),
            "frames": [],
            "ab_shift_mode": args.ab_shift_mode,
            "ab_shift_range": float(args.ab_shift_range),
        }

        for frame_idx, (dx, dy, ev, (da, db)) in enumerate(zip(jitter_x, jitter_y, exposure_curve, ab_offsets)):
            chroma_shift = (da, db) if args.ab_shift_range > 0 else None
            frame_bgr, frame_alpha = apply_transform(sample.image, sample.alpha, dx, dy, ev, chroma_shift)
            image_path = clip_dir / "images" / f"{frame_idx:05d}.png"
            alpha_path = clip_dir / "alpha" / f"{frame_idx:05d}.png"
            cv2.imwrite(str(image_path), frame_bgr)
            cv2.imwrite(str(alpha_path), frame_alpha)
            clip_meta["frames"].append(
                {
                    "index": frame_idx,
                    "dx": float(dx),
                    "dy": float(dy),
                    "ev": float(ev),
                    "da": float(da),
                    "db": float(db),
                }
            )

        metadata.append(clip_meta)

    with (args.output / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated {len(metadata)} synthetic clips in {args.output}")


if __name__ == "__main__":
    main()
