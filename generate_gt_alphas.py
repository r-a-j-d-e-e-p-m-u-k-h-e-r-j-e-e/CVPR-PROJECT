#!/usr/bin/env python3
"""CLI utility to synthesize pseudo ground-truth alpha mattes for EC-TSS datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# Add cvpr to path
sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.matting_model import MattingModelConfig, create_matting_model  # noqa: E402


def _iter_sequences(dataset_root: Path, names: Iterable[str] | None) -> List[Path]:
    if names:
        seqs = [dataset_root / name for name in names]
    else:
        seqs = [p for p in sorted(dataset_root.iterdir()) if p.is_dir()]
    missing = [p for p in seqs if not p.exists()]
    if missing:
        missing_list = "\n".join(str(p) for p in missing)
        raise FileNotFoundError(f"Sequence(s) not found:\n{missing_list}")
    return seqs


def _should_skip(alpha_dir: Path, overwrite: bool, resume: bool) -> bool:
    if not alpha_dir.exists():
        return False
    has_existing = any(alpha_dir.iterdir())
    return has_existing and not overwrite and not resume


def generate_ground_truth(
    sequence_dir: Path,
    model,
    *,
    images_subdir: str,
    alpha_subdir: str,
    image_ext: str,
    alpha_ext: str,
    overwrite: bool,
    resume: bool,
    stride: int,
    max_frames: int | None,
) -> int:
    """Generate pseudo GT alphas for a single sequence."""

    images_dir = sequence_dir / images_subdir
    alpha_dir = sequence_dir / alpha_subdir
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    alpha_dir.mkdir(parents=True, exist_ok=True)

    if _should_skip(alpha_dir, overwrite, resume):
        print(
            f"• Skipping {sequence_dir.name}: alpha directory already populated. "
            "Use --resume or --overwrite to regenerate."
        )
        return 0
    if overwrite:
        for path in alpha_dir.glob("*"):
            path.unlink()

    normalized_ext = image_ext.lstrip(".").lower()
    normalized_alpha_ext = alpha_ext.lstrip(".").lower()
    image_files = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lstrip(".").lower() == normalized_ext
    )
    if not image_files:
        raise RuntimeError(
            f"No *.{normalized_ext} frames found in {images_dir} (use --image-ext to change the suffix)."
        )
    candidates = image_files[:: max(1, stride)]
    if max_frames is not None:
        candidates = candidates[:max_frames]

    print(f"→ Generating alphas for {sequence_dir.name} ({len(candidates)} frames)...")
    resumed_skips = 0
    generated = 0
    for img_path in tqdm(candidates, desc=f"{sequence_dir.name}", unit="frame"):
        alpha_name = f"{img_path.stem}.{normalized_alpha_ext}"
        alpha_path = alpha_dir / alpha_name
        if resume and not overwrite and alpha_path.exists():
            resumed_skips += 1
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            raise RuntimeError(f"Failed to read {img_path}")
        alpha = model.predict(image)
        alpha_uint8 = (np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)
        if not cv2.imwrite(str(alpha_path), alpha_uint8):
            raise RuntimeError(f"Failed to write alpha {alpha_path}")
        generated += 1

    if resume and resumed_skips:
        print(
            f"  ↻ Resume skipped {resumed_skips} existing frame(s); wrote {generated} new alpha(s)."
        )
    return generated if resume else len(candidates)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a matting model to synthesize alpha mattes for EC-TSS sequences."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/video_benchmark_generated"),
        help="Directory containing sequence folders.",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        nargs="*",
        help="Specific sequence names to process (defaults to every subdirectory).",
    )
    parser.add_argument(
        "--images-subdir",
        type=str,
        default="images",
        help="Name of the RGB frame directory.",
    )
    parser.add_argument(
        "--image-ext",
        type=str,
        default="png",
        help="Frame file extension to read (e.g., png, jpg).",
    )
    parser.add_argument(
        "--alpha-subdir",
        type=str,
        default="alpha",
        help="Subdirectory where generated alpha mattes will be stored.",
    )
    parser.add_argument(
        "--alpha-ext",
        type=str,
        default="png",
        help="File extension to use for generated mattes (e.g., png, exr).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("cvpr/models/modnet.onnx"),
        help="Path to an ONNX matting model.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="modnet",
        choices=["modnet", "rvm"],
        help="Which matting backend to instantiate.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=(512, 512),
        help="Optional model input resize (H W). Set to 0 0 to disable resizing.",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=1.0,
        help="Downsample ratio used by RVM (ignored for MODNet).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Use every Nth frame when generating alphas.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Limit number of frames per sequence (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate alpha mattes even if they already exist.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume generation by skipping frames whose alphas already exist.",
    )
    parser.add_argument(
        "--providers",
        type=str,
        nargs="*",
        default=None,
        help="Override ONNX Runtime execution providers (defaults to system order).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Shortcut to force CPUExecutionProvider (overrides --providers).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_size = None
    if args.input_size:
        h, w = args.input_size
        if h > 0 and w > 0:
            input_size = int(h), int(w)

    providers = ["CPUExecutionProvider"] if args.cpu else args.providers

    config = MattingModelConfig(
        model_path=args.model_path,
        input_size=input_size,
        providers=providers,
        downsample_ratio=args.downsample_ratio,
    )
    model = create_matting_model(args.backend, config)

    sequences = _iter_sequences(args.dataset_root, args.sequence)
    total = 0
    for seq_dir in sequences:
        if hasattr(model, "reset"):
            try:
                model.reset()  # type: ignore[attr-defined]
            except Exception:
                pass
        total += generate_ground_truth(
            seq_dir,
            model,
            images_subdir=args.images_subdir,
            alpha_subdir=args.alpha_subdir,
            image_ext=args.image_ext,
            alpha_ext=args.alpha_ext,
            overwrite=args.overwrite,
            resume=args.resume,
            stride=max(1, args.stride),
            max_frames=None if args.max_frames <= 0 else args.max_frames,
        )

    print(
        f"✓ Generated {total} alpha mattes across {len(sequences)} sequence(s) in {args.dataset_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
