#!/usr/bin/env python3
"""Utility to convert local MP4 clips into EC-TSS benchmark sequences."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


def _clear_directory(directory: Path) -> None:
    """Delete existing files inside `directory` without removing the folder."""

    if not directory.exists():
        return
    for child in directory.iterdir():
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def extract_sequence(
    video_path: Path,
    dataset_root: Path,
    sequence_name: str,
    *,
    every_n: int,
    max_frames: int | None,
    image_subdir: str,
    overwrite: bool,
) -> int:
    """Decode `video_path` and dump frames into `dataset_root/sequence_name/images`."""

    video_path = video_path.expanduser().resolve()
    dataset_root = dataset_root.expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)

    seq_dir = dataset_root / sequence_name
    image_dir = seq_dir / image_subdir
    image_dir.mkdir(parents=True, exist_ok=True)

    if any(image_dir.iterdir()) and not overwrite:
        raise RuntimeError(
            f"{image_dir} already contains files. Pass --overwrite to rebuild the sequence."
        )
    if overwrite:
        _clear_directory(image_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and saved >= max_frames):
            break
        if frame_idx % every_n == 0:
            filename = image_dir / f"{sequence_name}_{saved:05d}.png"
            if not cv2.imwrite(str(filename), frame):
                raise RuntimeError(f"Failed to write frame {filename}")
            saved += 1
        frame_idx += 1

    cap.release()
    if saved == 0:
        raise RuntimeError("No frames were exported. Check sampling parameters.")
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MP4 frames into EC-TSS dataset layout.")
    parser.add_argument("--video", type=Path, required=True, help="Path to an input MP4 file.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/video_benchmark_generated"),
        help="Where the new sequence folder will be created.",
    )
    parser.add_argument(
        "--sequence-name",
        type=str,
        default=None,
        help="Name for the created sequence (defaults to the video stem).",
    )
    parser.add_argument(
        "--image-subdir",
        type=str,
        default="images",
        help="Sub-directory name that stores RGB frames.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Sample every N frames (use >1 to decimate long videos).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional limit on the number of exported frames (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear the target image directory before exporting new frames.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    max_frames = None if args.max_frames <= 0 else args.max_frames
    sequence_name = args.sequence_name or args.video.stem

    saved = extract_sequence(
        args.video,
        args.dataset_root,
        sequence_name,
        every_n=max(1, args.stride),
        max_frames=max_frames,
        image_subdir=args.image_subdir,
        overwrite=args.overwrite,
    )
    print(f"✓ Exported {saved} frames to {args.dataset_root/sequence_name/args.image_subdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
