#!/usr/bin/env python3
"""Extract frames from RVM demo videos into VideoMattingDataset format."""
import argparse
from pathlib import Path
import cv2


def extract_frames(video_path: Path, output_dir: Path, max_frames: int = 300):
    """Extract frames from video to images/XXXXXX.png format."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return 0

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames > 0 and frame_count >= max_frames:
            break

        frame_path = images_dir / f"{frame_count:06d}.png"
        cv2.imwrite(str(frame_path), frame)
        frame_count += 1

        if frame_count % 50 == 0:
            print(f"  Extracted {frame_count} frames...")

    cap.release()
    return frame_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--pattern", default="*.mp4")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(args.input_dir.glob(args.pattern))
    print(f"Found {len(video_files)} videos matching {args.pattern}")

    # Only extract raw videos (not _modnet_com or _ours_com comparisons)
    raw_videos = [v for v in video_files if not any(
        suffix in v.stem for suffix in ["_modnet_", "_ours_", "_bgmv2_"]
    )]

    print(f"Extracting frames from {len(raw_videos)} raw videos...")
    for video_path in raw_videos:
        seq_name = video_path.stem
        output_seq_dir = args.output_dir / seq_name

        if (output_seq_dir / "images").exists():
            existing_frames = len(list((output_seq_dir / "images").glob("*.png")))
            if existing_frames > 0:
                print(f"SKIP {seq_name}: already has {existing_frames} frames")
                continue

        print(f"\nExtracting {seq_name}...")
        num_frames = extract_frames(video_path, output_seq_dir, args.max_frames)
        print(f"  -> {num_frames} frames extracted to {output_seq_dir}/images/")

    print("\nDone!")


if __name__ == "__main__":
    main()
