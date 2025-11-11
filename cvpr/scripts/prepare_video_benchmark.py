#!/usr/bin/env python3
"""
Prepare video benchmark dataset from existing videos.
Extracts frames and creates proper dataset structure for evaluation.
"""
import argparse
import cv2
from pathlib import Path
import json
from tqdm import tqdm


def extract_video_frames(video_path: Path, output_dir: Path, max_frames: int = None):
    """Extract frames from video file."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    # Create output directory
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path.name}")
    print(f"  Total frames: {total_frames}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Resolution: {width}x{height}")

    if max_frames:
        total_frames = min(total_frames, max_frames)
        print(f"  Extracting: {total_frames} frames")

    frame_count = 0
    pbar = tqdm(total=total_frames, desc="Extracting frames")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if max_frames and frame_count >= max_frames:
            break

        # Save frame
        frame_path = images_dir / f"{frame_count:06d}.png"
        cv2.imwrite(str(frame_path), frame)

        frame_count += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    # Save metadata
    metadata = {
        "source_video": str(video_path),
        "total_frames": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Extracted {frame_count} frames to {output_dir}")
    print(f"✓ Saved metadata to {metadata_path}")

    return frame_count


def main():
    parser = argparse.ArgumentParser(description="Prepare video benchmark from existing videos")
    parser.add_argument("video_path", type=Path, help="Path to input video file")
    parser.add_argument("output_dir", type=Path, help="Output directory for frames")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum number of frames to extract")
    parser.add_argument("--sequence-name", type=str, default=None,
                        help="Sequence name (defaults to video filename)")

    args = parser.parse_args()

    # Create sequence directory
    sequence_name = args.sequence_name or args.video_path.stem
    sequence_dir = args.output_dir / sequence_name

    # Extract frames
    extract_video_frames(args.video_path, sequence_dir, args.max_frames)

    print(f"\n✓ Benchmark sequence ready at: {sequence_dir}")
    print(f"\nTo run EC-TSS evaluation:")
    print(f"  python cvpr/scripts/evaluate_video.py {args.output_dir} " +
          "cvpr/models/modnet.onnx --backend modnet --use-stabilizer")


if __name__ == "__main__":
    main()
