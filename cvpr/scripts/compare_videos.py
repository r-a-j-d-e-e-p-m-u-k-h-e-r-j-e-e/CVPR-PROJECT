#!/usr/bin/env python3
"""Extract frames from videos for comparison."""
import sys
import cv2
import numpy as np
from pathlib import Path

if len(sys.argv) < 3:
    print("Usage: python compare_videos.py video1.mp4 video2.mp4 [output_dir]")
    sys.exit(1)

video1_path = Path(sys.argv[1])
video2_path = Path(sys.argv[2])
output_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("comparison_frames")

output_dir.mkdir(exist_ok=True, parents=True)

# Open videos
cap1 = cv2.VideoCapture(str(video1_path))
cap2 = cv2.VideoCapture(str(video2_path))

if not cap1.isOpened() or not cap2.isOpened():
    print("Error: Could not open one or both videos")
    sys.exit(1)

total_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
fps = int(cap1.get(cv2.CAP_PROP_FPS))

# Extract frames at key points: start, 25%, 50%, 75%, end
frame_indices = [
    0,  # Start
    total_frames // 4,  # 25%
    total_frames // 2,  # 50%
    3 * total_frames // 4,  # 75%
    total_frames - 1,  # End
]

print(f"Extracting {len(frame_indices)} frame pairs from videos...")
print(f"Total frames: {total_frames}, FPS: {fps}")

for idx in frame_indices:
    # Seek to frame
    cap1.set(cv2.CAP_PROP_POS_FRAMES, idx)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, idx)

    # Read frames
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1 or not ret2:
        print(f"Warning: Could not read frame {idx}")
        continue

    # Save individual frames
    cv2.imwrite(str(output_dir / f"frame_{idx:04d}_original.png"), frame1)
    cv2.imwrite(str(output_dir / f"frame_{idx:04d}_cleaned.png"), frame2)

    # Create side-by-side comparison
    comparison = np.hstack([frame1, frame2])
    cv2.imwrite(str(output_dir / f"frame_{idx:04d}_comparison.png"), comparison)

    print(f"  Frame {idx} ({idx/total_frames*100:.1f}%): {idx/fps:.2f}s")

cap1.release()
cap2.release()

print(f"\n✓ Saved comparison frames to: {output_dir}")
print(f"  - {len(frame_indices)} original frames")
print(f"  - {len(frame_indices)} cleaned frames")
print(f"  - {len(frame_indices)} side-by-side comparisons")
