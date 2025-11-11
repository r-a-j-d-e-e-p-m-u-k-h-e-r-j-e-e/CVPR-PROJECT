#!/usr/bin/env python3
"""Create a short test clip from a video for faster testing."""
import sys
from pathlib import Path
import cv2

if len(sys.argv) < 2:
    print("Usage: python scripts/create_test_clip.py input_video.mp4 [duration_seconds] [output_name]")
    sys.exit(1)

input_path = Path(sys.argv[1])
duration = int(sys.argv[2]) if len(sys.argv) > 2 else 10
output_path = Path(sys.argv[3]) if len(sys.argv) > 3 else input_path.parent / f"{input_path.stem}_test_{duration}s.mp4"

# Open input video
cap = cv2.VideoCapture(str(input_path))
if not cap.isOpened():
    print(f"Error: Could not open {input_path}")
    sys.exit(1)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

max_frames = duration * fps
print(f"Input: {width}x{height} @ {fps} FPS, {total_frames} frames")
print(f"Extracting first {duration} seconds ({min(max_frames, total_frames)} frames)...")

# Setup output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

# Copy frames
frame_count = 0
while frame_count < max_frames:
    ret, frame = cap.read()
    if not ret:
        break
    out.write(frame)
    frame_count += 1

cap.release()
out.release()

print(f"✓ Created {duration}s test clip: {output_path}")
print(f"  Frames: {frame_count}, Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
