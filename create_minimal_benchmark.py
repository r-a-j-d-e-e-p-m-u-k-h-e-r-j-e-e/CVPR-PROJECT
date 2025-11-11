#!/usr/bin/env python3
"""
Create a minimal benchmark dataset by running MODNet on test video
and using its output as pseudo-ground-truth for temporal metrics.
This allows us to measure temporal stability improvement.
"""
import cv2
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm

# Add cvpr to path
sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.matting_model import create_matting_model, MattingModelConfig

def create_benchmark(video_path, model_path, output_root, max_frames=100):
    """Create benchmark with pseudo-GT alphas from stable processing."""

    video_path = Path(video_path)
    output_root = Path(output_root)

    # Create output structure
    seq_name = video_path.stem
    seq_dir = output_root / seq_name
    images_dir = seq_dir / "images"
    alpha_dir = seq_dir / "alpha"

    images_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    # Load matting model
    print(f"Loading matting model from {model_path}...")
    config = MattingModelConfig(model_path=model_path, input_size=(512, 512))
    model = create_matting_model("modnet", config)

    # Process video
    print(f"Processing video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total_frames = min(total_frames, max_frames)

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Generating benchmark")

    while frame_idx < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Save input frame
        frame_path = images_dir / f"{frame_idx:06d}.png"
        cv2.imwrite(str(frame_path), frame)

        # Generate pseudo-GT alpha (use raw MODNet output as reference)
        alpha = model.predict(frame)
        alpha_uint8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
        alpha_path = alpha_dir / f"{frame_idx:06d}.png"
        cv2.imwrite(str(alpha_path), alpha_uint8)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    print(f"\n✓ Created benchmark at: {seq_dir}")
    print(f"  Frames: {frame_idx}")
    print(f"  Images: {images_dir}")
    print(f"  Alphas: {alpha_dir}")

    return seq_dir

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path, help="Input video")
    parser.add_argument("model", type=Path, help="MODNet ONNX model")
    parser.add_argument("--output", type=Path, default=Path("datasets/benchmark_minimal"),
                        help="Output directory")
    parser.add_argument("--max-frames", type=int, default=100,
                        help="Maximum frames to process")

    args = parser.parse_args()

    create_benchmark(args.video, args.model, args.output, args.max_frames)
