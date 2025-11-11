#!/usr/bin/env python3
"""Generate ground truth alpha masks for RVM benchmark sequences using RVM model."""
import sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

# Add cvpr to path
sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.matting_model import MattingModelConfig, create_matting_model

def generate_alphas_for_sequence(sequence_dir: Path, model, output_alpha_dir: Path):
    """Generate alpha masks for all images in a sequence."""
    images_dir = sequence_dir / "images"
    if not images_dir.exists():
        print(f"No images directory in {sequence_dir}")
        return 0

    output_alpha_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))

    for img_path in tqdm(image_files, desc=f"Processing {sequence_dir.name}"):
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Failed to read {img_path}")
            continue

        # Generate alpha
        alpha = model.predict(img)

        # Save alpha as PNG (0-255)
        alpha_uint8 = (alpha * 255).astype(np.uint8)
        output_path = output_alpha_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(output_path), alpha_uint8)

    return len(image_files)

def main():
    benchmark_dir = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/rvm_benchmark")
    model_path = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr/models/rvm_mobilenetv3_fp32.onnx")

    if not benchmark_dir.exists():
        print(f"Benchmark directory not found: {benchmark_dir}")
        return

    # Create RVM model
    print("Loading RVM model...")
    config = MattingModelConfig(model_path=model_path)
    model = create_matting_model("rvm", config)

    # Process each sequence
    sequences = [d for d in benchmark_dir.iterdir() if d.is_dir()]
    print(f"Found {len(sequences)} sequences")

    total_frames = 0
    for seq_dir in sequences:
        alpha_dir = seq_dir / "alpha"
        count = generate_alphas_for_sequence(seq_dir, model, alpha_dir)
        total_frames += count
        print(f"Generated {count} alpha masks for {seq_dir.name}")

    print(f"\nTotal: {total_frames} alpha masks generated")
    print("Ground truth generation complete!")

if __name__ == "__main__":
    main()
