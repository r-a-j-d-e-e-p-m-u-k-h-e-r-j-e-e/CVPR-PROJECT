#!/usr/bin/env python3
"""Debug metrics to understand what's happening."""
import numpy as np
import cv2
from pathlib import Path
from cvpr.src.video_dataset import VideoMattingDataset
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.stabilizer import TemporalStabilizer

# Load one frame
dataset = VideoMattingDataset.from_root(Path("datasets/benchmark_minimal"))
sequence = list(dataset)[0]
frames = list(sequence.iter_frames())

# Load model
config = MattingModelConfig(
    model_path=Path("cvpr/models/modnet.onnx"),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    input_size=(512, 512)
)
model = create_matting_model("modnet", config)

# Process first 3 frames
stabilizer = TemporalStabilizer()
ema_state = None
ema_decay = 0.9

for idx in range(min(3, len(frames))):
    sample = frames[idx]
    matte = model.predict(sample.image).astype(np.float32)
    gt = sample.alpha.astype(np.float32)
    if gt.max() > 1.0:
        gt /= 255.0

    # Per-frame
    sad_perframe = np.sum(np.abs(matte - gt))

    # EMA
    if ema_state is None:
        ema_state = matte.copy()
    else:
        ema_state = ema_decay * ema_state + (1.0 - ema_decay) * matte
    sad_ema = np.sum(np.abs(ema_state - gt))

    # EC-TSS
    stabilized = stabilizer.stabilize(sample.image, matte)
    sad_ectss = np.sum(np.abs(stabilized - gt))

    print(f"\nFrame {idx}:")
    print(f"  Matte range: [{matte.min():.3f}, {matte.max():.3f}]")
    print(f"  GT range: [{gt.min():.3f}, {gt.max():.3f}]")
    print(f"  EMA range: [{ema_state.min():.3f}, {ema_state.max():.3f}]")
    print(f"  Stabilized range: [{stabilized.min():.3f}, {stabilized.max():.3f}]")
    print(f"  SAD per-frame: {sad_perframe:.2f}")
    print(f"  SAD EMA: {sad_ema:.2f}")
    print(f"  SAD EC-TSS: {sad_ectss:.2f}")

    # Save visualization
    vis_dir = Path("results/debug_vis")
    vis_dir.mkdir(exist_ok=True, parents=True)
    cv2.imwrite(str(vis_dir / f"frame{idx}_matte.png"), (matte * 255).astype(np.uint8))
    cv2.imwrite(str(vis_dir / f"frame{idx}_gt.png"), (gt * 255).astype(np.uint8))
    cv2.imwrite(str(vis_dir / f"frame{idx}_ema.png"), (ema_state * 255).astype(np.uint8))
    cv2.imwrite(str(vis_dir / f"frame{idx}_ectss.png"), (stabilized * 255).astype(np.uint8))

print("\nVisualizations saved to results/debug_vis/")
