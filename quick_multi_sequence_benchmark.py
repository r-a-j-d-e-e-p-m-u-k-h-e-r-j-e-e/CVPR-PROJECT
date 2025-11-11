#!/usr/bin/env python3
"""
FAST multi-sequence benchmark for EC-TSS CVPR submission.
Uses 4 diverse RVM sequences x 30 frames each = 120 total frames.
"""
import sys
import csv
import numpy as np
from pathlib import Path
from tqdm import tqdm
import cv2

from cvpr.src.matting_model import create_matting_model, MattingModelConfig
from cvpr.src.stabilizer import TemporalStabilizer
from cvpr.src.metrics import (
    flow_compensated_delta,
    high_frequency_temporal_energy,
)
from cvpr.src.flow_utils import compute_farneback_flow

def extract_frames_from_video(video_path, max_frames=30):
    """Extract frames from video file."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    for _ in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()
    return frames

def compute_temporal_metrics(alpha_sequence):
    """Compute FCD and HFTE for a sequence of alpha masks."""
    if len(alpha_sequence) < 2:
        return None, None

    fcds = []
    hftes = []

    for i in range(len(alpha_sequence) - 1):
        alpha_prev = alpha_sequence[i]
        alpha_curr = alpha_sequence[i + 1]

        # Compute optical flow
        flow = compute_farneback_flow(
            (alpha_prev * 255).astype(np.uint8),
            (alpha_curr * 255).astype(np.uint8)
        )

        # FCD
        fcd = flow_compensated_delta(alpha_prev, alpha_curr, flow)
        fcds.append(fcd)

        # HFTE
        hfte = high_frequency_temporal_energy(alpha_prev, alpha_curr)
        hftes.append(hfte)

    return np.mean(fcds), np.mean(hftes)

def run_method(frames, method_name, stabilizer=None):
    """Run matting method on frames and return alpha sequence."""
    # Create MODNet model
    model_path = Path("cvpr/models/modnet.onnx")
    config = MattingModelConfig(
        model_path=model_path,
        input_size=(512, 512),
        providers=["CPUExecutionProvider"]
    )
    model = create_matting_model("modnet", config)

    alphas = []
    for frame in tqdm(frames, desc=f"{method_name}", leave=False):
        alpha = model.predict(frame)

        if method_name == "EC-TSS" and stabilizer is not None:
            alpha = stabilizer.stabilize(frame, alpha)
        elif method_name == "EMA" and len(alphas) > 0:
            # Simple EMA baseline
            alpha = 0.9 * alphas[-1] + 0.1 * alpha

        alphas.append(alpha)

    return alphas

def main():
    # Setup
    dataset_dir = Path("datasets/rvm_demo_videos/Footage")
    output_csv = Path("results/quick_multisequence_benchmark.csv")
    output_csv.parent.mkdir(exist_ok=True)

    # Select 4 diverse sequences
    sequences = [
        ("asianboss", dataset_dir / "asianboss.mp4"),
        ("dance", dataset_dir / "dance.mp4"),
        ("b5", dataset_dir / "b5.mp4"),
        ("bilibili", dataset_dir / "bilibili.mp4"),
    ]

    results = []

    for seq_name, video_path in sequences:
        print(f"\n{'='*80}")
        print(f"Processing: {seq_name}")
        print(f"{'='*80}")

        # Load frames
        frames = extract_frames_from_video(video_path, max_frames=30)
        print(f"Loaded {len(frames)} frames")

        # Method 1: Per-Frame (baseline)
        print("\n[1/3] Per-Frame baseline...")
        alphas_perframe = run_method(frames, "Per-Frame", stabilizer=None)
        fcd_perframe, hfte_perframe = compute_temporal_metrics(alphas_perframe)

        results.append({
            'sequence': seq_name,
            'method': 'per_frame',
            'method_label': 'Per-Frame',
            'FCD_mean': fcd_perframe,
            'HFTE_mean': hfte_perframe,
            'frames': len(frames),
        })

        # Method 2: EMA baseline
        print("[2/3] EMA-0.9 baseline...")
        alphas_ema = run_method(frames, "EMA", stabilizer=None)
        fcd_ema, hfte_ema = compute_temporal_metrics(alphas_ema)

        results.append({
            'sequence': seq_name,
            'method': 'ema',
            'method_label': 'EMA-0.9',
            'FCD_mean': fcd_ema,
            'HFTE_mean': hfte_ema,
            'frames': len(frames),
        })

        # Method 3: EC-TSS
        print("[3/3] EC-TSS...")
        stabilizer = TemporalStabilizer()  # Use all defaults
        alphas_ectss = run_method(frames, "EC-TSS", stabilizer=stabilizer)
        fcd_ectss, hfte_ectss = compute_temporal_metrics(alphas_ectss)

        results.append({
            'sequence': seq_name,
            'method': 'ectss',
            'method_label': 'EC-TSS',
            'FCD_mean': fcd_ectss,
            'HFTE_mean': hfte_ectss,
            'frames': len(frames),
        })

        print(f"\nResults for {seq_name}:")
        print(f"  Per-Frame: FCD={fcd_perframe:.4f}, HFTE={hfte_perframe:.6f}")
        print(f"  EMA-0.9:   FCD={fcd_ema:.4f}, HFTE={hfte_ema:.6f}")
        print(f"  EC-TSS:    FCD={fcd_ectss:.4f}, HFTE={hfte_ectss:.6f}")
        print(f"  Gain:      FCD={((fcd_perframe-fcd_ectss)/fcd_perframe*100):.1f}%, " +
              f"HFTE={((hfte_perframe-hfte_ectss)/hfte_perframe*100):.1f}%")

    # Write CSV
    fieldnames = ['sequence', 'method', 'method_label', 'FCD_mean', 'HFTE_mean', 'frames']
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'='*80}")
    print(f"Results saved to: {output_csv}")
    print(f"{'='*80}")

    # Compute aggregate statistics
    print("\n## AGGREGATE RESULTS ##")

    for method_name in ['Per-Frame', 'EMA-0.9', 'EC-TSS']:
        method_results = [r for r in results if r['method_label'] == method_name]
        avg_fcd = np.mean([r['FCD_mean'] for r in method_results])
        avg_hfte = np.mean([r['HFTE_mean'] for r in method_results])
        print(f"{method_name:12s}: FCD={avg_fcd:.4f}, HFTE={avg_hfte:.6f}")

if __name__ == "__main__":
    main()
