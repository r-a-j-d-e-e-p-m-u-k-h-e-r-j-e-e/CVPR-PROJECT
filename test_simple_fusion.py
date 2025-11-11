#!/usr/bin/env python3
"""
Test if simple optical flow + warping + fusion can beat EMA.
This isolates the core temporal stabilization logic.
"""
import sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.flow_utils import compute_farneback_flow, warp_flow_field
from src.metrics import flow_compensated_delta, high_frequency_temporal_energy

# Load test sequence
seq_dir = Path("datasets/VideoMatting108_subset/vid_test_10s")
images = sorted((seq_dir / "images").glob("*.png"))
alphas_gt = sorted((seq_dir / "alpha").glob("*.png"))

print("="*70)
print("SIMPLE FUSION TEST: Can optical flow + fusion beat EMA?")
print("="*70)

# Simulate per-frame predictions with some noise (realistic scenario)
np.random.seed(42)
alphas_perframe = []
for alpha_path in alphas_gt[:5]:
    alpha = cv2.imread(str(alpha_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    # Add small noise to simulate matting model instability
    noise = np.random.randn(*alpha.shape) * 0.01
    alpha_noisy = np.clip(alpha + noise, 0, 1)
    alphas_perframe.append(alpha_noisy)

# Load images for optical flow
images_bgr = [cv2.imread(str(img)) for img in images[:5]]
grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in images_bgr]

print(f"\nProcessing {len(alphas_perframe)} frames...")

# Test 3 methods
results = {
    "perframe": [],
    "ema": [],
    "simple_fusion": []
}

ema_matte = None
prev_gray = None
prev_matte = None

for i, alpha_current in enumerate(alphas_perframe):
    results["perframe"].append(alpha_current.copy())
    
    # EMA smoothing
    if ema_matte is None:
        ema_matte = alpha_current.copy()
    else:
        ema_matte = 0.9 * ema_matte + 0.1 * alpha_current
    results["ema"].append(ema_matte.copy())
    
    # Simple fusion with optical flow
    if prev_matte is None or prev_gray is None:
        results["simple_fusion"].append(alpha_current.copy())
    else:
        # Compute optical flow
        flow_fwd = compute_farneback_flow(
            prev_gray, grays[i],
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2
        )
        
        # Warp previous matte
        warped_matte = warp_flow_field(prev_matte, flow_fwd)
        
        # Simple confidence: high where current and warped agree
        diff = np.abs(alpha_current - warped_matte)
        confidence = np.exp(-(diff ** 2) / (2 * 0.1 ** 2))
        confidence = np.clip(confidence, 0.05, 1.0)
        
        # Fusion: blend based on confidence
        fusion_alpha = 0.7
        weight = fusion_alpha * confidence + (1.0 - fusion_alpha)
        weight = np.clip(weight, 0.0, 1.0)
        
        fused = weight * warped_matte + (1.0 - weight) * alpha_current
        results["simple_fusion"].append(fused)
    
    prev_gray = grays[i]
    prev_matte = results["simple_fusion"][-1]

# Compute FCD and HFTE metrics
print("\n" + "="*70)
print("RESULTS:")
print("="*70)

metric_results = {}

for method_name, mattes in results.items():
    fcd_vals = []
    hfte_vals = []

    for i in range(1, len(mattes)):
        prev_matte = mattes[i-1]
        curr_matte = mattes[i]

        # Compute flow between consecutive frames
        flow = compute_farneback_flow(
            grays[i-1], grays[i],
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2
        )

        # FCD
        fcd = flow_compensated_delta(prev_matte, curr_matte, flow)
        fcd_vals.append(fcd)

        # HFTE
        hfte = high_frequency_temporal_energy(prev_matte, curr_matte)
        hfte_vals.append(hfte)

    fcd_mean = np.mean(fcd_vals)
    hfte_mean = np.mean(hfte_vals)

    metric_results[method_name] = {"fcd": fcd_mean, "hfte": hfte_mean}

    print(f"\n{method_name.upper()}:")
    print(f"  FCD:  {fcd_mean:.6f}")
    print(f"  HFTE: {hfte_mean:.6f}")

print("\n" + "="*70)
print("CONCLUSION:")
simple_fcd = metric_results["simple_fusion"]["fcd"]
ema_fcd = metric_results["ema"]["fcd"]
if simple_fcd < ema_fcd:
    improvement = (ema_fcd - simple_fcd) / ema_fcd * 100
    print(f"✓ Simple fusion BEATS EMA by {improvement:.1f}%!")
    print("  → Optical flow + fusion approach works!")
else:
    worse = (simple_fcd - ema_fcd) / ema_fcd * 100
    print(f"✗ Simple fusion {worse:.1f}% WORSE than EMA")
    print("  → Fundamental problem with flow/warp/fusion logic")
print("="*70)
