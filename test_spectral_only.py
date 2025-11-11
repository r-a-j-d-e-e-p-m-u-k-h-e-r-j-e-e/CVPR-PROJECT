#!/usr/bin/env python3
"""
Test EC-TSS with spectral-only approach (minimal optical flow fusion).
This tests if the NOVEL frequency-domain approach can beat EMA.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.stabilizer import TemporalStabilizer
from src.matting_model import create_matting_model, MattingModelConfig
from src.metrics import flow_compensated_delta, high_frequency_temporal_energy
from src.flow_utils import compute_farneback_flow
import cv2
import numpy as np

# Load test sequence
seq_dir = Path("datasets/VideoMatting108_subset/vid_test_10s")
images = sorted((seq_dir / "images").glob("*.png"))[:5]
images_bgr = [cv2.imread(str(img)) for img in images]

print("="*70)
print("SPECTRAL-ONLY EC-TSS TEST")
print("="*70)
print(f"\nProcessing {len(images)} frames...")

# Create matting model
model_cfg = MattingModelConfig(model_path=Path("cvpr/models/modnet.onnx"))
matting_model = create_matting_model("modnet", model_cfg)

# Predict per-frame mattes
mattes_perframe = []
for img in images_bgr:
    matte = matting_model.predict(img)
    mattes_perframe.append(matte)

# Test 3 approaches:
# 1. EMA (baseline)
# 2. EC-TSS default (optical flow + spectral)
# 3. EC-TSS spectral-focused (minimal optical flow, rely on spectral)

results = {}

# EMA baseline
print("\n1. Running EMA baseline...")
ema_matte = None
ema_results = []
for matte in mattes_perframe:
    if ema_matte is None:
        ema_matte = matte.copy()
    else:
        ema_matte = 0.9 * ema_matte + 0.1 * matte
    ema_results.append(ema_matte.copy())
results["EMA"] = ema_results

# EC-TSS spectral-focused: Lower fusion_alpha to minimize optical flow influence
print("\n2. Running EC-TSS (spectral-focused)...")
stabilizer_spectral = TemporalStabilizer(
    fusion_alpha=0.15,  # Very low - trust current frame, minimal optical flow blending
    ema_strength=0.95,  # Higher EMA for stable base
    enable_edge_spectral=True,  # Enable novel spectral filtering
    spectral_blend=0.95,  # Strong spectral filtering
    enable_edge_attention=False,  # Disable broken edge attention
    enable_learned_fusion=False,
    enable_multiscale=False,
    enable_depth=False,
)
spectral_results = []
for img in images_bgr:
    matte = matting_model.predict(img)
    stabilized = stabilizer_spectral.stabilize(img, matte)
    spectral_results.append(stabilized)
results["EC-TSS-Spectral"] = spectral_results

# EC-TSS default (for comparison)
print("\n3. Running EC-TSS (default)...")
stabilizer_default = TemporalStabilizer()
default_results = []
for img in images_bgr:
    matte = matting_model.predict(img)
    stabilized = stabilizer_default.stabilize(img, matte)
    default_results.append(stabilized)
results["EC-TSS-Default"] = default_results

# Compute metrics
print("\n" + "="*70)
print("RESULTS:")
print("="*70)

grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in images_bgr]

for method_name, mattes in results.items():
    fcd_vals = []
    hfte_vals = []
    
    for i in range(1, len(mattes)):
        flow = compute_farneback_flow(
            grays[i-1], grays[i],
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2
        )
        fcd = flow_compensated_delta(mattes[i-1], mattes[i], flow)
        hfte = high_frequency_temporal_energy(mattes[i-1], mattes[i])
        fcd_vals.append(fcd)
        hfte_vals.append(hfte)
    
    fcd_mean = np.mean(fcd_vals)
    hfte_mean = np.mean(hfte_vals)
    
    print(f"\n{method_name}:")
    print(f"  FCD:  {fcd_mean:.6f}")
    print(f"  HFTE: {hfte_mean:.6f}")

print("\n" + "="*70)
print("KEY FINDING:")
print("If EC-TSS-Spectral beats EMA, the NOVEL spectral approach works!")
print("="*70)
