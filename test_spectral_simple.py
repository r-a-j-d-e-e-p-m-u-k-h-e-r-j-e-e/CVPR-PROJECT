#!/usr/bin/env python3
"""
Simplified test: Apply different stabilization to existing per-frame mattes.
This isolates the temporal stabilization algorithms.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "cvpr"))

from src.flow_utils import compute_farneback_flow
from src.metrics import flow_compensated_delta, high_frequency_temporal_energy
import cv2
import numpy as np

# Load test sequence images
seq_dir = Path("datasets/VideoMatting108_subset/vid_test_10s")
images = sorted((seq_dir / "images").glob("*.png"))[:5]
alphas_gt = sorted((seq_dir / "alpha").glob("*.png"))[:5]

images_bgr = [cv2.imread(str(img)) for img in images]
grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in images_bgr]

# Load ground truth alphas and add small noise to simulate per-frame predictions
np.random.seed(42)
alphas_perframe = []
for alpha_path in alphas_gt:
    alpha = cv2.imread(str(alpha_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    # Add realistic noise (matting models have ~1-2% error)
    noise = np.random.randn(*alpha.shape) * 0.015
    alpha_noisy = np.clip(alpha + noise, 0, 1)
    alphas_perframe.append(alpha_noisy)

print("="*70)
print("SPECTRAL FILTERING TEST")
print("="*70)
print(f"\nTesting stabilization on {len(alphas_perframe)} frames...")

# Test 3 approaches
results = {}

# 1. EMA (baseline)
print("\n1. EMA baseline...")
ema_matte = None
ema_results = []
for alpha in alphas_perframe:
    if ema_matte is None:
        ema_matte = alpha.copy()
    else:
        ema_matte = 0.9 * ema_matte + 0.1 * alpha
    ema_results.append(ema_matte.copy())
results["EMA-0.9"] = ema_results

# 2. Stronger EMA
print("2. Stronger EMA (0.95)...")
ema_strong = None
ema_strong_results = []
for alpha in alphas_perframe:
    if ema_strong is None:
        ema_strong = alpha.copy()
    else:
        ema_strong = 0.95 * ema_strong + 0.05 * alpha
    ema_strong_results.append(ema_strong.copy())
results["EMA-0.95"] = ema_strong_results

# 3. Frequency-domain filtering (simplified version)
print("3. Frequency-domain (novel)...")
from collections import deque

window_size = 5
freq_history = deque(maxlen=window_size)
freq_results = []

for i, alpha in enumerate(alphas_perframe):
    freq_history.append(alpha.copy())
    
    if len(freq_history) < 3:  # Need at least 3 frames
        freq_results.append(alpha.copy())
        continue
    
    # Stack temporal window
    temporal_stack = np.stack(list(freq_history), axis=2)  # H x W x T
    
    # Apply FFT along temporal axis
    fft_result = np.fft.rfft(temporal_stack, axis=2)
    
    # Attenuate high frequencies (novel: spatially-adaptive based on edges)
    # Compute edge map from current frame
    alpha_u8 = (alpha * 255).astype(np.uint8)
    grad_x = cv2.Sobel(alpha_u8, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(alpha_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(grad_x**2 + grad_y**2) / 255.0
    
    # Adaptive cutoff: lower at edges (more smoothing), higher in smooth regions
    base_cutoff = 0.35
    edge_factor = np.clip(edge_mag / 0.05, 0, 1)  # Normalize edges
    adaptive_cutoff = base_cutoff * (1.0 - 0.5 * edge_factor)  # Reduce cutoff at edges
    
    # Apply frequency filter
    freq_bins = fft_result.shape[2]
    for freq_idx in range(freq_bins):
        freq_normalized = freq_idx / max(freq_bins - 1, 1)
        
        # Spatially-adaptive attenuation
        attenuation = np.where(
            freq_normalized > adaptive_cutoff,
            np.exp(-3 * (freq_normalized - adaptive_cutoff)),
            1.0
        )
        fft_result[:, :, freq_idx] *= attenuation
    
    # Inverse FFT
    filtered_stack = np.fft.irfft(fft_result, n=temporal_stack.shape[2], axis=2)
    
    # Take middle frame (most stable)
    mid_idx = len(freq_history) // 2
    filtered_alpha = np.real(filtered_stack[:, :, mid_idx])
    filtered_alpha = np.clip(filtered_alpha, 0, 1).astype(np.float32)
    
    freq_results.append(filtered_alpha)

results["Spectral-Adaptive"] = freq_results

# Compute metrics
print("\n" + "="*70)
print("RESULTS:")
print("="*70)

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
print("CONCLUSION:")
spectral_fcd = np.mean([flow_compensated_delta(results["Spectral-Adaptive"][i-1], results["Spectral-Adaptive"][i], 
                        compute_farneback_flow(grays[i-1], grays[i], pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2))
                       for i in range(1, len(results["Spectral-Adaptive"]))])
ema_fcd = np.mean([flow_compensated_delta(results["EMA-0.9"][i-1], results["EMA-0.9"][i],
                   compute_farneback_flow(grays[i-1], grays[i], pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2))
                  for i in range(1, len(results["EMA-0.9"]))])

if spectral_fcd < ema_fcd:
    improvement = (ema_fcd - spectral_fcd) / ema_fcd * 100
    print(f"✓ Spectral-Adaptive BEATS EMA by {improvement:.1f}%!")
    print("  → Novel frequency-domain approach WORKS!")
else:
    worse = (spectral_fcd - ema_fcd) / ema_fcd * 100
    print(f"✗ Spectral-Adaptive {worse:.1f}% worse than EMA")
    print("  → Need parameter tuning")
print("="*70)
