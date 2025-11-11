#!/usr/bin/env python3
"""Inspect alpha values to understand the huge SAD."""
import cv2
import numpy as np
from pathlib import Path

vis_dir = Path("results/debug_vis")

# Load frame 1 results
gt = cv2.imread(str(vis_dir / "frame1_gt.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
matte = cv2.imread(str(vis_dir / "frame1_matte.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
ema = cv2.imread(str(vis_dir / "frame1_ema.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

print("Frame 1 analysis:")
print(f"GT shape: {gt.shape}, range: [{gt.min():.3f}, {gt.max():.3f}], mean: {gt.mean():.3f}")
print(f"Matte shape: {matte.shape}, range: [{matte.min():.3f}, {matte.max():.3f}], mean: {matte.mean():.3f}")
print(f"EMA shape: {ema.shape}, range: [{ema.min():.3f}, {ema.max():.3f}], mean: {ema.mean():.3f}")

# Compute differences
diff_matte = np.abs(matte - gt)
diff_ema = np.abs(ema - gt)

print(f"\nDifference statistics:")
print(f"Matte vs GT: mean={diff_matte.mean():.6f}, max={diff_matte.max():.6f}, sum={diff_matte.sum():.2f}")
print(f"EMA vs GT: mean={diff_ema.mean():.6f}, max={diff_ema.max():.6f}, sum={diff_ema.sum():.2f}")

# Count pixels with large differences
large_diff_matte = (diff_matte > 0.5).sum()
large_diff_ema = (diff_ema > 0.5).sum()
print(f"\nPixels with >0.5 difference:")
print(f"Matte vs GT: {large_diff_matte} ({100*large_diff_matte/diff_matte.size:.2f}%)")
print(f"EMA vs GT: {large_diff_ema} ({100*large_diff_ema/diff_ema.size:.2f}%)")

# Save difference maps
cv2.imwrite(str(vis_dir / "diff_matte.png"), (diff_matte * 255).astype(np.uint8))
cv2.imwrite(str(vis_dir / "diff_ema.png"), (diff_ema * 255).astype(np.uint8))
print(f"\nSaved difference maps to {vis_dir}")

# Check if EMA is actually different from matte
same_values = np.allclose(matte, ema, atol=0.01)
print(f"\nEMA ≈ Matte (within 0.01): {same_values}")
if not same_values:
    print(f"Max difference between EMA and Matte: {np.abs(ema - matte).max():.6f}")
    print(f"Mean difference between EMA and Matte: {np.abs(ema - matte).mean():.6f}")
