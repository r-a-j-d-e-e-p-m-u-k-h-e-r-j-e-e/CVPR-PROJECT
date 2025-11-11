# EC-TSS Critical Bug Report

## Problem

EC-TSS performs **worse** than simple EMA smoothing:
- EMA FCD: 0.007927 (75% better than Per-Frame)
- **EC-TSS FCD: 0.024262 (only 24% better than Per-Frame)**
- **EC-TSS HFTE: 0.001240 (WORSE than Per-Frame's 0.000989)**

## Root Cause: Inverted Attention Logic

### The Bug (edge_aware_attention.py:148-195)

The attention map logic is **backwards**:

```python
# Line 168: Computes edge attention based on CURRENT frame edges
edge_attn = self.compute_edge_attention(alpha_current)

# Line 164 comment: "Higher values = more temporal blending"
# Line 185-190: Combines attention maps
attention = (
    0.35 * edge_attn +      # HIGH at edges
    0.25 * flow_attn +      # HIGH at motion
    0.25 * uncertainty_attn  # HIGH at uncertain regions
    0.15 * consistency_attn
) / total_weight

# stabilizer.py:2128: Uses attention for temporal blending
temporal_weight = 0.85 * attention_map  # Higher attention = MORE warped frame
edge_guided = temporal_weight * warped + (1 - temporal_weight) * current
```

### Why This Is Wrong

**Current Behavior:**
- Edge attention is HIGH at edges/hair (high-frequency regions)
- This means EC-TSS applies **MORE temporal blending** at edges
- But optical flow is **LEAST accurate** at edges!
- Warped mattes at edges are often **misaligned**
- Result: Blending misaligned warped mattes creates:
  - **Ghosting** (increases FCD)
  - **High-frequency artifacts** (increases HFTE)

**Correct Behavior Should Be:**
- Edge attention should be LOW at edges (reduce temporal blending where warped is unreliable)
- Edge attention should be HIGH in smooth regions (increase temporal blending where warped is accurate)

## Evidence

### From Benchmark Results:
```
Method          FCD         HFTE        EdgeFCD     EdgeHFTE    
---------------------------------------------------------------
Per-Frame       0.031834    0.000989    0.176576    0.031340
EMA-0.9         0.007927    0.000564    0.072875    0.015196  ✓ Best
EC-TSS          0.024262    0.001240    0.104704    0.039964  ✗ Worst at HFTE!
```

- **EdgeHFTE** (edge high-frequency energy) is WORST for EC-TSS (0.039964)
- This proves EC-TSS is introducing high-frequency artifacts AT EDGES
- Exactly where the inverted attention logic would cause problems

### From Code:

**stabilizer.py:2128:**
```python
temporal_weight = base_alpha * attention_map  # 0.85 * attention
edge_guided = temporal_weight * warped + (1 - temporal_weight) * current
```
Higher attention → More warped frame → More temporal smoothing

**edge_aware_attention.py:59-73:**
```python
# Compute gradients using Sobel on CURRENT frame
grad_x = cv2.Sobel(alpha_uint8, cv2.CV_32F, 1, 0, ksize=3)
grad_y = cv2.Sobel(alpha_uint8, cv2.CV_32F, 0, 1, ksize=3)
edge_mag = np.sqrt(grad_x**2 + grad_y**2) / 255.0
edge_attention = np.clip(edge_mag / (self.edge_threshold + 1e-6), 0, 1)
```
Edge magnitude is HIGH at edges → edge_attention is HIGH at edges

## The Fix

**Option 1: Invert the attention map**
```python
# edge_aware_attention.py:193
attention = np.clip(attention, 0, 1)
attention = 1.0 - attention  # INVERT: High edges → Low temporal blending
return attention
```

**Option 2: Change the semantic (better)**
```python
# stabilizer.py:2128
temporal_weight = base_alpha * (1.0 - attention_map)  # Invert here
edge_guided = temporal_weight * warped + (1 - temporal_weight) * current
```

**Option 3: Redesign attention (best, but more work)**
- Compute attention based on WARPED-CURRENT agreement
- High agreement → High temporal blending
- Low agreement (at edges with misalignment) → Low temporal blending

## Impact on Novelty Claims

This is a **fundamental design flaw** that undermines the novelty claims:

1. Paper claims: "edge-aware confidence gating for stable boundary preservation"
2. Reality: Edge-aware attention DESTABILIZES boundaries

Without fixing this, EC-TSS cannot demonstrate novelty over EMA.

## Next Steps

1. Fix the inverted attention logic
2. Re-run benchmarks to verify improvement
3. Compare against actual baselines (RVM, BackgroundMatting)
4. Only then can novelty be claimed
