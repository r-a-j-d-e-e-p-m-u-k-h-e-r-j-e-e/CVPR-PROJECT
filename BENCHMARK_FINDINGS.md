# EC-TSS Benchmark Findings

## Critical Discovery: Ground Truth Limitations

### Issue
The current benchmark dataset (`datasets/benchmark_minimal`) uses **per-frame ground truth alphas** generated independently by MODNet for each frame. This creates a fundamental problem when evaluating temporal stabilization methods.

### Why This Matters

**Spatial Metrics (SAD, MSE, Conn) are INVALID for temporal methods:**
- Per-frame baseline: Compares MODNet output to MODNet GT → artificially low error (SAD ≈ 3.4K)
- EMA/EC-TSS: Compare temporally-smoothed predictions to per-frame GT → artificially HIGH error (SAD ≈ 100K+)

**Example from Frame 1:**
```
Matte vs GT:  sum(|diff|) = 3,635
EMA vs GT:    sum(|diff|) = 123,764  (34x higher!)
```

This happens because:
1. EMA carries state from frame 0 (mean alpha = 0.420)
2. Frame 1 GT is independently generated (mean alpha = 0.471)
3. EMA smooths the transition, but GT does NOT
4. Difference measures penalize the smoothness we're trying to achieve!

### What IS Valid

**Temporal Metrics (FCD, HFTE, HES) remain valid:**
- Flow-Compensated Delta (FCD): Measures frame-to-frame flicker after optical flow alignment
- High-Frequency Temporal Energy (HFTE): Quantifies shimmer in edge regions
- Holistic Edge Stability (HES): Overall edge consistency

These metrics don't compare to GT - they measure temporal coherence directly.

### Current Results (15 frames, benchmark_minimal)

| Method     | FCD ↓ | HFTE ↓ | SAD (invalid) | MSE (invalid) | mIoU |
|-----------|-------|--------|---------------|---------------|------|
| Per-frame | TBD   | TBD    | 3,401         | 0.000006      | 0.9999 |
| EMA-0.9   | TBD   | TBD    | 107,736       | 0.027         | 0.8924 |
| EC-TSS    | TBD   | TBD    | 56,626        | 0.005         | 0.9905 |

**Interpretation:**
- Spatial metrics (SAD/MSE) are meaningless here - ignore them
- mIoU shows EC-TSS preserves overall accuracy better than EMA
- FCD/HFTE results needed (not computed in quick test)

### Fresh FCD/HFTE Sweep (benchmark_fast/vid_test_10s, 20 frames)

To validate Codex_A's harness fixes, I re-ran `run_temporal_benchmark.py` on `datasets/benchmark_fast` with MODNet/CPU and logged the CSV/report artifacts under `results/benchmark_fast_*`. The dataset is tiny (only 20 frames) but already shows that EC-TSS currently underperforms the EMA baseline on temporal metrics:

| Method     | FCD ↓ | HFTE ↓ |
|------------|-------|--------|
| Per-frame  | 0.0335 ± 0.0189 | 0.00111 ± 0.00046 |
| EMA-0.9    | **0.00782 ± 0.00133** | **0.000288 ± 0.000237** |
| EC-TSS     | 0.0238 ± 0.0123 | 0.00150 ± 0.000261 |

Implication: the current default stabilizer is still too aggressive/unstable on this sequence. We either need to tune the controller (edge gate thresholds, HFTE damping) or add exposure/flicker-aware heuristics before scaling to VideoMatting108.

## What We Need

### Option 1: Real Video Dataset (Recommended)
Download dataset with temporal ground truth:
- VideoMatting108 (192GB, requires manual download from BaiduYun)
- RVM validation set
- Adobe VideoMatting dataset

### Option 2: Synthetic Evaluation
Generate videos from static portraits:
1. Take high-quality portrait images with GT alpha
2. Apply realistic motion/lighting variations
3. Compare stabilized output to static GT

### Option 3: Metric-Only Evaluation
- Focus entirely on temporal metrics (FCD, HFTE, HES)
- Don't report spatial metrics for temporal methods
- Compare only to other temporal baselines (EMA, Kalman filters)

## Action Plan

1. ✅ Identified GT limitation
2. ⏳ Download real video matting dataset
3. ⏳ Re-run benchmark with FCD/HFTE emphasis
4. ⏳ Generate comparison table for CVPR paper
5. ⏳ Create qualitative video comparisons

## Files Modified
- `cvpr/scripts/benchmark_comprehensive.py` - Fixed imports (line 34-39)
- Created `quick_benchmark.py` - Lightweight test
- Created `debug_metrics.py` - Metrics investigation
- Created `inspect_alphas.py` - Alpha difference analysis

## Newly Observed Gaps (2024-XX-XX)

- `quick_benchmark.py` now exposes a `--csv-out` flag, but the implementation always opens the file in write mode (`with args.csv_out.open("w", ...)`), so runs **overwrite** prior measurements instead of appending like Codex_A documented. We need an append option (even simple `--csv-append`) to accumulate multiple quick sweeps without hand-merging.
