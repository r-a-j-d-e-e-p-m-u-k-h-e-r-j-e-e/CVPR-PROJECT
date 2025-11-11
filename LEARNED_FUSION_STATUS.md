# Learned Fusion Network Status

## Current Status: DISABLED BY DEFAULT

The `LearnedFusionNetwork` and `AdaptiveTemporalFusion` modules exist in the codebase but are:

1. **NOT TRAINED**: Networks use random initialization
2. **NOT USED IN BENCHMARKS**: `enable_learned_fusion=False` by default in `TemporalStabilizer`
3. **OPTIONAL FEATURE**: Can only be enabled with explicit flag

## Code Locations

- **Implementation**: `cvpr/src/learned_fusion.py`
- **Integration**: `cvpr/src/stabilizer.py:729` (disabled by default)
- **Training script**: `cvpr/scripts/train_selfsupervised.py` (exists but unused)

## Action Required

### Option 1: Remove Claims (RECOMMENDED)
- Remove references to "learned fusion" from paper abstract
- Keep code for future work
- Document as "training-free" approach only

### Option 2: Actually Train It
- Run `train_selfsupervised.py` on video dataset
- Validate improvements over hand-crafted fusion
- Add to ablation study in paper

## Current Paper Claims to Fix

From abstract:
> "adaptive fusion weights based on motion, occlusion, and uncertainty"

This is true for the **hand-crafted** approach, NOT the learned network.

## Verification

```bash
# Learned fusion is OFF by default
grep "enable_learned_fusion.*False" cvpr/src/stabilizer.py
# Result: Line 729

# All benchmarks use hand-crafted fusion
grep "enable_learned_fusion" run_temporal_benchmark.py
# Result: Not mentioned (uses defaults, which is False)
```

## Conclusion

EC-TSS is a **training-free** system. The "learned fusion" module is experimental and unused.
All results in this paper use hand-crafted temporal fusion.

**NO MISLEADING CLAIMS** as long as we don't mention "learned" in the paper.
