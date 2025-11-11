# Pre-Run Checklist for Depth-Aware Matting

## ⚠️ IMPORTANT: This code has NOT been tested on real videos

Before running on your actual video, please verify:

## 1. Environment Setup

```bash
# Create environment
conda env create -f environment.yml
conda activate cvpr-matting

# Verify core dependencies
python -c "import cv2; import numpy; import onnxruntime; print('✓ Core deps OK')"

# For depth features (optional)
pip install torch torchvision tqdm

# Verify depth dependencies
python -c "import torch; print('✓ PyTorch OK')"
```

## 2. Download Matting Model

```bash
# Create models directory
mkdir -p models

# Download MODNet (you need to get this from the official source)
# The download_models.sh script should handle this
./scripts/download_models.sh
```

## 3. Test on Synthetic Data First

```bash
# Run the integration test
python test_depth_integration.py
```

Expected output:
```
Testing EC-TSS with Depth Integration...
============================================================

1. Testing imports...
   ✓ Core imports successful

2. Checking depth module availability...
   Depth stabilizer available: True
   ✓ Depth stabilizer module imported

3. Testing stabilizer creation (without depth)...
   ✓ TemporalStabilizer created successfully
   - Depth enabled: False

4. Testing stabilizer with depth enabled...
   ✓ Depth-aware stabilizer created
   - Depth enabled: True

5. Testing stabilization on synthetic data...
   ✓ Stabilization successful
   - Output shape: (480, 640)
   - Output range: [0.000, 1.000]

6. Testing state management...
   ✓ State properly maintained
   ✓ Reset successful

============================================================
✓ All tests passed!
```

## 4. Test on Short Video Clip FIRST

**DO NOT run on your full video first!**

Create a 5-10 second test clip:
```bash
# Extract first 5 seconds of your video
ffmpeg -i your_video.mp4 -t 5 test_clip.mp4

# Test WITHOUT depth first (should work)
python scripts/demo_depth_matting.py \
    test_clip.mp4 \
    models/modnet.onnx \
    test_output_no_depth.mp4

# If that works, try WITH depth
python scripts/demo_depth_matting.py \
    test_clip.mp4 \
    models/modnet.onnx \
    test_output_with_depth.mp4 \
    --enable-depth \
    --show-depth
```

## 5. Expected Issues and Solutions

### Issue: "ModuleNotFoundError: No module named 'tqdm'"
**Solution**: `pip install tqdm`

### Issue: "ONNX model not found"
**Solution**: Download model first: `./scripts/download_models.sh`

### Issue: "Failed to load MiDaS from PyTorch hub"
**Solution**:
- Check internet connection
- Or download MiDaS ONNX model manually
- Or disable depth: remove `--enable-depth` flag

### Issue: Very slow processing
**Solution**:
- Use GPU: add `--providers CUDAExecutionProvider`
- Reduce video resolution
- Disable depth for speed

### Issue: Out of memory
**Solution**:
- Close other applications
- Process shorter clips
- Disable depth features

### Issue: Poor matting quality
**Solution**:
- Depth might not help your specific video
- Try adjusting `--depth-weight` (0.1 to 0.5)
- Try without depth first
- The matting model quality matters most

## 6. Quality Expectations

**Realistic expectations:**
- ✅ Standard EC-TSS should reduce flicker
- ✅ Depth visualization will show depth map
- ❓ Depth-aware refinement MAY improve matting (not guaranteed)
- ❓ Performance depends heavily on hardware
- ❌ Will NOT fix fundamentally bad matting from base model
- ❌ Will NOT work miracles on complex scenes

**What depth helps with:**
- Better foreground/background separation when depth is clear
- Handling occlusions in 3D scenes
- Reducing uncertainty in ambiguous regions

**What depth WON'T help with:**
- Bad initial mattes from the matting model
- Transparent objects (glass, hair)
- Very fast motion
- Poor lighting conditions

## 7. Debugging

If something goes wrong:

```bash
# Run with Python debugging
python -u scripts/demo_depth_matting.py test_clip.mp4 models/modnet.onnx output.mp4 2>&1 | tee debug.log

# Check the log for errors
cat debug.log
```

Common error patterns:
- `RuntimeWarning`: Depth not available (expected if no PyTorch)
- `FileNotFoundError`: Model or video not found
- `cv2.error`: Video codec or format issue
- `MemoryError`: Not enough RAM

## 8. Success Criteria

Before running on full video, verify:
- [ ] Integration test passes
- [ ] Test clip processes without errors
- [ ] Output video plays correctly
- [ ] Matting quality looks reasonable
- [ ] Processing speed is acceptable
- [ ] No memory issues

## Bottom Line

**The code SHOULD work but has NEVER been tested on real data.**

Start with:
1. Standard EC-TSS (no depth) on test clip
2. If that works, try depth on test clip
3. Only then try on full video

The depth-aware features are **experimental** and may or may not improve your specific use case.
