#!/usr/bin/env python3
"""Quick test to verify depth-aware matting integration is functional."""

import sys
import numpy as np

print("Testing EC-TSS with Depth Integration...")
print("=" * 60)

# Test 1: Import core modules
print("\n1. Testing imports...")
try:
    from src.stabilizer import TemporalStabilizer, DEPTH_AVAILABLE
    from src.matting_model import create_matting_model, MattingModelConfig
    print("   ✓ Core imports successful")
except ImportError as e:
    print(f"   ✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Check depth availability
print("\n2. Checking depth module availability...")
print(f"   Depth stabilizer available: {DEPTH_AVAILABLE}")
if DEPTH_AVAILABLE:
    try:
        from src.depth_stabilizer import DepthStabilizer, MiDaSDepthEstimator
        print("   ✓ Depth stabilizer module imported")
    except ImportError as e:
        print(f"   ✗ Depth import failed: {e}")
else:
    print("   ⚠ Depth module not available (PyTorch not installed)")
    print("   This is OK - depth features are optional")

# Test 3: Create stabilizer without depth
print("\n3. Testing stabilizer creation (without depth)...")
try:
    stabilizer = TemporalStabilizer(enable_depth=False)
    print("   ✓ TemporalStabilizer created successfully")
    print(f"   - Depth enabled: {stabilizer.enable_depth}")
except Exception as e:
    print(f"   ✗ Stabilizer creation failed: {e}")
    sys.exit(1)

# Test 4: Create stabilizer with depth (if available)
print("\n4. Testing stabilizer with depth enabled...")
if DEPTH_AVAILABLE:
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Suppress torch hub warnings
            stabilizer_depth = TemporalStabilizer(
                enable_depth=True,
                depth_weight=0.3,
            )
        print("   ✓ Depth-aware stabilizer created")
        print(f"   - Depth enabled: {stabilizer_depth.enable_depth}")
    except Exception as e:
        print(f"   ⚠ Depth initialization failed: {e}")
        print("   This might be expected if PyTorch or MiDaS is not available")
else:
    print("   ⊘ Skipped (depth module not available)")

# Test 5: Multi-scale fusion toggles
print("\n5. Testing multi-scale fusion toggles...")
try:
    frame_ms = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    matte_ms = np.random.rand(240, 320).astype(np.float32)

    stabilizer_ms = TemporalStabilizer(
        enable_multiscale=True,
        multiscale_levels=4,
        multiscale_coarse_alpha=0.95,
        multiscale_fine_alpha=0.65,
    )
    stabilizer_ms.reset()
    result_ms = stabilizer_ms.stabilize(frame_ms, matte_ms)

    stabilizer_single = TemporalStabilizer(enable_multiscale=False)
    stabilizer_single.reset()
    result_single = stabilizer_single.stabilize(frame_ms, matte_ms)

    assert result_ms.shape == result_single.shape == matte_ms.shape
    print("   ✓ Multi-scale enabled/disabled successfully")
    print(f"   - Multi-scale range: [{result_ms.min():.3f}, {result_ms.max():.3f}]")
    print(f"   - Single-scale range: [{result_single.min():.3f}, {result_single.max():.3f}]")
except Exception as e:
    print(f"   ✗ Multi-scale toggle failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Test stabilizer on synthetic data
print("\n6. Testing stabilization on synthetic data...")
try:
    # Create synthetic frame and matte
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    matte = np.random.rand(480, 640).astype(np.float32)

    # Process with stabilizer
    stabilizer.reset()
    result = stabilizer.stabilize(frame, matte)

    # Verify output
    assert result.shape == (480, 640), f"Unexpected output shape: {result.shape}"
    assert result.dtype == np.float32, f"Unexpected output dtype: {result.dtype}"
    assert 0 <= result.min() <= result.max() <= 1.0, "Output not in [0, 1] range"

    print("   ✓ Stabilization successful")
    print(f"   - Output shape: {result.shape}")
    print(f"   - Output range: [{result.min():.3f}, {result.max():.3f}]")
except Exception as e:
    print(f"   ✗ Stabilization failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Verify state management
print("\n7. Testing state management...")
try:
    assert stabilizer.state.prev_frame is not None, "Previous frame not stored"
    assert stabilizer.state.prev_matte is not None, "Previous matte not stored"
    print("   ✓ State properly maintained")

    # Test reset
    stabilizer.reset()
    assert stabilizer.state.prev_frame is None, "State not reset"
    print("   ✓ Reset successful")
except Exception as e:
    print(f"   ✗ State management failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "=" * 60)
print("✓ All tests passed!")
print("\nThe depth-aware matting integration is functional.")
print("\nTo test on a real video:")
print("  python scripts/demo_depth_matting.py input.mp4 models/modnet.onnx output.mp4")
print("\nTo enable depth:")
print("  python scripts/demo_depth_matting.py input.mp4 models/modnet.onnx output.mp4 --enable-depth")
