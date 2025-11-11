#!/usr/bin/env python3
"""Simple demo script for depth-aware 3D matting on a video file.

This script demonstrates how to use the EC-TSS temporal stabilizer with
integrated depth estimation for improved 3D object handling.

Usage:
    # Without depth (standard EC-TSS)
    python scripts/demo_depth_matting.py input_video.mp4 models/modnet.onnx output_video.mp4

    # With depth-aware 3D matting
    python scripts/demo_depth_matting.py input_video.mp4 models/modnet.onnx output_video.mp4 --enable-depth

    # With depth visualization side-by-side
    python scripts/demo_depth_matting.py input_video.mp4 models/modnet.onnx output_video.mp4 --enable-depth --show-depth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matting_model import MattingModelConfig, create_matting_model
from src.stabilizer import TemporalStabilizer
from src.utils import detect_gpu_availability


def clean_alpha_matte(alpha: np.ndarray,
                      apply_bilateral: bool = True,
                      apply_morphology: bool = True,
                      soft_threshold: float = 0.05) -> np.ndarray:
    """Clean alpha matte to reduce background noise.

    Args:
        alpha: Alpha matte in [0, 1]
        apply_bilateral: Apply bilateral filtering for edge-preserving smoothing
        apply_morphology: Apply morphological operations to clean up edges
        soft_threshold: Threshold for pushing near-0 and near-1 values (0-0.5)

    Returns:
        Cleaned alpha matte in [0, 1]
    """
    alpha_clean = alpha.copy()

    # 1. Bilateral filter - smooth while preserving edges
    if apply_bilateral:
        alpha_uint8 = (alpha_clean * 255).astype(np.uint8)
        alpha_filtered = cv2.bilateralFilter(alpha_uint8, d=5, sigmaColor=10, sigmaSpace=10)
        alpha_clean = alpha_filtered.astype(np.float32) / 255.0

    # 2. Soft thresholding - push values near 0 and 1 to exactly 0 and 1
    if soft_threshold > 0:
        # Push low values to 0
        alpha_clean[alpha_clean < soft_threshold] = 0.0
        # Push high values to 1
        alpha_clean[alpha_clean > (1.0 - soft_threshold)] = 1.0

    # 3. Morphological operations - clean up small artifacts
    if apply_morphology:
        alpha_uint8 = (alpha_clean * 255).astype(np.uint8)

        # Close operation - fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        alpha_uint8 = cv2.morphologyEx(alpha_uint8, cv2.MORPH_CLOSE, kernel)

        # Open operation - remove small noise
        alpha_uint8 = cv2.morphologyEx(alpha_uint8, cv2.MORPH_OPEN, kernel)

        alpha_clean = alpha_uint8.astype(np.float32) / 255.0

    return np.clip(alpha_clean, 0.0, 1.0)


def create_composite(frame: np.ndarray,
                    alpha: np.ndarray,
                    background_color=(0, 255, 0),
                    clean_matte: bool = False) -> np.ndarray:
    """Create a composited image with the matte over a background color.

    Args:
        frame: Original BGR frame
        alpha: Alpha matte in [0, 1]
        background_color: BGR background color (default: green)
        clean_matte: Apply cleaning to reduce background noise

    Returns:
        Composited BGR image
    """
    if alpha.ndim == 2:
        alpha = alpha[:, :, np.newaxis]

    # Clean the alpha matte if requested
    if clean_matte:
        alpha = clean_alpha_matte(alpha.squeeze())
        if alpha.ndim == 2:
            alpha = alpha[:, :, np.newaxis]

    # Create background
    background = np.full_like(frame, background_color, dtype=np.uint8)

    # Composite: fg * alpha + bg * (1 - alpha)
    composite = (frame * alpha + background * (1 - alpha)).astype(np.uint8)

    return composite


def process_video(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    backend: str = "modnet",
    enable_depth: bool = False,
    show_depth: bool = False,
    depth_weight: float = 0.3,
    providers: list = None,
    clean_matte: bool = False,
    enable_learned_fusion: bool = False,
    learned_fusion_weights: Optional[Path] = None,
    learned_uncertainty_weights: Optional[Path] = None,
    learned_fusion_device: str = "cuda",
    learned_fusion_uncertainty_weight: float = 0.3,
) -> None:
    """Process a video with depth-aware matting.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        model_path: Path to matting ONNX model
        backend: Matting model backend ("modnet" or "rvm")
        enable_depth: Enable depth-aware 3D matting
        show_depth: Show depth map alongside output
        depth_weight: Weight for depth-based refinement
        providers: ONNX Runtime execution providers
        clean_matte: Apply cleaning to reduce background noise
        enable_learned_fusion: Enable learned temporal fusion (requires PyTorch)
        learned_fusion_weights: Optional path to learned fusion weights (.pt/.pth)
        learned_uncertainty_weights: Optional path to learned uncertainty weights (.pt/.pth)
        learned_fusion_device: Device string for learned modules (default: "cuda")
        learned_fusion_uncertainty_weight: Scale applied to learned uncertainty priors
    """
    if providers is None:
        providers = detect_gpu_availability()

    # Load matting model
    print(f"Loading matting model from {model_path}...")
    print(f"Using providers: {', '.join(providers)}")
    config = MattingModelConfig(model_path=model_path, providers=providers, input_size=(512, 512))
    model = create_matting_model(backend, config)

    # Create stabilizer with optimized parameters for motion handling
    print("Initializing temporal stabilizer...")
    if enable_depth:
        print("  ✓ Depth-aware 3D matting ENABLED")
        print(f"  ✓ Depth weight: {depth_weight}")
    if clean_matte:
        print("  ✓ Matte cleaning ENABLED (reduces background noise)")
    if enable_learned_fusion:
        print("  ✓ Learned fusion ENABLED (PyTorch dependency)")

    print("  ✓ Optimized parameters for motion handling:")
    print("    - Multi-scale temporal fusion (novel research contribution)")
    print("    - Increased temporal fusion (fusion_alpha: 0.85)")
    print("    - Higher optical flow quality (flow_iterations: 5)")
    print("    - Reduced motion gating (allows smoothing during motion)")
    print("    - Stricter occlusion detection (threshold: 1.0)")

    stabilizer = TemporalStabilizer(
        # Multi-scale fusion - Novel research contribution
        enable_multiscale=True,  # NEW: pyramid-based fusion
        multiscale_levels=3,  # 3 pyramid levels
        multiscale_coarse_alpha=0.90,  # Aggressive fusion at coarse scales
        multiscale_fine_alpha=0.70,  # Preserve detail at fine scales

        # Temporal fusion - increase to rely more on previous frames
        fusion_alpha=0.85,  # Up from 0.7 - stronger temporal smoothing
        ema_strength=0.90,  # Up from 0.85 - more aggressive smoothing in static regions

        # Optical flow quality - increase for better motion tracking
        flow_iterations=5,  # Up from 3 - more accurate flow
        flow_levels=4,  # Up from 3 - better multi-scale tracking

        # Motion handling - reduce gating to maintain smoothing during motion
        motion_gate_strength=0.4,  # Down from 0.75 - less reduction during motion

        # Occlusion detection - stricter to catch more problematic regions
        occlusion_threshold=1.0,  # Down from 1.5 - detect more occlusions

        # Confidence and refinement
        confidence_sigma=15.0,  # Up from 10.0 - wider confidence window

        # Depth parameters (if enabled)
        enable_depth=enable_depth,
        depth_weight=depth_weight,

        # Learned fusion parameters
        enable_learned_fusion=enable_learned_fusion,
        learned_fusion_device=learned_fusion_device,
        learned_fusion_weights=learned_fusion_weights,
        learned_uncertainty_weights=learned_uncertainty_weights,
        learned_fusion_uncertainty_weight=learned_fusion_uncertainty_weight,
    )

    # Open input video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nInput video: {width}x{height} @ {fps} FPS, {total_frames} frames")

    # Setup output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    if show_depth and enable_depth:
        # Side-by-side: composite + depth visualization
        out_width = width * 2
        print(f"Output: side-by-side composite + depth ({out_width}x{height})")
    else:
        out_width = width
        print(f"Output: composite only ({out_width}x{height})")

    out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, height))

    # Process frames
    print("\nProcessing video...")
    frame_count = 0
    with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run matting
            matte = model.predict(frame)

            # Apply temporal stabilization (with optional depth)
            matte_stable = stabilizer.stabilize(frame, matte)

            # Create composite
            composite = create_composite(frame, matte_stable, clean_matte=clean_matte)

            # Add depth visualization if requested
            if show_depth and enable_depth and hasattr(stabilizer.state, 'last_depth'):
                depth = stabilizer.state.last_depth
                if depth is not None:
                    # Convert depth to colormap
                    depth_vis = (depth * 255).astype(np.uint8)
                    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

                    # Resize to match frame height if needed
                    if depth_color.shape[:2] != (height, width):
                        depth_color = cv2.resize(depth_color, (width, height))

                    # Side-by-side
                    output_frame = np.hstack([composite, depth_color])
                else:
                    # No depth available, just duplicate composite
                    output_frame = np.hstack([composite, composite])
            else:
                output_frame = composite

            # Write frame
            out.write(output_frame)
            frame_count += 1
            pbar.update(1)

    # Cleanup
    cap.release()
    out.release()

    print(f"\n✓ Processed {frame_count} frames")
    print(f"✓ Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Demo: Depth-aware 3D matting on video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard EC-TSS (no depth)
  python scripts/demo_depth_matting.py video.mp4 models/modnet.onnx output.mp4

  # With depth-aware 3D matting
  python scripts/demo_depth_matting.py video.mp4 models/modnet.onnx output.mp4 --enable-depth

  # With depth visualization
  python scripts/demo_depth_matting.py video.mp4 models/modnet.onnx output.mp4 \\
      --enable-depth --show-depth --depth-weight 0.4
        """
    )
    parser.add_argument("input_video", type=Path, help="Path to input video file")
    parser.add_argument("model_path", type=Path, help="Path to matting ONNX model")
    parser.add_argument("output_video", type=Path, help="Path to output video file")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet",
                        help="Matting model backend (default: modnet)")
    parser.add_argument("--enable-depth", action="store_true",
                        help="Enable depth-aware 3D matting")
    parser.add_argument("--show-depth", action="store_true",
                        help="Show depth map visualization side-by-side")
    parser.add_argument("--depth-weight", type=float, default=0.3,
                        help="Weight for depth-based refinement (default: 0.3)")
    parser.add_argument("--clean-matte", action="store_true",
                        help="Apply matte cleaning to reduce background noise")
    parser.add_argument("--providers", nargs="+", default=None,
                        help="ONNX Runtime execution providers (auto-detected if not specified)")
    parser.add_argument("--enable-learned-fusion", action="store_true",
                        help="Enable learned adaptive fusion (requires PyTorch)")
    parser.add_argument("--learned-fusion-device", default="cuda",
                        help="Device identifier for learned fusion modules (default: cuda)")
    parser.add_argument("--learned-fusion-weights", type=Path,
                        help="Optional path to learned fusion weights (.pt/.pth)")
    parser.add_argument("--learned-uncertainty-weights", type=Path,
                        help="Optional path to learned uncertainty weights (.pt/.pth)")
    parser.add_argument("--learned-fusion-uncertainty-weight", type=float, default=0.3,
                        help="Scale applied to learned uncertainty priors (default: 0.3)")

    args = parser.parse_args()

    # Validate inputs
    if not args.input_video.exists():
        print(f"Error: Input video not found: {args.input_video}")
        sys.exit(1)

    if not args.model_path.exists():
        print(f"Error: Model file not found: {args.model_path}")
        sys.exit(1)

    # Create output directory if needed
    args.output_video.parent.mkdir(parents=True, exist_ok=True)

    # Process video
    try:
        process_video(
            input_path=args.input_video,
            output_path=args.output_video,
            model_path=args.model_path,
            backend=args.backend,
            enable_depth=args.enable_depth,
            show_depth=args.show_depth,
            depth_weight=args.depth_weight,
            providers=args.providers,
            clean_matte=args.clean_matte,
            enable_learned_fusion=args.enable_learned_fusion,
            learned_fusion_weights=args.learned_fusion_weights,
            learned_uncertainty_weights=args.learned_uncertainty_weights,
            learned_fusion_device=args.learned_fusion_device,
            learned_fusion_uncertainty_weight=args.learned_fusion_uncertainty_weight,
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
