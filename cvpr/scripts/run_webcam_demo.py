#!/usr/bin/env python
"""Webcam demo that runs matting and stabilization in real-time."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.matting_model import MattingModelConfig, create_matting_model
from src.stabilizer import TemporalStabilizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ONNX matting webcam demo.")
    parser.add_argument("model", type=Path, help="Path to the ONNX model file")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime providers override")
    parser.add_argument("--no-stabilizer", action="store_true", help="Disable temporal stabilization")
    parser.set_defaults(enable_multiscale=True)
    parser.add_argument(
        "--disable-multiscale",
        dest="enable_multiscale",
        action="store_false",
        help="Disable Laplacian multi-scale fusion (falls back to single-scale blending)",
    )
    parser.add_argument(
        "--multiscale-levels",
        type=int,
        default=3,
        help="Number of pyramid levels used for multi-scale fusion (default: 3)",
    )
    parser.add_argument(
        "--multiscale-coarse-alpha",
        type=float,
        default=0.90,
        help="Fusion weight at the coarsest pyramid level (default: 0.90)",
    )
    parser.add_argument(
        "--multiscale-fine-alpha",
        type=float,
        default=0.70,
        help="Fusion weight at the finest pyramid level (default: 0.70)",
    )
    parser.add_argument(
        "--enable-learned-fusion",
        action="store_true",
        help="Enable the learned adaptive fusion module (requires PyTorch)",
    )
    parser.add_argument(
        "--learned-fusion-device",
        default="cuda",
        help="Device for learned fusion/uncertainty modules (default: cuda)",
    )
    parser.add_argument(
        "--learned-fusion-weights",
        type=Path,
        help="Optional path to learned fusion weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-uncertainty-weights",
        type=Path,
        help="Optional path to learned uncertainty weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-fusion-uncertainty-weight",
        type=float,
        default=0.3,
        help="Scale applied to learned uncertainty priors (default: 0.3)",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio used by RVM (ignored for other backends)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.enable_learned_fusion and args.no_stabilizer:
        raise SystemExit("--enable-learned-fusion requires the stabilizer (omit --no-stabilizer)")

    config = MattingModelConfig(
        model_path=args.model,
        input_size=(args.height, args.width),
        providers=args.providers,
        downsample_ratio=args.downsample_ratio,
    )
    model = create_matting_model(args.backend, config)
    stabilizer = None
    if not args.no_stabilizer:
        stabilizer = TemporalStabilizer(
            enable_multiscale=args.enable_multiscale,
            multiscale_levels=args.multiscale_levels,
            multiscale_coarse_alpha=args.multiscale_coarse_alpha,
            multiscale_fine_alpha=args.multiscale_fine_alpha,
            enable_learned_fusion=args.enable_learned_fusion,
            learned_fusion_device=args.learned_fusion_device,
            learned_fusion_weights=args.learned_fusion_weights,
            learned_uncertainty_weights=args.learned_uncertainty_weights,
            learned_fusion_uncertainty_weight=args.learned_fusion_uncertainty_weight,
        )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open the default webcam")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            matte = np.clip(model.predict(frame), 0.0, 1.0)
            if stabilizer is not None:
                matte = stabilizer.stabilize(frame, matte)

            matte = np.clip(matte, 0.0, 1.0)
            matte_vis = (matte * 255).astype(np.uint8)
            matte_vis = cv2.applyColorMap(matte_vis, cv2.COLORMAP_TURBO)
            overlay = (
                frame.astype(np.float32) * matte[..., None]
                + 255.0 * (1.0 - matte[..., None])
            ).astype(np.uint8)

            combined = np.hstack([frame, overlay, matte_vis])
            cv2.imshow("Matting", combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
