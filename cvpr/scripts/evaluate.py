#!/usr/bin/env python
"""Evaluate matting model predictions on a dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.dataset import MattingDataset
from src.matting_model import MattingModelConfig, create_matting_model
from src.metrics import MetricsAccumulator
from src.stabilizer import TemporalStabilizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ONNX matting model")
    parser.add_argument("dataset", type=Path, help="Path to the dataset root")
    parser.add_argument("model", type=Path, help="Path to the ONNX model")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet")
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime providers override")
    parser.add_argument("--output", type=Path, help="Optional directory to save alpha mattes")
    parser.add_argument("--use-stabilizer", action="store_true", help="Enable temporal stabilization")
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
        help="Fusion weight at coarsest pyramid level (default: 0.90)",
    )
    parser.add_argument(
        "--multiscale-fine-alpha",
        type=float,
        default=0.70,
        help="Fusion weight at finest pyramid level (default: 0.70)",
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
        help="Scale applied to the learned uncertainty prior (default: 0.3)",
    )
    parser.add_argument("--input-width", type=int, help="Resize width fed to the model")
    parser.add_argument("--input-height", type=int, help="Resize height fed to the model")
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio fed to RVM (ignored for other backends)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset = MattingDataset.from_root(args.dataset)
    if args.enable_learned_fusion and not args.use_stabilizer:
        raise SystemExit("--enable-learned-fusion requires --use-stabilizer")
    if (args.input_width is None) != (args.input_height is None):
        raise SystemExit("--input-width and --input-height must be provided together")

    input_size = None
    if args.input_width is not None and args.input_height is not None:
        input_size = (args.input_height, args.input_width)

    config = MattingModelConfig(
        model_path=args.model,
        providers=args.providers,
        input_size=input_size,
        downsample_ratio=args.downsample_ratio,
    )
    model = create_matting_model(args.backend, config)
    stabilizer = None
    if args.use_stabilizer:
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

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)

    metrics = MetricsAccumulator()

    for sample in tqdm(dataset, desc="Evaluating", unit="img"):
        matte = model.predict(sample.image)
        if stabilizer is not None:
            matte = stabilizer.stabilize(sample.image, matte)
        matte_uint8 = (matte * 255).astype(np.uint8)
        metrics.update(matte, sample.alpha)

        if args.output:
            relative = sample.image_path.relative_to(dataset.image_root)
            output_path = args.output / relative.with_suffix(".png")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), matte_uint8)

    summary = metrics.compute()
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
