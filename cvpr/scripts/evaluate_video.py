#!/usr/bin/env python
"""Evaluate temporal metrics on video sequences."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.edge_utils import render_edge_gate_overlay, write_edge_gate_animation
from src.flow_cache import FlowCache
from src.flow_utils import compute_farneback_flow, compute_motion_edge_mask, compute_occlusion_mask
from src.matting_model import MattingModelConfig, create_matting_model
from src.manifest import EdgeArtifactManifest
from src.metrics import MetricsAccumulator, write_temporal_traces_csv
from src.sequence_filter import filter_items_by_sequence, load_sequence_patterns
from src.stabilizer import DEFAULT_OCCLUSION_THRESHOLD, TemporalStabilizer
from src.video_dataset import VideoMattingDataset


CSV_FIELDNAMES = [
    "sequence",
    "SAD",
    "Conn",
    "HF_Trimap",
    "MSE",
    "mIoU",
    "FCD",
    "FCD_std",
    "FCD_p95",
    "FCD_burst_ratio",
    "FCD_CI95",
    "HFTE",
    "HFTE_std",
    "HFTE_p95",
    "HFTE_burst_ratio",
    "FCD_Hair",
    "HFTE_Hair",
    "HES",
    "EMV",
    "EMV_Hair",
    "EdgeMemDeviation",
    "EdgeMemConfidence",
    "EdgeHFMean",
    "EdgeHFHairMean",
    "GateMean",
    "GateHairMean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate matting on video sequences")
    parser.add_argument("dataset", type=Path, help="Path to the video dataset root")
    parser.add_argument("model", type=Path, help="Path to the ONNX model")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet")
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime providers override")
    parser.add_argument("--output", type=Path, help="Optional directory to save predicted mattes")
    parser.add_argument("--results-csv", type=Path, help="Optional CSV file to append sequence metrics")
    parser.add_argument("--use-stabilizer", action="store_true", help="Enable EC-TSS stabilizer")
    parser.set_defaults(enable_histogram=True, enable_face_prior=True, enable_multiscale=True)
    parser.add_argument(
        "--disable-histogram",
        dest="enable_histogram",
        action="store_false",
        help="Disable histogram/CLAHE exposure normalization",
    )
    parser.add_argument(
        "--disable-face-prior",
        dest="enable_face_prior",
        action="store_false",
        help="Disable the Haar-cascade face prior that guides exposure matching",
    )
    parser.add_argument(
        "--disable-multiscale",
        dest="enable_multiscale",
        action="store_false",
        help="Disable Laplacian pyramid fusion (falls back to legacy single-scale blending)",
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
        help="Device for the learned fusion/uncertainty modules (default: cuda)",
    )
    parser.add_argument(
        "--learned-fusion-weights",
        type=Path,
        help="Optional path to learned fusion weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-uncertainty-weights",
        type=Path,
        help="Optional path to learned uncertainty head weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-fusion-uncertainty-weight",
        type=float,
        default=0.3,
        help="Scale applied to the learned uncertainty prior (default: 0.3)",
    )
    parser.add_argument(
        "--temporal-log-dir",
        type=Path,
        help="Optional directory to dump per-sequence FCD/HFTE (+ hairline) traces",
    )
    parser.add_argument(
        "--edge-gate-log-dir",
        type=Path,
        help="Optional directory to dump edge-gate overlays (requires --use-stabilizer)",
    )
    parser.add_argument(
        "--edge-gate-gif",
        action="store_true",
        help="Compress saved overlays into per-sequence GIFs (requires --edge-gate-log-dir)",
    )
    parser.add_argument(
        "--edge-gate-gif-fps",
        type=float,
        default=6.0,
        help="Playback FPS for the edge-gate GIFs (default: 6.0)",
    )
    parser.add_argument(
        "--edge-manifest-csv",
        type=Path,
        help="Optional path to record sequence-to-artifact mappings as CSV",
    )
    parser.add_argument(
        "--edge-manifest-html",
        type=Path,
        help="Optional path to record sequence-to-artifact mappings as HTML",
    )
    parser.add_argument(
        "--sequence",
        dest="sequences",
        action="append",
        help="Sequence name or glob to evaluate (can be provided multiple times)",
    )
    parser.add_argument(
        "--sequence-list",
        type=Path,
        help="Text file of sequence names/globs to evaluate (one per line)",
    )
    parser.add_argument("--input-width", type=int, help="Resize width fed to the model")
    parser.add_argument("--input-height", type=int, help="Resize height fed to the model")
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio for RVM (ignored for other backends)",
    )
    parser.add_argument(
        "--flow-cache-dir",
        type=Path,
        help=(
            "Optional directory used to cache Farnebäck flows / occlusion masks when the "
            "stabilizer is disabled. Reusing cached flows avoids recomputation for every "
            "baseline during large benchmarks."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = VideoMattingDataset.from_root(args.dataset)
    if args.enable_learned_fusion and not args.use_stabilizer:
        raise SystemExit("--enable-learned-fusion requires --use-stabilizer")
    if args.edge_gate_log_dir and not args.use_stabilizer:
        raise SystemExit("--edge-gate-log-dir requires --use-stabilizer")
    if args.edge_gate_gif and not args.edge_gate_log_dir:
        raise SystemExit("--edge-gate-gif requires --edge-gate-log-dir")
    patterns = load_sequence_patterns(args.sequences, args.sequence_list)
    if patterns:
        filtered, unmatched = filter_items_by_sequence(dataset.sequences, patterns, key=lambda seq: seq.name)
        if unmatched:
            print(
                f"Warning: no sequences matched patterns: {', '.join(unmatched)}",
                file=sys.stderr,
            )
        if not filtered:
            raise SystemExit("No sequences matched the requested filters.")
        dataset.sequences = filtered

    if (args.input_width is None) != (args.input_height is None):
        raise SystemExit("--input-width and --input-height must be provided together")

    input_size: Optional[tuple[int, int]] = None
    if args.input_width is not None and args.input_height is not None:
        input_size = (args.input_height, args.input_width)

    config = MattingModelConfig(
        model_path=args.model,
        providers=args.providers,
        input_size=input_size,
        downsample_ratio=args.downsample_ratio,
    )
    model = create_matting_model(args.backend, config)
    stabilizer: Optional[TemporalStabilizer] = None
    if args.use_stabilizer:
        stabilizer = TemporalStabilizer(
            enable_histogram=args.enable_histogram,
            enable_face_prior=args.enable_face_prior,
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
    csv_rows = []

    if args.temporal_log_dir:
        args.temporal_log_dir.mkdir(parents=True, exist_ok=True)
    if args.edge_gate_log_dir:
        args.edge_gate_log_dir.mkdir(parents=True, exist_ok=True)
    manifest = None
    if args.edge_manifest_csv or args.edge_manifest_html:
        manifest = EdgeArtifactManifest()

    flow_cache = FlowCache(args.flow_cache_dir) if args.flow_cache_dir else None

    for sequence in dataset:
        if stabilizer:
            stabilizer.reset()

        spatial_sums = {"sad": 0.0, "conn": 0.0, "hf_trimap": 0.0, "mse": 0.0, "miou": 0.0}
        frame_count = 0
        prev_output: Optional[np.ndarray] = None
        prev_gray: Optional[np.ndarray] = None
        sequence_dir = None
        gate_sequence_dir = None
        gate_overlay_paths: list[Path] = []
        if args.output:
            sequence_dir = args.output / sequence.name
            (sequence_dir / "images").mkdir(parents=True, exist_ok=True)
        if args.edge_gate_log_dir:
            gate_sequence_dir = args.edge_gate_log_dir / sequence.name
            gate_sequence_dir.mkdir(parents=True, exist_ok=True)
        gif_path: Optional[Path] = None
        temporal_csv_path: Optional[Path] = None

        for frame_idx, sample in enumerate(tqdm(sequence.iter_frames(), desc=sequence.name, unit="frame")):
            matte = model.predict(sample.image)
            flow = None
            occlusion = None
            motion = None

            if stabilizer:
                stabilized = stabilizer.stabilize(sample.image, matte)
                flow = stabilizer.state.last_flow_forward
                occlusion = stabilizer.state.last_occlusion
                motion = stabilizer.state.last_motion_gating
                if gate_sequence_dir:
                    edge_gate = stabilizer.state.last_edge_gate
                    if edge_gate is not None:
                        overlay = render_edge_gate_overlay(sample.image, edge_gate)
                        overlay_path = gate_sequence_dir / f"{frame_idx:05d}.png"
                        cv2.imwrite(str(overlay_path), overlay)
                        if args.edge_gate_gif:
                            gate_overlay_paths.append(overlay_path)
            else:
                stabilized = matte
                current_gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    cache_hit = False
                    if flow_cache is not None:
                        cached = flow_cache.load(sequence.name, frame_idx - 1, frame_idx)
                        if cached is not None:
                            flow, occlusion, motion = cached
                            cache_hit = True
                    if not cache_hit:
                        flow = compute_farneback_flow(prev_gray, current_gray)
                        flow_backward = compute_farneback_flow(current_gray, prev_gray)
                        occlusion = compute_occlusion_mask(
                            flow,
                            flow_backward,
                            threshold=DEFAULT_OCCLUSION_THRESHOLD,
                        )
                        motion = compute_motion_edge_mask(flow, current_gray)
                        if flow_cache is not None:
                            flow_cache.save(sequence.name, frame_idx - 1, frame_idx, flow, occlusion, motion)
                prev_gray = current_gray

            frame_metrics = metrics.update(stabilized, sample.alpha)
            spatial_sums["sad"] += frame_metrics.sad
            spatial_sums["conn"] += frame_metrics.conn
            spatial_sums["hf_trimap"] += frame_metrics.hf_trimap
            spatial_sums["mse"] += frame_metrics.mse
            spatial_sums["miou"] += frame_metrics.miou
            frame_count += 1

            if (
                prev_output is not None
                and flow is not None
            ):
                metrics.update_temporal(
                    sequence_id=sequence.name,
                    pred=stabilized,
                    prev_pred=prev_output,
                    flow_forward=flow,
                    occlusion=occlusion,
                    motion_mask=motion,
                    target=sample.alpha,
                    image=sample.image,
                    frame_index=frame_idx,
                    edge_gate=stabilizer.state.last_edge_gate if stabilizer else None,
                    hf_energy_map=(
                        stabilizer.state.last_hf_energy_map
                        if stabilizer and stabilizer.state.last_hf_energy_valid
                        else None
                    ),
                    edge_tether_mean=(
                        stabilizer.state.last_edge_tether_mean if stabilizer else None
                    ),
                    edge_tether_abs=(
                        stabilizer.state.last_edge_tether_abs if stabilizer else None
                    ),
                    edge_spectral_energy=(
                        stabilizer.state.last_spectral_energy if stabilizer else None
                    ),
                    edge_spectral_suppression=(
                        stabilizer.state.last_spectral_suppression if stabilizer else None
                    ),
                    exposure_delta=(
                        stabilizer.state.last_exposure_delta_mean if stabilizer else None
                    ),
                    exposure_delta_face=(
                        stabilizer.state.last_exposure_delta_face if stabilizer else None
                    ),
                    exposure_gain=(
                        stabilizer.state.last_exposure_gain_mean if stabilizer else None
                    ),
                    exposure_gain_face=(
                        stabilizer.state.last_exposure_gain_face if stabilizer else None
                    ),
                    face_mask_ratio=(
                        stabilizer.state.last_face_mask_ratio if stabilizer else None
                    ),
                    exposure_drift_pre=(
                        stabilizer.state.last_exposure_drift_pre if stabilizer else None
                    ),
                    exposure_drift_post=(
                        stabilizer.state.last_exposure_drift_post if stabilizer else None
                    ),
                    controller_stress=(
                        stabilizer.state.last_temporal_edge_stress if stabilizer else None
                    ),
                    controller_stress_fcd=(
                        stabilizer.state.last_stress_fcd if stabilizer else None
                    ),
                    controller_stress_hf=(
                        stabilizer.state.last_stress_hf if stabilizer else None
                    ),
                    controller_stress_gate=(
                        stabilizer.state.last_stress_gate if stabilizer else None
                    ),
                    controller_edge_tether_gain=(
                        stabilizer.state.last_edge_tether_gain_applied if stabilizer else None
                    ),
                    controller_spectral_blend_gain=(
                        stabilizer.state.last_spectral_blend_gain_applied if stabilizer else None
                    ),
                )

            if sequence_dir is not None:
                matte_uint8 = (stabilized * 255).astype(np.uint8)
                output_path = sequence_dir / "images" / f"{frame_idx:05d}.png"
                cv2.imwrite(str(output_path), matte_uint8)

            prev_output = stabilized

        if args.edge_gate_gif and gate_overlay_paths:
            if gate_sequence_dir is None:
                raise RuntimeError("edge gate overlays missing sequence directory")
            gif_path = gate_sequence_dir / "edge_gate.gif"
            gif_path = write_edge_gate_animation(
                gate_overlay_paths,
                gif_path,
                fps=args.edge_gate_gif_fps,
            )

        seq_metrics = metrics.finalize_sequence(sequence.name)
        if frame_count:
            seq_spatial = {
                "sequence": sequence.name,
                "SAD": spatial_sums["sad"] / frame_count,
                "Conn": spatial_sums["conn"] / frame_count,
                "HF_Trimap": spatial_sums["hf_trimap"] / frame_count,
                "MSE": spatial_sums["mse"] / frame_count,
                "mIoU": spatial_sums["miou"] / frame_count,
            }
        else:
            seq_spatial = {
                "sequence": sequence.name,
                "SAD": float("nan"),
                "Conn": float("nan"),
                "HF_Trimap": float("nan"),
                "MSE": float("nan"),
                "mIoU": float("nan"),
            }

        seq_metrics = {**seq_spatial, **seq_metrics}

        if args.temporal_log_dir:
            traces = metrics.temporal_traces(sequence.name)
            trace_csv = args.temporal_log_dir / sequence.name / "temporal_metrics.csv"
            write_temporal_traces_csv(trace_csv, traces)
            temporal_csv_path = trace_csv

        print(
            f"{sequence.name}: "
            f"FCD={seq_metrics['FCD']:.6f}, "
            f"HFTE={seq_metrics['HFTE']:.6f}, "
            f"FCD_Hair={seq_metrics['FCD_Hair']:.6f}, "
            f"HFTE_Hair={seq_metrics['HFTE_Hair']:.6f}, "
            f"HES={seq_metrics['HES']:.6f}"
        )
        csv_rows.append(seq_metrics)
        if manifest is not None:
            manifest.add_record(
                sequence=sequence.name,
                group=args.backend,
                temporal_csv=temporal_csv_path,
                edge_gate_dir=gate_sequence_dir,
                edge_gate_gif=gif_path,
            )

    summary = metrics.compute()
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")

    if args.results_csv and csv_rows:
        write_header = not args.results_csv.exists()
        with args.results_csv.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            if write_header:
                writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)
    if manifest is not None:
        if args.edge_manifest_csv:
            manifest.write_csv(args.edge_manifest_csv)
        if args.edge_manifest_html:
            manifest.write_html(args.edge_manifest_html)


if __name__ == "__main__":
    main()
