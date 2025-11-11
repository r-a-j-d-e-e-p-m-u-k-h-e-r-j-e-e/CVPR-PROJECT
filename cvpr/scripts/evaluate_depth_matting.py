#!/usr/bin/env python3
"""Evaluate EC-TSS with optional depth-aware refinement on video datasets."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.edge_utils import render_edge_gate_overlay, write_edge_gate_animation
from src.flow_utils import (
    compute_farneback_flow,
    compute_motion_edge_mask,
    compute_occlusion_mask,
    warp_flow_field,
)
from src.matting_model import MattingModelConfig, create_matting_model
from src.manifest import EdgeArtifactManifest
from src.metrics import MetricsAccumulator, write_temporal_traces_csv
from src.sequence_filter import filter_items_by_sequence, load_sequence_patterns
from src.stabilizer import DEFAULT_OCCLUSION_THRESHOLD, TemporalStabilizer
from src.video_dataset import VideoMattingDataset


def compute_depth_consistency_metric(
    depth_frames: List[np.ndarray],
    flows: List[np.ndarray],
) -> float:
    """Flow-compensated temporal consistency for depth maps."""
    if len(depth_frames) < 2 or len(flows) < 1:
        return float("nan")

    errors: List[float] = []
    for idx in range(len(depth_frames) - 1):
        current_depth = depth_frames[idx]
        next_depth = depth_frames[idx + 1]
        flow = flows[min(idx, len(flows) - 1)]

        warped = warp_flow_field(current_depth, flow)
        errors.append(float(np.mean(np.abs(warped - next_depth))))

    return float(np.mean(errors)) if errors else float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EC-TSS with optional depth-aware refinement.")
    parser.add_argument("dataset", type=Path, help="Path to the video dataset root")
    parser.add_argument("model", type=Path, help="Path to the ONNX model")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet")
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime providers override")
    parser.add_argument("--output", type=Path, help="Optional directory to save predicted mattes")
    parser.add_argument("--results-csv", type=Path, help="Optional CSV file to append sequence metrics")
    parser.add_argument("--input-width", type=int, help="Resize width fed to the model")
    parser.add_argument("--input-height", type=int, help="Resize height fed to the model")
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio for RVM (ignored for other backends)",
    )
    parser.add_argument("--enable-depth", action="store_true", help="Enable depth-aware refinement")
    parser.add_argument("--depth-model", type=Path, help="Optional MiDaS ONNX model path")
    parser.add_argument("--depth-weight", type=float, default=0.3, help="Depth-guided refinement weight")
    parser.add_argument("--save-depth", action="store_true", help="Save per-frame depth visualizations")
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
        help="Disable Laplacian multi-scale fusion (reverts to single-scale blending)",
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
        help="Optional path to learned uncertainty head weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-fusion-uncertainty-weight",
        type=float,
        default=0.3,
        help="Scale applied to learned uncertainty priors (default: 0.3)",
    )
    parser.add_argument(
        "--temporal-log-dir",
        type=Path,
        help="Optional directory to dump per-sequence FCD/HFTE (+ hairline) traces",
    )
    parser.add_argument(
        "--edge-gate-log-dir",
        type=Path,
        help="Optional directory to dump edge-gate overlays (requires EC-TSS stabilizer)",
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
    parser.add_argument(
        "--edge-manifest-csv",
        type=Path,
        help="Optional path to record qualitative artifact locations as CSV",
    )
    parser.add_argument(
        "--edge-manifest-html",
        type=Path,
        help="Optional HTML index of temporal CSVs and overlays",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = VideoMattingDataset.from_root(args.dataset)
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
    stabilizer = TemporalStabilizer(
        enable_depth=args.enable_depth,
        depth_model_path=args.depth_model,
        depth_weight=args.depth_weight,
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
    csv_rows: List[dict] = []

    if args.temporal_log_dir:
        args.temporal_log_dir.mkdir(parents=True, exist_ok=True)
    if args.edge_gate_log_dir:
        args.edge_gate_log_dir.mkdir(parents=True, exist_ok=True)
    manifest = None
    if args.edge_manifest_csv or args.edge_manifest_html:
        manifest = EdgeArtifactManifest()

    for sequence in dataset:
        stabilizer.reset()
        prev_output: Optional[np.ndarray] = None
        prev_gray: Optional[np.ndarray] = None
        depth_frames: List[np.ndarray] = []
        flow_history: List[np.ndarray] = []

        sequence_dir = None
        depth_dir = None
        gate_sequence_dir = None
        gate_overlay_paths: List[Path] = []
        if args.output:
            sequence_dir = args.output / sequence.name / "images"
            sequence_dir.mkdir(parents=True, exist_ok=True)
            if args.save_depth and args.enable_depth:
                depth_dir = args.output / sequence.name / "depth"
                depth_dir.mkdir(parents=True, exist_ok=True)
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

            if stabilizer is not None:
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
                if args.enable_depth and stabilizer.state.last_depth is not None:
                    depth_map = stabilizer.state.last_depth.copy()
                    depth_frames.append(depth_map)
                    if depth_dir is not None:
                        depth_vis = (depth_map * 255.0).astype(np.uint8)
                        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
                        cv2.imwrite(str(depth_dir / f"{frame_idx:05d}.png"), depth_vis)
            else:
                stabilized = matte
                current_gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flow = compute_farneback_flow(prev_gray, current_gray)
                    flow_backward = compute_farneback_flow(current_gray, prev_gray)
                    occlusion = compute_occlusion_mask(
                        flow,
                        flow_backward,
                        threshold=DEFAULT_OCCLUSION_THRESHOLD,
                    )
                    motion = compute_motion_edge_mask(flow, current_gray)
                prev_gray = current_gray

            metrics.update(stabilized, sample.alpha)

            if prev_output is not None and flow is not None:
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
                    edge_gate=stabilizer.state.last_edge_gate if stabilizer is not None else None,
                    edge_tether_mean=(
                        stabilizer.state.last_edge_tether_mean if stabilizer is not None else None
                    ),
                    edge_tether_abs=(
                        stabilizer.state.last_edge_tether_abs if stabilizer is not None else None
                    ),
                    edge_spectral_energy=(
                        stabilizer.state.last_spectral_energy if stabilizer is not None else None
                    ),
                    edge_spectral_suppression=(
                        stabilizer.state.last_spectral_suppression if stabilizer is not None else None
                    ),
                    exposure_delta=(
                        stabilizer.state.last_exposure_delta_mean if stabilizer is not None else None
                    ),
                    exposure_delta_face=(
                        stabilizer.state.last_exposure_delta_face if stabilizer is not None else None
                    ),
                    exposure_gain=(
                        stabilizer.state.last_exposure_gain_mean if stabilizer is not None else None
                    ),
                    exposure_gain_face=(
                        stabilizer.state.last_exposure_gain_face if stabilizer is not None else None
                    ),
                    face_mask_ratio=(
                        stabilizer.state.last_face_mask_ratio if stabilizer is not None else None
                    ),
                    exposure_drift_pre=(
                        stabilizer.state.last_exposure_drift_pre if stabilizer is not None else None
                    ),
                    exposure_drift_post=(
                        stabilizer.state.last_exposure_drift_post if stabilizer is not None else None
                    ),
                    controller_stress=(
                        stabilizer.state.last_temporal_edge_stress if stabilizer is not None else None
                    ),
                    controller_stress_fcd=(
                        stabilizer.state.last_stress_fcd if stabilizer is not None else None
                    ),
                    controller_stress_hf=(
                        stabilizer.state.last_stress_hf if stabilizer is not None else None
                    ),
                    controller_stress_gate=(
                        stabilizer.state.last_stress_gate if stabilizer is not None else None
                    ),
                    controller_edge_tether_gain=(
                        stabilizer.state.last_edge_tether_gain_applied if stabilizer is not None else None
                    ),
                    controller_spectral_blend_gain=(
                        stabilizer.state.last_spectral_blend_gain_applied if stabilizer is not None else None
                    ),
                )
                if args.enable_depth:
                    flow_history.append(flow.copy())

            if sequence_dir is not None:
                matte_uint8 = (np.clip(stabilized, 0.0, 1.0) * 255).astype(np.uint8)
                cv2.imwrite(str(sequence_dir / f"{frame_idx:05d}.png"), matte_uint8)

            prev_output = stabilized

        if args.edge_gate_gif and gate_overlay_paths:
            if gate_sequence_dir is None:
                raise RuntimeError("edge gate overlays missing sequence directory")
            gif_path = write_edge_gate_animation(
                gate_overlay_paths,
                gate_sequence_dir / "edge_gate.gif",
                fps=args.edge_gate_gif_fps,
            )

        seq_metrics = metrics.finalize_sequence(sequence.name)
        if args.temporal_log_dir:
            traces = metrics.temporal_traces(sequence.name)
            trace_csv = args.temporal_log_dir / sequence.name / "temporal_metrics.csv"
            write_temporal_traces_csv(trace_csv, traces)
            temporal_csv_path = trace_csv
        row = {"sequence": sequence.name, **seq_metrics}
        row["num_frames"] = len(sequence.pairs)

        if args.enable_depth and len(depth_frames) >= 2 and len(flow_history) >= 1:
            row["DepthConsistency"] = compute_depth_consistency_metric(depth_frames, flow_history)
            row["has_depth"] = True
        else:
            row["DepthConsistency"] = float("nan")
            row["has_depth"] = False

        csv_rows.append(row)
        if manifest is not None:
            manifest.add_record(
                sequence=sequence.name,
                group="depth" if args.enable_depth else "video",
                temporal_csv=temporal_csv_path,
                edge_gate_dir=gate_sequence_dir,
                edge_gate_gif=gif_path,
            )

    summary = metrics.compute()
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")

    if args.enable_depth:
        valid_depth = [row["DepthConsistency"] for row in csv_rows if row["has_depth"]]
        if valid_depth:
            mean_depth = float(np.nanmean(valid_depth))
            std_depth = float(np.nanstd(valid_depth))
            print(f"DepthConsistency: {mean_depth:.6f} ± {std_depth:.6f}")

    if args.results_csv and csv_rows:
        write_header = not args.results_csv.exists()
        fieldnames = sorted({key for row in csv_rows for key in row.keys()})
        args.results_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.results_csv.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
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
