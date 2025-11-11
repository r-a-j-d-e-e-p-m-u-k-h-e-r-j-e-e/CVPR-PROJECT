#!/usr/bin/env python
"""Run component ablations for the EC-TSS stabilizer."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.edge_utils import render_edge_gate_overlay, write_edge_gate_animation
from src.flow_utils import compute_farneback_flow, compute_motion_edge_mask, compute_occlusion_mask
from src.matting_model import MattingModelConfig, create_matting_model
from src.manifest import EdgeArtifactManifest
from src.metrics import MetricsAccumulator, write_temporal_traces_csv
from src.sequence_filter import filter_items_by_sequence, load_sequence_patterns
from src.stabilizer import DEFAULT_OCCLUSION_THRESHOLD, TemporalStabilizer
from src.video_dataset import VideoMattingDataset


CSV_FIELDNAMES = [
    "config",
    "SAD",
    "Conn",
    "HF_Trimap",
    "MSE",
    "mIoU",
    "FCD",
    "FCD_CI95",
    "HFTE",
    "FCD_Hair",
    "HFTE_Hair",
    "HES",
]
METRIC_FIELDNAMES = [field for field in CSV_FIELDNAMES if field != "config"]

ABLATIONS: Dict[str, Dict[str, object]] = {
    "baseline": {},
    "full": {},
    "no_histogram": {"enable_histogram": False},
    "no_face_prior": {"enable_face_prior": False},
    "no_occlusion": {"enable_occlusion": False},
    "no_motion": {"enable_motion_gating": False},
    "no_uncertainty": {"enable_uncertainty": False},
    "no_guided": {"enable_guided_refinement": False},
    "no_clamp": {"enable_clamping": False},
    "no_multiscale": {"enable_multiscale": False},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation study runner for EC-TSS")
    parser.add_argument("dataset", type=Path, help="Path to the video dataset root")
    parser.add_argument("model", type=Path, help="Path to the ONNX model")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet")
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime providers override")
    parser.add_argument("--results-csv", type=Path, help="Optional CSV output path")
    parser.add_argument("--input-width", type=int, help="Resize width fed to the model")
    parser.add_argument("--input-height", type=int, help="Resize height fed to the model")
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=0.25,
        help="Downsample ratio for RVM (ignored for other backends)",
    )
    parser.add_argument(
        "--temporal-log-dir",
        type=Path,
        help="Optional directory to dump per-sequence FCD/HFTE (+ hairline) traces",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help="Optional path to write per-metric deltas vs. the baseline config",
    )
    parser.add_argument(
        "--summary-metrics",
        nargs="+",
        choices=METRIC_FIELDNAMES,
        help="Subset of metrics to include in the summary CSV (default: all)",
    )
    parser.add_argument(
        "--baseline-config",
        default="full",
        help="Config name used as the summary baseline (default: full)",
    )
    parser.add_argument(
        "--sequence",
        dest="sequences",
        action="append",
        help="Sequence name or glob to include in the ablation (repeatable)",
    )
    parser.add_argument(
        "--sequence-list",
        type=Path,
        help="Text file of sequence names/globs to evaluate (one per line)",
    )
    parser.add_argument(
        "--edge-gate-log-dir",
        type=Path,
        help="Optional directory to dump edge-gate overlays for configs that enable EC-TSS",
    )
    parser.add_argument(
        "--edge-gate-gif",
        action="store_true",
        help="Compress saved overlays into GIFs for each config/sequence pair (requires --edge-gate-log-dir)",
    )
    parser.add_argument(
        "--edge-gate-gif-fps",
        type=float,
        default=6.0,
        help="Playback FPS for overlay GIFs generated during ablations (default: 6.0)",
    )
    parser.add_argument(
        "--edge-manifest-csv",
        type=Path,
        help="Optional path to record qualitative artifact locations as CSV",
    )
    parser.add_argument(
        "--edge-manifest-html",
        type=Path,
        help="Optional HTML table pointing to CSV/overlay/GIF assets",
    )
    parser.set_defaults(enable_histogram=True, enable_face_prior=True, enable_multiscale=True)
    parser.add_argument(
        "--disable-histogram",
        dest="enable_histogram",
        action="store_false",
        help="Disable histogram/CLAHE exposure normalization inside the stabilizer",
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
        help="Disable Laplacian multi-scale fusion (legacy single-scale fusion only)",
    )
    parser.add_argument(
        "--multiscale-levels",
        type=int,
        default=3,
        help="Number of pyramid levels for multi-scale fusion (default: 3)",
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
        help="Enable learned adaptive fusion inside EC-TSS configs (requires PyTorch)",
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
    return parser.parse_args()


def _summarize_results(
    results: List[Dict[str, float]],
    metrics: Iterable[str],
    baseline_config: str,
) -> List[Dict[str, float]]:
    config_to_result = {row.get("config"): row for row in results if row.get("config")}
    if baseline_config not in config_to_result:
        raise SystemExit(f"Baseline config '{baseline_config}' not found in results")

    baseline = config_to_result[baseline_config]
    summary_rows: List[Dict[str, float]] = []
    for row in results:
        config_name = row.get("config")
        if not config_name:
            continue
        for metric in metrics:
            value = row.get(metric)
            if value is None:
                continue
            baseline_value = baseline.get(metric)
            delta = value - baseline_value if baseline_value is not None else None
            summary_rows.append(
                {
                    "config": config_name,
                    "metric": metric,
                    "value": value,
                    "delta_vs_baseline": delta,
                }
            )
    return summary_rows


def _print_summary_table(summary_rows: List[Dict[str, float]], baseline_config: str) -> None:
    print(f"\nSummary deltas vs '{baseline_config}':")
    header = f"{'config':<16} {'metric':<12} {'value':>12} {'delta':>12}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        value = row["value"]
        delta = row["delta_vs_baseline"]
        delta_display = float("nan") if delta is None else delta
        print(
            f"{row['config']:<16} {row['metric']:<12} "
            f"{value:>12.6f} {delta_display:>12.6f}"
        )


def evaluate_config(
    name: str,
    overrides: Dict[str, object],
    dataset: VideoMattingDataset,
    model,
    temporal_log_dir: Optional[Path] = None,
    edge_gate_log_dir: Optional[Path] = None,
    base_kwargs: Optional[Dict[str, object]] = None,
    edge_gate_gif: bool = False,
    edge_gate_gif_fps: float = 6.0,
    manifest: Optional[EdgeArtifactManifest] = None,
) -> Dict[str, float]:
    metrics = MetricsAccumulator()
    stabilizer_defaults = dict(base_kwargs or {})

    for sequence in dataset:
        stabilizer: Optional[TemporalStabilizer]
        if name == "baseline":
            stabilizer = None
        else:
            combined_kwargs = {**stabilizer_defaults, **overrides}
            stabilizer = TemporalStabilizer(**combined_kwargs)
            stabilizer.reset()

        prev_output: Optional[np.ndarray] = None
        prev_gray: Optional[np.ndarray] = None

        gate_sequence_dir = None
        gate_overlay_paths: list[Path] = []
        if edge_gate_log_dir and stabilizer is not None:
            gate_sequence_dir = edge_gate_log_dir / name / sequence.name
            gate_sequence_dir.mkdir(parents=True, exist_ok=True)
        gif_path: Optional[Path] = None
        temporal_csv_path: Optional[Path] = None

        frame_idx = 0
        for sample in tqdm(sequence.iter_frames(), desc=f"{name}:{sequence.name}", unit="frame"):
            matte = model.predict(sample.image)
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
                        if edge_gate_gif:
                            gate_overlay_paths.append(overlay_path)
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
                else:
                    flow = None
                    occlusion = None
                    motion = None
                prev_gray = current_gray

            metrics.update(stabilized, sample.alpha)

            if prev_output is not None and flow is not None:
                metrics.update_temporal(
                    sequence_id=f"{name}:{sequence.name}",
                    pred=stabilized,
                    prev_pred=prev_output,
                    flow_forward=flow,
                    occlusion=occlusion,
                    motion_mask=motion,
                    target=sample.alpha,
                    image=sample.image,
                    frame_index=frame_idx,
                    edge_gate=stabilizer.state.last_edge_gate if stabilizer is not None else None,
                    hf_energy_map=(
                        stabilizer.state.last_hf_energy_map
                        if (stabilizer is not None and stabilizer.state.last_hf_energy_valid)
                        else None
                    ),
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

            prev_output = stabilized
            frame_idx += 1

        seq_id = f"{name}:{sequence.name}"
        if edge_gate_gif and gate_overlay_paths and gate_sequence_dir is not None:
            gif_path = write_edge_gate_animation(
                gate_overlay_paths,
                gate_sequence_dir / "edge_gate.gif",
                fps=edge_gate_gif_fps,
            )
        metrics.finalize_sequence(seq_id)
        if temporal_log_dir:
            traces = metrics.temporal_traces(seq_id)
            if traces.get("FCD"):
                csv_path = temporal_log_dir / name / sequence.name / "temporal_metrics.csv"
                write_temporal_traces_csv(csv_path, traces)
                temporal_csv_path = csv_path
        if manifest is not None:
            manifest.add_record(
                sequence=sequence.name,
                group=name,
                temporal_csv=temporal_csv_path,
                edge_gate_dir=gate_sequence_dir,
                edge_gate_gif=gif_path,
            )

    summary = metrics.compute()
    summary["config"] = name
    return summary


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

    results = []
    if args.temporal_log_dir:
        args.temporal_log_dir.mkdir(parents=True, exist_ok=True)
    if args.edge_gate_log_dir:
        args.edge_gate_log_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_csv and args.summary_csv.parent:
        args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest = None
    if args.edge_manifest_csv or args.edge_manifest_html:
        manifest = EdgeArtifactManifest()

    base_stabilizer_kwargs = {
        "enable_histogram": args.enable_histogram,
        "enable_face_prior": args.enable_face_prior,
        "enable_multiscale": args.enable_multiscale,
        "multiscale_levels": args.multiscale_levels,
        "multiscale_coarse_alpha": args.multiscale_coarse_alpha,
        "multiscale_fine_alpha": args.multiscale_fine_alpha,
        "enable_learned_fusion": args.enable_learned_fusion,
        "learned_fusion_device": args.learned_fusion_device,
        "learned_fusion_weights": args.learned_fusion_weights,
        "learned_uncertainty_weights": args.learned_uncertainty_weights,
        "learned_fusion_uncertainty_weight": args.learned_fusion_uncertainty_weight,
    }

    for name, overrides in ABLATIONS.items():
        print(f"Running {name} ablation...")
        summary = evaluate_config(
            name=name,
            overrides=overrides,
            dataset=dataset,
            model=model,
            temporal_log_dir=args.temporal_log_dir,
            edge_gate_log_dir=args.edge_gate_log_dir,
            base_kwargs=base_stabilizer_kwargs,
            edge_gate_gif=args.edge_gate_gif,
            edge_gate_gif_fps=args.edge_gate_gif_fps,
            manifest=manifest,
        )
        results.append(summary)

    ordered_keys = CSV_FIELDNAMES[:]
    for result in results:
        ordered_view = {key: result.get(key) for key in ordered_keys if key in result}
        extra_keys = {k: v for k, v in result.items() if k not in ordered_view}
        print({**ordered_view, **extra_keys})

    if args.results_csv and results:
        with args.results_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            for row in results:
                writer.writerow({field: row.get(field) for field in CSV_FIELDNAMES})
    if args.summary_csv and results:
        metrics_to_use = args.summary_metrics or METRIC_FIELDNAMES
        summary_rows = _summarize_results(results, metrics_to_use, args.baseline_config)
        _print_summary_table(summary_rows, args.baseline_config)
        with args.summary_csv.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["config", "metric", "value", "delta_vs_baseline"],
            )
            writer.writeheader()
            writer.writerows(summary_rows)
    if manifest is not None:
        if args.edge_manifest_csv:
            manifest.write_csv(args.edge_manifest_csv)
        if args.edge_manifest_html:
            manifest.write_html(args.edge_manifest_html)


if __name__ == "__main__":
    main()
