#!/usr/bin/env python3
"""Quick temporal sanity-check for EC-TSS using FCD/HFTE metrics only."""
import argparse
import csv
import fnmatch
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from cvpr.src.dataset import MattingSample
from cvpr.src.flow_utils import compute_farneback_flow, compute_occlusion_mask
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.metrics import (
    boundary_edge_mask,
    flow_compensated_delta,
    flow_occlusion_weight_map,
    hairline_edge_mask,
    high_frequency_temporal_energy,
    edge_orientation_jitter,
    phase_residual_energy,
)
from cvpr.src.stabilizer import TemporalStabilizer
from cvpr.src.video_dataset import VideoMattingDataset, VideoSequence


def _warp_scalar_with_flow(field: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp a scalar field defined on the previous frame into the current frame."""

    h, w = field.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    return cv2.remap(
        field.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def _weighted_mean(values: np.ndarray, weight: Optional[np.ndarray]) -> Optional[float]:
    """Compute the weighted mean while tolerating NaNs/near-empty weights."""

    if values.size == 0:
        return None
    values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if weight is None:
        return float(np.mean(values))
    weight = np.clip(weight.astype(np.float32), 0.0, None)
    total = float(weight.sum())
    if total <= 1e-6:
        return None
    return float(np.sum(values * weight) / (total + 1e-6))


def _finite_percentile(values: List[float], percentile: float) -> Optional[float]:
    """Return the percentile ignoring NaNs/Infs; None if insufficient samples."""

    if not values:
        return None
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return None
    return float(np.percentile(finite, percentile))


def _burst_ratio(tail_value: Optional[float], mean_value: Optional[float]) -> Optional[float]:
    """Tail-to-mean ratio guarding against NaNs and near-zero means."""

    if tail_value is None or mean_value is None:
        return None
    if not np.isfinite(tail_value) or not np.isfinite(mean_value):
        return None
    denom = float(mean_value)
    if abs(denom) < 1e-9:
        return None
    return float(tail_value / denom)


def _paired_correlation(pairs: List[Tuple[float, float]]) -> Optional[float]:
    """Correlation helper that skips degenerate sample pairs."""

    if len(pairs) < 2:
        return None
    array = np.asarray(pairs, dtype=np.float32)
    if array.size == 0:
        return None
    finite_mask = np.all(np.isfinite(array), axis=1)
    array = array[finite_mask]
    if array.shape[0] < 2:
        return None
    lhs = array[:, 0]
    rhs = array[:, 1]
    if np.std(lhs) < 1e-9 or np.std(rhs) < 1e-9:
        return None
    corr = float(np.corrcoef(lhs, rhs)[0, 1])
    if not np.isfinite(corr):
        return None
    return corr


def _safe_ratio(
    numerator: Optional[float], denominator: Optional[float]
) -> Optional[float]:
    """Return numerator/denominator when both are finite and denominator is non-zero."""

    if numerator is None or denominator is None:
        return None
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return None
    denom = float(denominator)
    if abs(denom) < 1e-9:
        return None
    return float(numerator / denom)


def _calm_ratio(values: List[float], threshold: Optional[float]) -> Optional[float]:
    """Share of samples whose magnitude stays below the provided stability threshold."""

    if threshold is None or threshold <= 0:
        return None
    if not values:
        return None
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return None
    calm = sum(1 for v in finite if v <= threshold)
    return float(calm) / len(finite)


def _calm_streak_stats(
    values: List[float], threshold: Optional[float]
) -> Tuple[Optional[int], Optional[float]]:
    """Compute the longest and mean calm streak lengths in consecutive frame pairs."""

    if threshold is None or threshold <= 0:
        return (None, None)
    if not values:
        return (None, None)
    longest = 0
    current = 0
    streaks: List[int] = []
    for raw_value in values:
        if raw_value is None or not np.isfinite(raw_value):
            if current > 0:
                streaks.append(current)
                longest = max(longest, current)
                current = 0
            continue
        if raw_value <= threshold:
            current += 1
            longest = max(longest, current)
        else:
            if current > 0:
                streaks.append(current)
                current = 0
    if current > 0:
        streaks.append(current)
    longest_value = longest if longest > 0 else None
    mean_streak = float(np.mean(streaks)) if streaks else None
    return (longest_value, mean_streak)


def _hotspot_stats(
    values: List[float],
    threshold: float,
    *,
    coverage: Optional[List[float]] = None,
    min_coverage: Optional[float] = None,
) -> Dict[str, Optional[float] | int]:
    """Compute shimmer hotspot duty-cycle/extent statistics for a metric list."""

    if threshold <= 0.0 or not values:
        return {
            "count": 0,
            "ratio": None,
            "longest": 0,
            "mean_span": None,
            "coverage": None,
            "valid_pairs": 0,
        }

    valid_pairs = 0
    hotspot_count = 0
    longest_run = 0
    current_run = 0
    bursts: List[int] = []
    coverage_sum = 0.0
    coverage_samples = 0
    for idx, raw_value in enumerate(values):
        coverage_value: Optional[float] = None
        if coverage is not None and idx < len(coverage):
            cov_candidate = coverage[idx]
            if cov_candidate is not None and np.isfinite(cov_candidate):
                coverage_value = float(cov_candidate)
        coverage_ok = (
            coverage_value is None
            or min_coverage is None
            or coverage_value >= min_coverage
        )
        if not coverage_ok:
            if current_run > 0:
                bursts.append(current_run)
                current_run = 0
            continue
        valid_pairs += 1
        value = raw_value if raw_value is not None else None
        if value is None or not np.isfinite(value):
            if current_run > 0:
                bursts.append(current_run)
                current_run = 0
            continue
        if value >= threshold:
            hotspot_count += 1
            current_run += 1
            longest_run = max(longest_run, current_run)
            if coverage_value is not None:
                coverage_sum += coverage_value
                coverage_samples += 1
        else:
            if current_run > 0:
                bursts.append(current_run)
                current_run = 0
    if current_run > 0:
        bursts.append(current_run)
    ratio = hotspot_count / valid_pairs if valid_pairs > 0 else None
    mean_span = float(np.mean(bursts)) if bursts else None
    coverage_mean = coverage_sum / coverage_samples if coverage_samples > 0 else None
    return {
        "count": hotspot_count if valid_pairs > 0 else 0,
        "ratio": ratio,
        "longest": longest_run if hotspot_count > 0 else 0,
        "mean_span": mean_span,
        "coverage": coverage_mean,
        "valid_pairs": valid_pairs,
    }


def _warp_mask_with_flow(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp a hair mask defined on the previous frame into the current frame."""

    return _warp_scalar_with_flow(mask, flow)


def _combine_hair_masks(
    *,
    mode: str,
    current_mask: Optional[np.ndarray],
    previous_mask: Optional[np.ndarray],
    flow_forward: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Build the weighting mask for hair-aware metrics based on the selected mode."""

    if current_mask is None and previous_mask is None:
        return None

    if mode == "current" or flow_forward is None:
        return current_mask

    if mode == "running":
        if current_mask is None:
            return previous_mask
        if previous_mask is None:
            return current_mask
        return np.maximum(current_mask, previous_mask)

    if mode == "flow_union":
        union_mask = current_mask.copy() if current_mask is not None else None
        if previous_mask is not None:
            warped_prev = _warp_mask_with_flow(previous_mask, flow_forward)
            union_mask = (
                warped_prev if union_mask is None else np.maximum(union_mask, warped_prev)
            )
        return union_mask

    raise ValueError(f"Unsupported hair mask mode: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick FCD/HFTE sanity check for EC-TSS.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/benchmark_minimal"),
        help="Root folder containing a VideoMattingDataset sequence.",
    )
    parser.add_argument(
        "--allow-missing-alpha",
        action="store_true",
        help="Permit datasets that only contain RGB frames without paired alpha mattes.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("cvpr/models/modnet.onnx"),
        help="ONNX model path for the base matting network.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="modnet",
        choices=["modnet", "rvm"],
        help="Base matting model to run.",
    )
    parser.add_argument(
        "--sequence-index",
        type=int,
        default=0,
        help="Which sequence to evaluate (index into dataset listing).",
    )
    parser.add_argument(
        "--sequence-name",
        type=str,
        default=None,
        help="Optional explicit sequence name; overrides --sequence-index when provided.",
    )
    parser.add_argument(
        "--sequence-names",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of sequence names to evaluate sequentially; overrides --sequence-name and --sequence-index.",
    )
    parser.add_argument(
        "--sequence-manifest",
        type=Path,
        default=None,
        help="Path to a newline-delimited list of sequence names to evaluate; overrides --sequence-name/index when provided.",
    )
    parser.add_argument(
        "--sequence-patterns",
        type=str,
        nargs="+",
        default=None,
        help="Unix shell-style patterns to select multiple sequences (e.g., 'vid_*'). Overrides --sequence-name/index when provided.",
    )
    parser.add_argument(
        "--sequence-exclude",
        type=str,
        nargs="+",
        default=None,
        help="Shell-style patterns of sequence names to skip after selection (applies to all selectors, including --all-sequences).",
    )
    parser.add_argument(
        "--sequence-sample-count",
        type=int,
        default=None,
        help="Randomly sample up to this many sequences after selection/exclusion filters are applied.",
    )
    parser.add_argument(
        "--sequence-sample-seed",
        type=int,
        default=None,
        help="Optional RNG seed for --sequence-sample-count; defaults to system entropy.",
    )
    parser.add_argument(
        "--all-sequences",
        action="store_true",
        help="Evaluate every sequence in the dataset (overrides other sequence selectors).",
    )
    parser.add_argument(
        "--list-sequences",
        action="store_true",
        help="List the resolved sequences (with frame counts) and exit before running the benchmark.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=15,
        help="Maximum frames to process (<=0 means all frames).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.9,
        help="Decay factor for the EMA baseline.",
    )
    parser.add_argument(
        "--hair-mask-mode",
        type=str,
        default="flow_union",
        choices=["current", "running", "flow_union"],
        help="Strategy for weighting hair-edge metrics (current frame only, running union, or flow-warped union).",
    )
    parser.add_argument(
        "--hair-mask-iou-threshold",
        type=float,
        default=0.35,
        help="IoU threshold to refresh the running hair mask when motion diverges.",
    )
    parser.add_argument(
        "--hair-mask-blend",
        type=float,
        default=0.5,
        help="Blend factor when current and running masks agree (ignored for --hair-mask-mode=current).",
    )
    parser.add_argument(
        "--occlusion-gate-metrics",
        action="store_true",
        help="Weight FCD/HFTE by a forward/backward flow consistency mask to suppress occlusion spikes.",
    )
    parser.add_argument(
        "--occlusion-threshold",
        type=float,
        default=1.5,
        help="Disagreement threshold (pixels) for the occlusion mask when --occlusion-gate-metrics is set.",
    )
    parser.add_argument(
        "--hair-hotspot-threshold",
        type=float,
        default=0.04,
        help="FCD threshold for flagging a shimmer hotspot along hair regions.",
    )
    parser.add_argument(
        "--edge-hotspot-threshold",
        type=float,
        default=0.025,
        help="FCD threshold for flagging hotspots along matte boundaries.",
    )
    parser.add_argument(
        "--hotspot-min-coverage",
        type=float,
        default=0.25,
        help="Minimum gated coverage (0-1) before a pair counts toward hotspot ratios/segments.",
    )
    parser.add_argument(
        "--fcd-calm-threshold",
        type=float,
        default=0.02,
        help="Global FCD value considered 'calm' when computing stability ratios (<=0 disables).",
    )
    parser.add_argument(
        "--fcd-calm-hair-threshold",
        type=float,
        default=None,
        help="Optional override for hair-region FCD calm ratio; defaults to --fcd-calm-threshold.",
    )
    parser.add_argument(
        "--fcd-calm-edge-threshold",
        type=float,
        default=None,
        help="Optional override for boundary-region FCD calm ratio; defaults to --fcd-calm-threshold.",
    )
    parser.add_argument(
        "--hfte-calm-threshold",
        type=float,
        default=0.003,
        help="Global HFTE magnitude considered calm when computing stability ratios (<=0 disables).",
    )
    parser.add_argument(
        "--hfte-calm-hair-threshold",
        type=float,
        default=None,
        help="Optional override for hair HFTE calm threshold.",
    )
    parser.add_argument(
        "--hfte-calm-edge-threshold",
        type=float,
        default=None,
        help="Optional override for boundary HFTE calm threshold.",
    )
    parser.add_argument(
        "--exposure-calm-threshold",
        type=float,
        default=0.015,
        help="Exposure drift magnitude considered calm for global measurements (<=0 disables).",
    )
    parser.add_argument(
        "--exposure-calm-hair-threshold",
        type=float,
        default=None,
        help="Optional override for hair exposure calm threshold.",
    )
    parser.add_argument(
        "--exposure-calm-edge-threshold",
        type=float,
        default=None,
        help="Optional override for boundary exposure calm threshold.",
    )
    parser.add_argument(
        "--chroma-calm-threshold",
        type=float,
        default=0.02,
        help="Flow-compensated LAB chroma drift magnitude considered calm globally (<=0 disables).",
    )
    parser.add_argument(
        "--chroma-calm-hair-threshold",
        type=float,
        default=None,
        help="Optional override for hair-region chroma calm ratio; defaults to --chroma-calm-threshold.",
    )
    parser.add_argument(
        "--chroma-calm-edge-threshold",
        type=float,
        default=None,
        help="Optional override for boundary chroma calm ratio; defaults to --chroma-calm-threshold.",
    )
    parser.add_argument(
        "--per-frame-metrics",
        type=Path,
        default=None,
        help="Optional JSON output with every frame-pair’s FCD/HFTE (global, hair, boundary) for deeper diagnostics.",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CUDAExecutionProvider", "CPUExecutionProvider"],
        help="Execution providers passed to ONNX Runtime.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force ONNX Runtime to use CPUExecutionProvider (overrides --providers).",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=1.0,
        help="Optional downsample ratio for models that support it (e.g., RVM).",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help="Optional resize (HxW). Defaults to 512x512 for MODNet and native resolution for RVM.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to save metrics as CSV (overwrites by default; combine with --csv-append to accumulate).",
    )
    parser.add_argument(
        "--csv-append",
        action="store_true",
        help="Append to --csv-out instead of overwriting (header added automatically when needed).",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help="Optional JSON file capturing the resolved sequence manifest and selector metadata.",
    )
    parser.add_argument(
        "--auto-manifest-output",
        action="store_true",
        help=(
            "If set and --manifest-output is omitted, derives a deterministic manifest path from "
            "--summary-output (or results/<run_id>_manifest.json when no summary path is provided)."
        ),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional JSON file storing aggregate run metadata and averaged metrics.",
    )
    parser.add_argument(
        "--console-report-output",
        type=Path,
        default=None,
        help="Optional text file storing the captured console_report_lines transcript.",
    )
    parser.add_argument(
        "--auto-console-report-output",
        action="store_true",
        help=(
            "If set and --console-report-output is omitted, derives a deterministic path "
            "from --summary-output (or results/<run_id>_console.txt when no summary path is provided)."
        ),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional identifier stored alongside CSV rows (defaults to timestamp).",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Optional free-form notes captured beside every CSV row for provenance.",
    )
    return parser.parse_args()


def _write_console_report(path: Path, lines: List[str]) -> None:
    """Persist captured console lines for downstream ingestion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content_lines = lines if lines else ["(no console output captured)"]
    content = "\n".join(content_lines).rstrip() + "\n"
    with path.open("w", encoding="utf-8") as report_file:
        report_file.write(content)


def main() -> None:
    args = parse_args()

    start_time = datetime.now()
    providers = list(args.providers)
    if args.cpu_only:
        providers = ["CPUExecutionProvider"]
    providers_label = ", ".join(providers) if providers else "n/a"
    console_report_lines: List[str] = []

    def report(message: str = "") -> None:
        """Print and persist a console line for downstream summaries."""
        print(message)
        console_report_lines.append(message)

    # Load dataset/sequence
    dataset = VideoMattingDataset.from_root(
        args.dataset,
        require_alpha=not args.allow_missing_alpha,
    )
    sequences = list(dataset)
    if not sequences:
        raise RuntimeError(f"No sequences found under {args.dataset}.")

    name_to_index = {seq.name: idx for idx, seq in enumerate(sequences)}
    selector_metadata: Dict[str, object] = {
        "all_sequences": args.all_sequences,
        "sequence_manifest": str(args.sequence_manifest) if args.sequence_manifest else None,
        "sequence_patterns": list(args.sequence_patterns) if args.sequence_patterns else None,
        "sequence_names": list(args.sequence_names) if args.sequence_names else None,
        "sequence_name": args.sequence_name,
        "sequence_index": args.sequence_index,
        "sequence_exclude": list(args.sequence_exclude) if args.sequence_exclude else None,
        "sequence_sample_count_requested": args.sequence_sample_count,
        "sequence_sample_seed": args.sequence_sample_seed,
    }
    selection_mode = "sequence_index"
    manifest_entries: List[str] | None = None
    sequence_plan: List[Tuple[int, VideoSequence]] = []
    excluded_sequences: List[str] = []
    if args.all_sequences:
        selection_mode = "all_sequences"
        sequence_plan = [(idx, seq) for idx, seq in enumerate(sequences)]
    elif args.sequence_manifest:
        selection_mode = "sequence_manifest"
        manifest_path = args.sequence_manifest
        if not manifest_path.exists():
            raise FileNotFoundError(f"Sequence manifest '{manifest_path}' does not exist.")
        requested_names: List[str] = []
        with manifest_path.open("r") as manifest_file:
            for raw_line in manifest_file:
                name = raw_line.strip()
                if not name or name.startswith("#"):
                    continue
                requested_names.append(name)
        if not requested_names:
            raise ValueError(f"Sequence manifest '{manifest_path}' contained no usable entries.")
        manifest_entries = list(dict.fromkeys(requested_names))
        available = ", ".join(name_to_index.keys())
        seen = set()
        for requested in manifest_entries:
            if requested not in name_to_index:
                raise ValueError(f"Sequence '{requested}' (from manifest) not found. Available: {available}")
            idx = name_to_index[requested]
            if idx in seen:
                continue
            seen.add(idx)
            sequence_plan.append((idx, sequences[idx]))
    elif args.sequence_patterns:
        selection_mode = "sequence_patterns"
        available = ", ".join(name_to_index.keys())
        for idx, seq in enumerate(sequences):
            if any(fnmatch.fnmatch(seq.name, pattern) for pattern in args.sequence_patterns):
                sequence_plan.append((idx, seq))
        if not sequence_plan:
            raise ValueError(
                "No sequences matched the provided pattern(s) "
                f"{args.sequence_patterns}. Available: {available}"
            )
    elif args.sequence_names:
        selection_mode = "sequence_names"
        available = ", ".join(name_to_index.keys())
        seen = set()
        for requested in args.sequence_names:
            if requested not in name_to_index:
                raise ValueError(f"Sequence '{requested}' not found. Available: {available}")
            idx = name_to_index[requested]
            if idx in seen:
                continue
            seen.add(idx)
            sequence_plan.append((idx, sequences[idx]))
    else:
        selection_mode = "sequence_name" if args.sequence_name is not None else "sequence_index"
        selected_index = args.sequence_index
        if args.sequence_name is not None:
            if args.sequence_name not in name_to_index:
                available = ", ".join(name_to_index.keys())
                raise ValueError(f"Sequence '{args.sequence_name}' not found. Available: {available}")
            selected_index = name_to_index[args.sequence_name]
        if selected_index < 0 or selected_index >= len(sequences):
            raise IndexError(
                f"sequence-index {selected_index} out of range (found {len(sequences)} sequences)."
            )
        sequence_plan = [(selected_index, sequences[selected_index])]

    selector_metadata["selection_mode"] = selection_mode
    if manifest_entries is not None:
        selector_metadata["sequence_manifest_entries"] = manifest_entries

    if args.sequence_exclude:
        exclude_patterns = args.sequence_exclude
        filtered_plan = []
        for idx, seq in sequence_plan:
            if any(fnmatch.fnmatch(seq.name, pattern) for pattern in exclude_patterns):
                excluded_sequences.append(seq.name)
                continue
            filtered_plan.append((idx, seq))
        sequence_plan = filtered_plan
        if excluded_sequences:
            report(
                f"Excluding {len(excluded_sequences)} sequence(s) via --sequence-exclude: "
                f"{', '.join(excluded_sequences)}"
            )
    if not sequence_plan:
        raise ValueError("No sequences remain after applying selection/exclusion filters.")
    pre_sample_sequence_count = len(sequence_plan)
    selector_metadata["pre_sample_sequence_count"] = pre_sample_sequence_count
    if args.sequence_sample_count is not None:
        requested_sample = args.sequence_sample_count
        if requested_sample <= 0:
            raise ValueError("--sequence-sample-count must be a positive integer when provided.")
        if requested_sample < pre_sample_sequence_count:
            rng = random.Random(args.sequence_sample_seed)
            sampled_plan = rng.sample(sequence_plan, requested_sample)
            sampled_plan.sort(key=lambda pair: pair[0])
            sampled_names = [seq.name for _, seq in sampled_plan]
            dropped_names = sorted(
                {seq.name for _, seq in sequence_plan} - set(sampled_names)
            )
            sequence_plan = sampled_plan
            selector_metadata["sequence_sampled"] = {
                "retained": sampled_names,
                "dropped": dropped_names,
            }
            report(
                f"Randomly selected {requested_sample}/{pre_sample_sequence_count} sequence(s) "
                f"(seed={args.sequence_sample_seed if args.sequence_sample_seed is not None else 'system'})"
            )
            if dropped_names:
                report(f"Sampled out {len(dropped_names)} sequence(s): {', '.join(dropped_names)}")
        else:
            report(
                f"--sequence-sample-count={requested_sample} >= available sequences ({pre_sample_sequence_count}); "
                "keeping all selections."
            )

    selection_summary: List[Dict[str, int | str]] = []
    sequence_frame_lookup: Dict[Tuple[int, str], Dict[str, int]] = {}
    selected_total_frames = 0
    planned_total_frames = 0
    max_frames_cap = args.max_frames if args.max_frames > 0 else None
    for idx, sequence in sequence_plan:
        frame_total = len(sequence)
        planned_frames = min(frame_total, max_frames_cap) if max_frames_cap is not None else frame_total
        selection_summary.append(
            {
                "sequence_index": idx,
                "sequence": sequence.name,
                "frames": frame_total,
                "planned_frames": planned_frames,
            }
        )
        sequence_frame_lookup[(idx, sequence.name)] = {
            "frames": frame_total,
            "planned_frames": planned_frames,
        }
        selected_total_frames += frame_total
        planned_total_frames += planned_frames
    selector_metadata["total_sequences_available"] = len(sequences)
    selector_metadata["selected_sequence_count"] = len(selection_summary)
    selector_metadata["selected_total_frames"] = selected_total_frames
    selector_metadata["planned_total_frames"] = planned_total_frames
    selector_metadata["excluded_sequences"] = excluded_sequences if excluded_sequences else None

    run_id = args.run_id or start_time.strftime("%Y%m%d-%H%M%S")
    run_timestamp_iso = start_time.isoformat()
    notes = args.notes or ""
    auto_manifest_selected = False
    if args.auto_manifest_output and args.manifest_output is None:
        if args.summary_output:
            derived_manifest_path = args.summary_output.parent / f"{args.summary_output.stem}_manifest.json"
        else:
            derived_manifest_path = Path("results") / f"{run_id}_manifest.json"
        args.manifest_output = derived_manifest_path
        auto_manifest_selected = True
    auto_console_report_selected = False
    if args.auto_console_report_output and args.console_report_output is None:
        if args.summary_output:
            derived_console_path = Path(f"{args.summary_output}.console.txt")
        else:
            derived_console_path = Path("results") / f"{run_id}_console.txt"
        args.console_report_output = derived_console_path
        auto_console_report_selected = True
    if auto_manifest_selected and not args.list_sequences:
        report(f"Auto manifest output: {args.manifest_output}")
    if auto_console_report_selected and not args.list_sequences:
        report(f"Auto console report output: {args.console_report_output}")

    manifest_mode = "list" if args.list_sequences else "benchmark"
    if args.manifest_output:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "dataset": str(args.dataset),
            "generated_at": run_timestamp_iso,
            "run_id": run_id,
            "selectors": selector_metadata,
            "sequence_manifest": selection_summary,
            "mode": manifest_mode,
            "console_report_output": (
                str(args.console_report_output) if args.console_report_output else None
            ),
        }
        with args.manifest_output.open("w", encoding="utf-8") as manifest_file:
            json.dump(manifest_payload, manifest_file, indent=2)
        report(f"Selection manifest written to {args.manifest_output}")

    total_sequences = len(sequence_plan)

    if args.input_size is not None:
        input_size = (args.input_size[0], args.input_size[1])
    elif args.model_type.lower() == "modnet":
        input_size = (512, 512)
    else:
        input_size = None
    input_size_repr = f"{input_size[0]}x{input_size[1]}" if input_size is not None else "native"

    if args.list_sequences:
        list_console_lines: List[str] = []

        def _list_log(message: str) -> None:
            print(message)
            list_console_lines.append(message)

        if auto_manifest_selected:
            _list_log(f"Auto manifest output: {args.manifest_output}")
        if auto_console_report_selected:
            _list_log(f"Auto console report output: {args.console_report_output}")
        _list_log("Resolved sequences:")
        for entry in selection_summary:
            frames = entry["frames"]
            planned_frames = entry["planned_frames"]
            suffix = "frame" if frames == 1 else "frames"
            planned_suffix = "frame" if planned_frames == 1 else "frames"
            if planned_frames != frames:
                _list_log(
                    f"- {entry['sequence']} ({frames} {suffix}, planned {planned_frames} {planned_suffix})"
                )
            else:
                _list_log(f"- {entry['sequence']} ({frames} {suffix})")
        _list_log(f"Total sequences: {len(selection_summary)}")
        planned_label = "frame" if planned_total_frames == 1 else "frames"
        available_label = "frame" if selected_total_frames == 1 else "frames"
        if planned_total_frames != selected_total_frames:
            _list_log(
                f"Total planned frames: {planned_total_frames} {planned_label} "
                f"(available {selected_total_frames} {available_label})"
            )
        else:
            _list_log(f"Total frames: {planned_total_frames} {planned_label}")
        list_completed_at = datetime.now()
        list_duration = (list_completed_at - start_time).total_seconds()
        if args.summary_output:
            list_summary_payload = {
                "mode": "list",
                "dataset": str(args.dataset),
                "generated_at": run_timestamp_iso,
                "benchmark_completed_at": list_completed_at.isoformat(timespec="seconds"),
                "duration_seconds": list_duration,
                "processed_fps": None,
                "run_id": run_id,
                "notes": notes,
                "providers": providers_label,
                "model": {
                    "type": args.model_type,
                    "path": str(args.model),
                },
                "input_size": input_size_repr,
                "downsample_ratio": args.downsample_ratio,
                "ema_decay": args.ema_decay,
                "max_frames": args.max_frames,
                "selectors": selector_metadata,
                "sequence_manifest": selection_summary,
                "sequence_counts": {
                    "selected": len(selection_summary),
                    "processed": 0,
                    "planned_frames_total": planned_total_frames,
                    "processed_frames": 0,
                    "skipped_for_short_length": 0,
                },
                "sequence_results": [],
                "skipped_sequences": [],
                "skipped_sequence_details": [],
                "csv_output": str(args.csv_out) if args.csv_out else None,
                "metrics": {},
                "console_report_lines": list_console_lines,
                "console_report_output": (
                    str(args.console_report_output) if args.console_report_output else None
                ),
            }
            args.summary_output.parent.mkdir(parents=True, exist_ok=True)
            with args.summary_output.open("w", encoding="utf-8") as summary_file:
                json.dump(list_summary_payload, summary_file, indent=2)
            print(f"List summary written to {args.summary_output}")
        if args.console_report_output:
            try:
                _write_console_report(args.console_report_output, list_console_lines)
            except OSError as exc:
                print(f"Failed to write console report to {args.console_report_output}: {exc}")
            else:
                print(f"Console summary saved to {args.console_report_output}")
        return

    config = MattingModelConfig(
        model_path=args.model,
        providers=providers,
        input_size=input_size,
        downsample_ratio=args.downsample_ratio,
    )
    model = create_matting_model(args.model_type, config)

    ema_label = f"EMA-{args.ema_decay:.2f}"
    report("\n=== QUICK TEMPORAL BENCHMARK SETUP ===")
    report(f"Dataset: {args.dataset} ({total_sequences} sequence(s) selected)")
    report(f"Model: {args.model_type} ({args.model})")
    report(f"Providers: {providers_label}")
    report(f"Run ID: {run_id}")
    if notes:
        report(f"Notes: {notes}")
    report("Metrics: mean Flow-Compensated Delta (FCD) and High-Frequency Temporal Energy (HFTE)")

    all_csv_rows: List[Dict[str, str | float]] = []
    per_frame_records: List[Dict[str, Any]] | None = [] if args.per_frame_metrics else None
    processed_sequences = 0
    processed_frame_total = 0
    skipped_sequences: List[str] = []
    sequence_outcomes: List[Dict[str, object]] = []

    dataset_root_str = str(args.dataset)
    dataset_root_path = Path(args.dataset)

    for seq_index, sequence in sequence_plan:
        frames = list(sequence.iter_frames())
        if args.max_frames > 0:
            frames = frames[: args.max_frames]
        frame_count = len(frames)
        if frame_count < 2:
            report(
                f"\nSkipping sequence '{sequence.name}' (index {seq_index}): "
                f"need at least 2 frames but found {frame_count}."
            )
            skipped_sequences.append(sequence.name)
            planned_info = sequence_frame_lookup.get((seq_index, sequence.name), {})
            sequence_outcomes.append(
                {
                    "sequence": sequence.name,
                    "sequence_index": seq_index,
                    "processed": False,
                    "processed_frames": frame_count,
                    "available_frames": planned_info.get("frames"),
                    "planned_frames": planned_info.get("planned_frames"),
                    "skip_reason": "insufficient_frames",
                    "duration_seconds": 0.0,
                    "processed_fps": None,
                    "metrics": [],
                }
            )
            continue

        report(
            f"\n--- Sequence '{sequence.name}' (index {seq_index}, {frame_count} frames) ---"
        )
        report("Processing frames for FCD/HFTE...")
        stabilizer = TemporalStabilizer()
        prev_predictions: Dict[str, np.ndarray | None] = {
            "Per-frame": None,
            ema_label: None,
            "EC-TSS": None,
        }
        fcd_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        hfte_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        eoj_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        phase_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        fcd_hair_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        hfte_hair_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        eoj_hair_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        phase_hair_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        fcd_edge_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        hfte_edge_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        eoj_edge_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        phase_edge_scores: Dict[str, List[float]] = {name: [] for name in prev_predictions}
        ema_state = None
        prev_gray = None
        hair_mask_weight: np.ndarray | None = None
        prev_hair_mask_weight: np.ndarray | None = None
        hair_mask_pixels = 0
        edge_mask_weight: np.ndarray | None = None
        edge_mask_pixels = 0
        hair_mask_pixel_samples: List[int] = []
        edge_mask_pixel_samples: List[int] = []
        hair_mask_coverage_samples: List[float] = []
        edge_mask_coverage_samples: List[float] = []
        occlusion_ratio_samples: List[float] = []
        exposure_drift_samples: List[float] = []
        exposure_drift_hair_samples: List[float] = []
        exposure_drift_edge_samples: List[float] = []
        chroma_drift_samples: List[float] = []
        chroma_drift_hair_samples: List[float] = []
        chroma_drift_edge_samples: List[float] = []
        exposure_chroma_pairs: List[Tuple[float, float]] = []
        exposure_chroma_hair_pairs: List[Tuple[float, float]] = []
        exposure_chroma_edge_pairs: List[Tuple[float, float]] = []
        fcd_calm_threshold = args.fcd_calm_threshold
        fcd_calm_hair_threshold = (
            args.fcd_calm_hair_threshold
            if args.fcd_calm_hair_threshold is not None
            else fcd_calm_threshold
        )
        fcd_calm_edge_threshold = (
            args.fcd_calm_edge_threshold
            if args.fcd_calm_edge_threshold is not None
            else fcd_calm_threshold
        )
        hfte_calm_threshold = args.hfte_calm_threshold
        hfte_calm_hair_threshold = (
            args.hfte_calm_hair_threshold
            if args.hfte_calm_hair_threshold is not None
            else hfte_calm_threshold
        )
        hfte_calm_edge_threshold = (
            args.hfte_calm_edge_threshold
            if args.hfte_calm_edge_threshold is not None
            else hfte_calm_threshold
        )
        exposure_calm_threshold = args.exposure_calm_threshold
        exposure_calm_hair_threshold = (
            args.exposure_calm_hair_threshold
            if args.exposure_calm_hair_threshold is not None
            else exposure_calm_threshold
        )
        exposure_calm_edge_threshold = (
            args.exposure_calm_edge_threshold
            if args.exposure_calm_edge_threshold is not None
            else exposure_calm_threshold
        )
        chroma_calm_threshold = args.chroma_calm_threshold
        chroma_calm_hair_threshold = (
            args.chroma_calm_hair_threshold
            if args.chroma_calm_hair_threshold is not None
            else chroma_calm_threshold
        )
        chroma_calm_edge_threshold = (
            args.chroma_calm_edge_threshold
            if args.chroma_calm_edge_threshold is not None
            else chroma_calm_threshold
        )

        seq_start_time = datetime.now()
        sequence_root = (dataset_root_path / sequence.name).resolve()
        prev_sample: Optional[MattingSample] = None
        prev_luma: Optional[np.ndarray] = None
        prev_chroma: Optional[np.ndarray] = None

        for idx, sample in enumerate(frames):
            print(f"\rFrame {idx + 1}/{frame_count}", end="", flush=True)
            matte = model.predict(sample.image).astype(np.float32)

            pred_perframe = matte.copy()
            if ema_state is None:
                ema_state = matte.copy()
            else:
                ema_state = args.ema_decay * ema_state + (1.0 - args.ema_decay) * matte
            pred_ema = ema_state.copy()
            pred_ectss = stabilizer.stabilize(sample.image, matte)

            predictions = {"Per-frame": pred_perframe, ema_label: pred_ema, "EC-TSS": pred_ectss}
            candidate_mask = hairline_edge_mask(pred_perframe, sample.image)
            if np.any(candidate_mask):
                candidate_mask_f = candidate_mask.astype(np.float32)
                if hair_mask_weight is None or args.hair_mask_mode == "current":
                    hair_mask_weight = candidate_mask_f
                else:
                    existing_binary = hair_mask_weight > 0.3
                    candidate_binary = candidate_mask
                    intersection = float(np.logical_and(existing_binary, candidate_binary).sum())
                    union = float(np.logical_or(existing_binary, candidate_binary).sum() + 1e-6)
                    mask_iou = intersection / union
                    if mask_iou < args.hair_mask_iou_threshold:
                        hair_mask_weight = candidate_mask_f
                    else:
                        blend = np.clip(args.hair_mask_blend, 0.0, 1.0)
                        hair_mask_weight = (
                            (1.0 - blend) * hair_mask_weight + blend * candidate_mask_f
                        )
                hair_mask_pixels = int(np.round(np.clip(hair_mask_weight, 0.0, 1.0).sum()))
            elif args.hair_mask_mode == "current":
                hair_mask_weight = None
                hair_mask_pixels = 0

            edge_mask = boundary_edge_mask(pred_perframe, sample.image)
            if np.any(edge_mask):
                edge_mask_weight = edge_mask.astype(np.float32)
                edge_mask_pixels = int(edge_mask_weight.sum())
            else:
                edge_mask_weight = None
                edge_mask_pixels = 0

            curr_gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            curr_lab = cv2.cvtColor(sample.image, cv2.COLOR_BGR2LAB).astype(np.float32)
            curr_luma = curr_lab[..., 0] / 255.0
            curr_chroma = (curr_lab[..., 1:] - 128.0) / 127.0
            if prev_gray is not None:
                flow = compute_farneback_flow(prev_gray, curr_gray)
                occlusion_weight_for_pair: np.ndarray | None = None
                occlusion_weight_pixels_pair: int | None = None
                occlusion_weight_ratio_pair: float | None = None
                if args.occlusion_gate_metrics:
                    backward_flow = compute_farneback_flow(curr_gray, prev_gray)
                    occlusion_mask_binary = compute_occlusion_mask(
                        flow,
                        backward_flow,
                        args.occlusion_threshold,
                    )
                    occlusion_reliability = flow_occlusion_weight_map(flow, backward_flow)
                    occlusion_weight_for_pair = np.clip(
                        occlusion_mask_binary.astype(np.float32) * occlusion_reliability,
                        0.0,
                        1.0,
                    )
                    occlusion_weight_pixels_pair = int(np.round(float(occlusion_weight_for_pair.sum())))
                    occlusion_weight_ratio_pair = float(occlusion_weight_for_pair.mean())
                    occlusion_ratio_samples.append(occlusion_weight_ratio_pair)
                hair_weight_for_pair = _combine_hair_masks(
                    mode=args.hair_mask_mode,
                    current_mask=hair_mask_weight,
                    previous_mask=prev_hair_mask_weight,
                    flow_forward=flow,
                )
                hair_mask_coverage_pair: float | None = None
                hair_weight_array = (
                    np.clip(hair_weight_for_pair, 0.0, 1.0)
                    if hair_weight_for_pair is not None
                    else None
                )
                if hair_weight_array is not None:
                    hair_weight_sum_pre = float(hair_weight_array.sum())
                    if hair_weight_sum_pre > 0:
                        if occlusion_weight_for_pair is not None:
                            gated_hair_weight = hair_weight_array * occlusion_weight_for_pair
                            hair_mask_coverage_pair = float(gated_hair_weight.sum()) / (
                                hair_weight_sum_pre + 1e-6
                            )
                            hair_weight_array = gated_hair_weight
                        else:
                            hair_mask_coverage_pair = 1.0
                        if hair_mask_coverage_pair is not None:
                            hair_mask_coverage_samples.append(hair_mask_coverage_pair)
                hair_weight_pixels_pair = (
                    int(np.round(hair_weight_array.sum())) if hair_weight_array is not None else None
                )
                if hair_weight_pixels_pair is not None:
                    hair_mask_pixel_samples.append(hair_weight_pixels_pair)
                edge_weight_for_pair = (
                    np.clip(edge_mask_weight, 0.0, 1.0)
                    if edge_mask_weight is not None and np.any(edge_mask_weight)
                    else None
                )
                edge_mask_coverage_pair: float | None = None
                if edge_weight_for_pair is not None:
                    edge_weight_sum_pre = float(edge_weight_for_pair.sum())
                    if edge_weight_sum_pre > 0:
                        if occlusion_weight_for_pair is not None:
                            gated_edge_weight = edge_weight_for_pair * occlusion_weight_for_pair
                            edge_mask_coverage_pair = float(gated_edge_weight.sum()) / (
                                edge_weight_sum_pre + 1e-6
                            )
                            edge_weight_for_pair = gated_edge_weight
                        else:
                            edge_mask_coverage_pair = 1.0
                        if edge_mask_coverage_pair is not None:
                            edge_mask_coverage_samples.append(edge_mask_coverage_pair)
                edge_weight_pixels_pair = (
                    int(np.round(edge_weight_for_pair.sum()))
                    if edge_weight_for_pair is not None
                    else None
                )
                if edge_weight_pixels_pair is not None:
                    edge_mask_pixel_samples.append(edge_weight_pixels_pair)
                exposure_drift_pair: float | None = None
                exposure_drift_hair_pair: float | None = None
                exposure_drift_edge_pair: float | None = None
                chroma_drift_pair: float | None = None
                chroma_drift_hair_pair: float | None = None
                chroma_drift_edge_pair: float | None = None
                if prev_luma is not None:
                    warped_prev_luma = _warp_scalar_with_flow(prev_luma, flow)
                    luma_delta = np.abs(curr_luma - warped_prev_luma)
                    exposure_drift_pair = _weighted_mean(luma_delta, occlusion_weight_for_pair)
                    if exposure_drift_pair is not None:
                        exposure_drift_samples.append(exposure_drift_pair)
                    if hair_weight_array is not None:
                        exposure_drift_hair_pair = _weighted_mean(luma_delta, hair_weight_array)
                        if exposure_drift_hair_pair is not None:
                            exposure_drift_hair_samples.append(exposure_drift_hair_pair)
                    if edge_weight_for_pair is not None:
                        exposure_drift_edge_pair = _weighted_mean(luma_delta, edge_weight_for_pair)
                        if exposure_drift_edge_pair is not None:
                            exposure_drift_edge_samples.append(exposure_drift_edge_pair)
                if prev_chroma is not None:
                    warped_prev_chroma = _warp_scalar_with_flow(prev_chroma, flow)
                    chroma_delta = np.linalg.norm(curr_chroma - warped_prev_chroma, axis=-1)
                    chroma_drift_pair = _weighted_mean(chroma_delta, occlusion_weight_for_pair)
                    if chroma_drift_pair is not None:
                        chroma_drift_samples.append(chroma_drift_pair)
                    if hair_weight_array is not None:
                        chroma_drift_hair_pair = _weighted_mean(chroma_delta, hair_weight_array)
                        if chroma_drift_hair_pair is not None:
                            chroma_drift_hair_samples.append(chroma_drift_hair_pair)
                if edge_weight_for_pair is not None:
                    chroma_drift_edge_pair = _weighted_mean(chroma_delta, edge_weight_for_pair)
                    if chroma_drift_edge_pair is not None:
                        chroma_drift_edge_samples.append(chroma_drift_edge_pair)
                if (
                    exposure_drift_pair is not None
                    and chroma_drift_pair is not None
                ):
                    exposure_chroma_pairs.append(
                        (float(exposure_drift_pair), float(chroma_drift_pair))
                    )
                if (
                    exposure_drift_hair_pair is not None
                    and chroma_drift_hair_pair is not None
                ):
                    exposure_chroma_hair_pairs.append(
                        (float(exposure_drift_hair_pair), float(chroma_drift_hair_pair))
                    )
                if (
                    exposure_drift_edge_pair is not None
                    and chroma_drift_edge_pair is not None
                ):
                    exposure_chroma_edge_pairs.append(
                        (float(exposure_drift_edge_pair), float(chroma_drift_edge_pair))
                    )
                prev_sample_path = str(prev_sample.image_path) if prev_sample is not None else None
                curr_sample_path = str(sample.image_path)
                for name, current_pred in predictions.items():
                    previous_pred = prev_predictions[name]
                    if previous_pred is None:
                        continue
                    global_weight = occlusion_weight_for_pair
                    fcd = flow_compensated_delta(previous_pred, current_pred, flow, weight=global_weight)
                    hfte = high_frequency_temporal_energy(
                        previous_pred,
                        current_pred,
                        flow_forward=flow,
                        weight=global_weight,
                    )
                    eoj = edge_orientation_jitter(
                        previous_pred,
                        current_pred,
                        flow_forward=flow,
                        weight=global_weight,
                    )
                    phase = phase_residual_energy(
                        previous_pred,
                        current_pred,
                        flow_forward=flow,
                        weight=global_weight,
                    )
                    fcd_scores[name].append(fcd)
                    hfte_scores[name].append(hfte)
                    eoj_scores[name].append(eoj)
                    phase_scores[name].append(phase)
                    fcd_hair = None
                    hfte_hair = None
                    eoj_hair = None
                    phase_hair = None
                    if hair_weight_array is not None:
                        fcd_hair = flow_compensated_delta(
                            previous_pred,
                            current_pred,
                            flow,
                            weight=hair_weight_array,
                        )
                        hfte_hair = high_frequency_temporal_energy(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            weight=hair_weight_array,
                        )
                        eoj_hair = edge_orientation_jitter(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            weight=hair_weight_array,
                        )
                        phase_hair = phase_residual_energy(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            hair_mask=hair_weight_array,
                            weight=hair_weight_array,
                        )
                        fcd_hair_scores[name].append(fcd_hair)
                        hfte_hair_scores[name].append(hfte_hair)
                        eoj_hair_scores[name].append(eoj_hair)
                        phase_hair_scores[name].append(phase_hair)
                    fcd_edge = None
                    hfte_edge = None
                    eoj_edge = None
                    phase_edge = None
                    if edge_weight_for_pair is not None:
                        fcd_edge = flow_compensated_delta(
                            previous_pred,
                            current_pred,
                            flow,
                            weight=edge_weight_for_pair,
                        )
                        hfte_edge = high_frequency_temporal_energy(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            weight=edge_weight_for_pair,
                        )
                        eoj_edge = edge_orientation_jitter(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            weight=edge_weight_for_pair,
                        )
                        phase_edge = phase_residual_energy(
                            previous_pred,
                            current_pred,
                            flow_forward=flow,
                            hair_mask=edge_weight_for_pair,
                            weight=edge_weight_for_pair,
                        )
                        fcd_edge_scores[name].append(fcd_edge)
                        hfte_edge_scores[name].append(hfte_edge)
                        eoj_edge_scores[name].append(eoj_edge)
                        phase_edge_scores[name].append(phase_edge)
                    if per_frame_records is not None:
                        per_frame_records.append(
                            {
                                "run_id": run_id,
                                "dataset": dataset_root_str,
                                "dataset_sequence_path": str(sequence_root),
                                "sequence": sequence.name,
                                "sequence_index": seq_index,
                                "pair_index": idx - 1,
                                "frame_prev_index": idx - 1,
                                "frame_curr_index": idx,
                                "frame_prev_path": prev_sample_path,
                                "frame_curr_path": curr_sample_path,
                                "method": name,
                                "fcd": float(fcd),
                                "hfte": float(hfte),
                                "eoj": float(eoj),
                                "phase": float(phase),
                                "fcd_hair": float(fcd_hair) if fcd_hair is not None else None,
                                "hfte_hair": float(hfte_hair) if hfte_hair is not None else None,
                                "eoj_hair": float(eoj_hair) if eoj_hair is not None else None,
                                "phase_hair": float(phase_hair) if phase_hair is not None else None,
                                "hair_mask_pixels": hair_weight_pixels_pair,
                                "hair_mask_coverage": hair_mask_coverage_pair,
                                "fcd_edge": float(fcd_edge) if fcd_edge is not None else None,
                                "hfte_edge": float(hfte_edge) if hfte_edge is not None else None,
                                "eoj_edge": float(eoj_edge) if eoj_edge is not None else None,
                                "phase_edge": float(phase_edge) if phase_edge is not None else None,
                                "edge_mask_pixels": edge_weight_pixels_pair,
                                "edge_mask_coverage": edge_mask_coverage_pair,
                                "occlusion_weight_pixels": occlusion_weight_pixels_pair,
                                "occlusion_weight_ratio": occlusion_weight_ratio_pair,
                                "exposure_drift": exposure_drift_pair,
                                "exposure_drift_hair": exposure_drift_hair_pair,
                                "exposure_drift_edge": exposure_drift_edge_pair,
                                "chroma_drift": chroma_drift_pair,
                                "chroma_drift_hair": chroma_drift_hair_pair,
                                "chroma_drift_edge": chroma_drift_edge_pair,
                            }
                        )

            prev_gray = curr_gray
            prev_luma = curr_luma
            prev_chroma = curr_chroma
            prev_hair_mask_weight = (
                hair_mask_weight.copy() if hair_mask_weight is not None else None
            )
            for name, pred in predictions.items():
                prev_predictions[name] = pred.copy()
            prev_sample = sample

        print()  # ensure newline after progress counter

        occlusion_mean_ratio = (
            float(np.mean(occlusion_ratio_samples)) if occlusion_ratio_samples else None
        )
        hair_mask_pixels_mean = (
            float(np.mean(hair_mask_pixel_samples)) if hair_mask_pixel_samples else None
        )
        hair_mask_coverage_mean = (
            float(np.mean(hair_mask_coverage_samples)) if hair_mask_coverage_samples else None
        )
        edge_mask_pixels_mean = (
            float(np.mean(edge_mask_pixel_samples)) if edge_mask_pixel_samples else None
        )
        edge_mask_coverage_mean = (
            float(np.mean(edge_mask_coverage_samples)) if edge_mask_coverage_samples else None
        )
        exposure_drift_mean = (
            float(np.mean(exposure_drift_samples)) if exposure_drift_samples else None
        )
        exposure_drift_p95 = (
            _finite_percentile(exposure_drift_samples, 95.0) if exposure_drift_samples else None
        )
        exposure_drift_burst = _burst_ratio(exposure_drift_p95, exposure_drift_mean)
        exposure_drift_hair_mean = (
            float(np.mean(exposure_drift_hair_samples)) if exposure_drift_hair_samples else None
        )
        exposure_drift_hair_p95 = (
            _finite_percentile(exposure_drift_hair_samples, 95.0)
            if exposure_drift_hair_samples
            else None
        )
        exposure_drift_hair_burst = _burst_ratio(
            exposure_drift_hair_p95, exposure_drift_hair_mean
        )
        exposure_drift_edge_mean = (
            float(np.mean(exposure_drift_edge_samples)) if exposure_drift_edge_samples else None
        )
        exposure_drift_edge_p95 = (
            _finite_percentile(exposure_drift_edge_samples, 95.0)
            if exposure_drift_edge_samples
            else None
        )
        exposure_drift_edge_burst = _burst_ratio(
            exposure_drift_edge_p95, exposure_drift_edge_mean
        )
        exposure_drift_calm_ratio = _calm_ratio(
            exposure_drift_samples, exposure_calm_threshold
        )
        exposure_drift_hair_calm_ratio = _calm_ratio(
            exposure_drift_hair_samples, exposure_calm_hair_threshold
        )
        exposure_drift_edge_calm_ratio = _calm_ratio(
            exposure_drift_edge_samples, exposure_calm_edge_threshold
        )
        (
            exposure_drift_calm_longest,
            exposure_drift_calm_mean_streak,
        ) = _calm_streak_stats(exposure_drift_samples, exposure_calm_threshold)
        (
            exposure_drift_hair_calm_longest,
            exposure_drift_hair_calm_mean_streak,
        ) = _calm_streak_stats(
            exposure_drift_hair_samples, exposure_calm_hair_threshold
        )
        (
            exposure_drift_edge_calm_longest,
            exposure_drift_edge_calm_mean_streak,
        ) = _calm_streak_stats(
            exposure_drift_edge_samples, exposure_calm_edge_threshold
        )
        chroma_drift_mean = (
            float(np.mean(chroma_drift_samples)) if chroma_drift_samples else None
        )
        chroma_drift_p95 = (
            _finite_percentile(chroma_drift_samples, 95.0) if chroma_drift_samples else None
        )
        chroma_drift_burst = _burst_ratio(chroma_drift_p95, chroma_drift_mean)
        chroma_drift_hair_mean = (
            float(np.mean(chroma_drift_hair_samples)) if chroma_drift_hair_samples else None
        )
        chroma_drift_hair_p95 = (
            _finite_percentile(chroma_drift_hair_samples, 95.0)
            if chroma_drift_hair_samples
            else None
        )
        chroma_drift_hair_burst = _burst_ratio(
            chroma_drift_hair_p95, chroma_drift_hair_mean
        )
        chroma_drift_edge_mean = (
            float(np.mean(chroma_drift_edge_samples)) if chroma_drift_edge_samples else None
        )
        chroma_drift_edge_p95 = (
            _finite_percentile(chroma_drift_edge_samples, 95.0)
            if chroma_drift_edge_samples
            else None
        )
        chroma_drift_edge_burst = _burst_ratio(
            chroma_drift_edge_p95, chroma_drift_edge_mean
        )
        chroma_drift_calm_ratio = _calm_ratio(
            chroma_drift_samples, chroma_calm_threshold
        )
        chroma_drift_hair_calm_ratio = _calm_ratio(
            chroma_drift_hair_samples, chroma_calm_hair_threshold
        )
        chroma_drift_edge_calm_ratio = _calm_ratio(
            chroma_drift_edge_samples, chroma_calm_edge_threshold
        )
        (
            chroma_drift_calm_longest,
            chroma_drift_calm_mean_streak,
        ) = _calm_streak_stats(chroma_drift_samples, chroma_calm_threshold)
        (
            chroma_drift_hair_calm_longest,
            chroma_drift_hair_calm_mean_streak,
        ) = _calm_streak_stats(
            chroma_drift_hair_samples, chroma_calm_hair_threshold
        )
        (
            chroma_drift_edge_calm_longest,
            chroma_drift_edge_calm_mean_streak,
        ) = _calm_streak_stats(
            chroma_drift_edge_samples, chroma_calm_edge_threshold
        )
        exposure_chroma_corr = _paired_correlation(exposure_chroma_pairs)
        exposure_chroma_hair_corr = _paired_correlation(exposure_chroma_hair_pairs)
        exposure_chroma_edge_corr = _paired_correlation(exposure_chroma_edge_pairs)
        per_sequence_metrics: List[Dict[str, object]] = []
        for name in ["Per-frame", ema_label, "EC-TSS"]:
            fcd_list = fcd_scores[name]
            hfte_list = hfte_scores[name]
            eoj_list = eoj_scores[name]
            phase_list = phase_scores[name]
            if not fcd_list:
                report(f"{name:12s}: insufficient data (need >=2 frames)")
                continue
            fcd_mean = float(np.mean(fcd_list))
            hfte_mean = float(np.mean(hfte_list))
            eoj_mean = float(np.mean(eoj_list))
            phase_mean = float(np.mean(phase_list))
            fcd_p95 = _finite_percentile(fcd_list, 95.0)
            hfte_p95 = _finite_percentile(hfte_list, 95.0)
            eoj_p95 = _finite_percentile(eoj_list, 95.0)
            phase_p95 = _finite_percentile(phase_list, 95.0)
            fcd_burst = _burst_ratio(fcd_p95, fcd_mean)
            hfte_burst = _burst_ratio(hfte_p95, hfte_mean)
            eoj_burst = _burst_ratio(eoj_p95, eoj_mean)
            phase_burst = _burst_ratio(phase_p95, phase_mean)
            hair_pairs = len(fcd_hair_scores[name])
            fcd_hair_mean = (
                float(np.mean(fcd_hair_scores[name])) if hair_pairs > 0 else None
            )
            hfte_hair_mean = (
                float(np.mean(hfte_hair_scores[name])) if hair_pairs > 0 else None
            )
            eoj_hair_mean = (
                float(np.mean(eoj_hair_scores[name])) if hair_pairs > 0 else None
            )
            phase_hair_mean = (
                float(np.mean(phase_hair_scores[name])) if hair_pairs > 0 else None
            )
            fcd_hair_p95 = (
                _finite_percentile(fcd_hair_scores[name], 95.0) if hair_pairs > 0 else None
            )
            hfte_hair_p95 = (
                _finite_percentile(hfte_hair_scores[name], 95.0) if hair_pairs > 0 else None
            )
            eoj_hair_p95 = (
                _finite_percentile(eoj_hair_scores[name], 95.0) if hair_pairs > 0 else None
            )
            phase_hair_p95 = (
                _finite_percentile(phase_hair_scores[name], 95.0) if hair_pairs > 0 else None
            )
            fcd_hair_burst = _burst_ratio(fcd_hair_p95, fcd_hair_mean)
            hfte_hair_burst = _burst_ratio(hfte_hair_p95, hfte_hair_mean)
            eoj_hair_burst = _burst_ratio(eoj_hair_p95, eoj_hair_mean)
            phase_hair_burst = _burst_ratio(phase_hair_p95, phase_hair_mean)
            edge_pairs = len(fcd_edge_scores[name])
            fcd_edge_mean = (
                float(np.mean(fcd_edge_scores[name])) if edge_pairs > 0 else None
            )
            hfte_edge_mean = (
                float(np.mean(hfte_edge_scores[name])) if edge_pairs > 0 else None
            )
            eoj_edge_mean = (
                float(np.mean(eoj_edge_scores[name])) if edge_pairs > 0 else None
            )
            phase_edge_mean = (
                float(np.mean(phase_edge_scores[name])) if edge_pairs > 0 else None
            )
            fcd_edge_p95 = (
                _finite_percentile(fcd_edge_scores[name], 95.0) if edge_pairs > 0 else None
            )
            hfte_edge_p95 = (
                _finite_percentile(hfte_edge_scores[name], 95.0) if edge_pairs > 0 else None
            )
            eoj_edge_p95 = (
                _finite_percentile(eoj_edge_scores[name], 95.0) if edge_pairs > 0 else None
            )
            phase_edge_p95 = (
                _finite_percentile(phase_edge_scores[name], 95.0) if edge_pairs > 0 else None
            )
            fcd_edge_burst = _burst_ratio(fcd_edge_p95, fcd_edge_mean)
            hfte_edge_burst = _burst_ratio(hfte_edge_p95, hfte_edge_mean)
            eoj_edge_burst = _burst_ratio(eoj_edge_p95, eoj_edge_mean)
            phase_edge_burst = _burst_ratio(phase_edge_p95, phase_edge_mean)
            fcd_hair_ratio = _safe_ratio(fcd_hair_mean, fcd_mean)
            hfte_hair_ratio = _safe_ratio(hfte_hair_mean, hfte_mean)
            eoj_hair_ratio = _safe_ratio(eoj_hair_mean, eoj_mean)
            phase_hair_ratio = _safe_ratio(phase_hair_mean, phase_mean)
            fcd_edge_ratio = _safe_ratio(fcd_edge_mean, fcd_mean)
            hfte_edge_ratio = _safe_ratio(hfte_edge_mean, hfte_mean)
            eoj_edge_ratio = _safe_ratio(eoj_edge_mean, eoj_mean)
            phase_edge_ratio = _safe_ratio(phase_edge_mean, phase_mean)
            fcd_calm_ratio = _calm_ratio(fcd_list, fcd_calm_threshold)
            hfte_calm_ratio = _calm_ratio(hfte_list, hfte_calm_threshold)
            fcd_hair_calm_ratio = _calm_ratio(fcd_hair_scores[name], fcd_calm_hair_threshold)
            hfte_hair_calm_ratio = _calm_ratio(hfte_hair_scores[name], hfte_calm_hair_threshold)
            fcd_edge_calm_ratio = _calm_ratio(fcd_edge_scores[name], fcd_calm_edge_threshold)
            hfte_edge_calm_ratio = _calm_ratio(hfte_edge_scores[name], hfte_calm_edge_threshold)
            (
                fcd_calm_longest,
                fcd_calm_mean_streak,
            ) = _calm_streak_stats(fcd_list, fcd_calm_threshold)
            (
                hfte_calm_longest,
                hfte_calm_mean_streak,
            ) = _calm_streak_stats(hfte_list, hfte_calm_threshold)
            (
                fcd_hair_calm_longest,
                fcd_hair_calm_mean_streak,
            ) = _calm_streak_stats(fcd_hair_scores[name], fcd_calm_hair_threshold)
            (
                hfte_hair_calm_longest,
                hfte_hair_calm_mean_streak,
            ) = _calm_streak_stats(hfte_hair_scores[name], hfte_calm_hair_threshold)
            (
                fcd_edge_calm_longest,
                fcd_edge_calm_mean_streak,
            ) = _calm_streak_stats(fcd_edge_scores[name], fcd_calm_edge_threshold)
            (
                hfte_edge_calm_longest,
                hfte_edge_calm_mean_streak,
            ) = _calm_streak_stats(hfte_edge_scores[name], hfte_calm_edge_threshold)
            hair_hotspot = _hotspot_stats(
                fcd_hair_scores[name],
                args.hair_hotspot_threshold,
                coverage=hair_mask_coverage_samples if hair_mask_coverage_samples else None,
                min_coverage=args.hotspot_min_coverage,
            )
            edge_hotspot = _hotspot_stats(
                fcd_edge_scores[name],
                args.edge_hotspot_threshold,
                coverage=edge_mask_coverage_samples if edge_mask_coverage_samples else None,
                min_coverage=args.hotspot_min_coverage,
            )
            fcd_tail_suffix = ""
            if fcd_p95 is not None:
                tail_bits = [f"p95={fcd_p95:.6f}"]
                if fcd_burst is not None:
                    tail_bits.append(f"burst={fcd_burst:.2f}")
                if fcd_calm_ratio is not None:
                    tail_bits.append(f"calm={fcd_calm_ratio:.2f}")
                if fcd_calm_longest is not None:
                    tail_bits.append(f"calm_run={int(fcd_calm_longest)}")
                if fcd_calm_mean_streak is not None:
                    tail_bits.append(f"calm_mean={fcd_calm_mean_streak:.2f}")
                fcd_tail_suffix = f" ({', '.join(tail_bits)})"
            hfte_tail_suffix = ""
            if hfte_p95 is not None:
                tail_bits = [f"p95={hfte_p95:.6f}"]
                if hfte_burst is not None:
                    tail_bits.append(f"burst={hfte_burst:.2f}")
                if hfte_calm_ratio is not None:
                    tail_bits.append(f"calm={hfte_calm_ratio:.2f}")
                if hfte_calm_longest is not None:
                    tail_bits.append(f"calm_run={int(hfte_calm_longest)}")
                if hfte_calm_mean_streak is not None:
                    tail_bits.append(f"calm_mean={hfte_calm_mean_streak:.2f}")
                hfte_tail_suffix = f" ({', '.join(tail_bits)})"
            eoj_tail_suffix = ""
            if eoj_p95 is not None:
                tail_bits = [f"p95={eoj_p95:.6f}"]
                if eoj_burst is not None:
                    tail_bits.append(f"burst={eoj_burst:.2f}")
                eoj_tail_suffix = f" ({', '.join(tail_bits)})"
            phase_tail_suffix = ""
            if phase_p95 is not None:
                tail_bits = [f"p95={phase_p95:.6f}"]
                if phase_burst is not None:
                    tail_bits.append(f"burst={phase_burst:.2f}")
                phase_tail_suffix = f" ({', '.join(tail_bits)})"
            hair_suffix = ""
            if (
                fcd_hair_mean is not None
                and hfte_hair_mean is not None
                and phase_hair_mean is not None
            ):
                hair_tail_bits = []
                if fcd_hair_p95 is not None:
                    hair_tail_bits.append(f"FCD_p95={fcd_hair_p95:.6f}")
                if fcd_hair_burst is not None:
                    hair_tail_bits.append(f"FCD_burst={fcd_hair_burst:.2f}")
                if fcd_hair_ratio is not None:
                    hair_tail_bits.append(f"FCD_ratio={fcd_hair_ratio:.2f}")
                if fcd_hair_calm_ratio is not None:
                    hair_tail_bits.append(f"FCD_calm={fcd_hair_calm_ratio:.2f}")
                if fcd_hair_calm_longest is not None:
                    hair_tail_bits.append(f"FCD_calm_run={int(fcd_hair_calm_longest)}")
                if fcd_hair_calm_mean_streak is not None:
                    hair_tail_bits.append(
                        f"FCD_calm_mean={fcd_hair_calm_mean_streak:.2f}"
                    )
                if hfte_hair_p95 is not None:
                    hair_tail_bits.append(f"HFTE_p95={hfte_hair_p95:.6f}")
                if hfte_hair_burst is not None:
                    hair_tail_bits.append(f"HFTE_burst={hfte_hair_burst:.2f}")
                if hfte_hair_ratio is not None:
                    hair_tail_bits.append(f"HFTE_ratio={hfte_hair_ratio:.2f}")
                if hfte_hair_calm_ratio is not None:
                    hair_tail_bits.append(f"HFTE_calm={hfte_hair_calm_ratio:.2f}")
                if hfte_hair_calm_longest is not None:
                    hair_tail_bits.append(f"HFTE_calm_run={int(hfte_hair_calm_longest)}")
                if hfte_hair_calm_mean_streak is not None:
                    hair_tail_bits.append(
                        f"HFTE_calm_mean={hfte_hair_calm_mean_streak:.2f}"
                    )
                if eoj_hair_mean is not None:
                    hair_tail_bits.append(f"EOJ={eoj_hair_mean:.6f}")
                if eoj_hair_p95 is not None:
                    hair_tail_bits.append(f"EOJ_p95={eoj_hair_p95:.6f}")
                if eoj_hair_burst is not None:
                    hair_tail_bits.append(f"EOJ_burst={eoj_hair_burst:.2f}")
                if eoj_hair_ratio is not None:
                    hair_tail_bits.append(f"EOJ_ratio={eoj_hair_ratio:.2f}")
                if phase_hair_mean is not None:
                    hair_tail_bits.append(f"PHASE={phase_hair_mean:.6f}")
                if phase_hair_p95 is not None:
                    hair_tail_bits.append(f"PHASE_p95={phase_hair_p95:.6f}")
                if phase_hair_burst is not None:
                    hair_tail_bits.append(f"PHASE_burst={phase_hair_burst:.2f}")
                if phase_hair_ratio is not None:
                    hair_tail_bits.append(f"PHASE_ratio={phase_hair_ratio:.2f}")
                tail_annotation = f" ({', '.join(hair_tail_bits)})" if hair_tail_bits else ""
                hair_suffix = (
                    " | Hair-edge: "
                    f"FCD={fcd_hair_mean:.6f}  HFTE={hfte_hair_mean:.6f}  "
                    f"EOJ={eoj_hair_mean:.6f}  PHASE={phase_hair_mean:.6f}{tail_annotation}"
                )
            edge_suffix = ""
            if (
                fcd_edge_mean is not None
                and hfte_edge_mean is not None
                and phase_edge_mean is not None
            ):
                edge_tail_bits = []
                if fcd_edge_p95 is not None:
                    edge_tail_bits.append(f"FCD_p95={fcd_edge_p95:.6f}")
                if fcd_edge_burst is not None:
                    edge_tail_bits.append(f"FCD_burst={fcd_edge_burst:.2f}")
                if fcd_edge_ratio is not None:
                    edge_tail_bits.append(f"FCD_ratio={fcd_edge_ratio:.2f}")
                if fcd_edge_calm_ratio is not None:
                    edge_tail_bits.append(f"FCD_calm={fcd_edge_calm_ratio:.2f}")
                if fcd_edge_calm_longest is not None:
                    edge_tail_bits.append(f"FCD_calm_run={int(fcd_edge_calm_longest)}")
                if fcd_edge_calm_mean_streak is not None:
                    edge_tail_bits.append(
                        f"FCD_calm_mean={fcd_edge_calm_mean_streak:.2f}"
                    )
                if hfte_edge_p95 is not None:
                    edge_tail_bits.append(f"HFTE_p95={hfte_edge_p95:.6f}")
                if hfte_edge_burst is not None:
                    edge_tail_bits.append(f"HFTE_burst={hfte_edge_burst:.2f}")
                if hfte_edge_ratio is not None:
                    edge_tail_bits.append(f"HFTE_ratio={hfte_edge_ratio:.2f}")
                if hfte_edge_calm_ratio is not None:
                    edge_tail_bits.append(f"HFTE_calm={hfte_edge_calm_ratio:.2f}")
                if hfte_edge_calm_longest is not None:
                    edge_tail_bits.append(f"HFTE_calm_run={int(hfte_edge_calm_longest)}")
                if hfte_edge_calm_mean_streak is not None:
                    edge_tail_bits.append(
                        f"HFTE_calm_mean={hfte_edge_calm_mean_streak:.2f}"
                    )
                if eoj_edge_mean is not None:
                    edge_tail_bits.append(f"EOJ={eoj_edge_mean:.6f}")
                if eoj_edge_p95 is not None:
                    edge_tail_bits.append(f"EOJ_p95={eoj_edge_p95:.6f}")
                if eoj_edge_burst is not None:
                    edge_tail_bits.append(f"EOJ_burst={eoj_edge_burst:.2f}")
                if eoj_edge_ratio is not None:
                    edge_tail_bits.append(f"EOJ_ratio={eoj_edge_ratio:.2f}")
                if phase_edge_mean is not None:
                    edge_tail_bits.append(f"PHASE={phase_edge_mean:.6f}")
                if phase_edge_p95 is not None:
                    edge_tail_bits.append(f"PHASE_p95={phase_edge_p95:.6f}")
                if phase_edge_burst is not None:
                    edge_tail_bits.append(f"PHASE_burst={phase_edge_burst:.2f}")
                if phase_edge_ratio is not None:
                    edge_tail_bits.append(f"PHASE_ratio={phase_edge_ratio:.2f}")
                edge_tail_annotation = (
                    f" ({', '.join(edge_tail_bits)})" if edge_tail_bits else ""
                )
                edge_suffix = (
                    " | Boundary-edge: "
                    f"FCD={fcd_edge_mean:.6f}  HFTE={hfte_edge_mean:.6f}  "
                    f"EOJ={eoj_edge_mean:.6f}  PHASE={phase_edge_mean:.6f}{edge_tail_annotation}"
                )
            report(
                f"{name:12s}: FCD={fcd_mean:.6f}{fcd_tail_suffix}  "
                f"HFTE={hfte_mean:.6f}{hfte_tail_suffix}  "
                f"EOJ={eoj_mean:.6f}{eoj_tail_suffix}  "
                f"PHASE={phase_mean:.6f}{phase_tail_suffix}"
                f"{hair_suffix}{edge_suffix}"
            )
            per_sequence_metrics.append(
                {
                    "method": name,
                    "fcd_mean": fcd_mean,
                    "fcd_p95": fcd_p95,
                    "fcd_burst": fcd_burst,
                    "hfte_mean": hfte_mean,
                    "hfte_p95": hfte_p95,
                    "hfte_burst": hfte_burst,
                    "eoj_mean": eoj_mean,
                    "eoj_p95": eoj_p95,
                    "eoj_burst": eoj_burst,
                    "phase_mean": phase_mean,
                    "phase_p95": phase_p95,
                    "phase_burst": phase_burst,
                    "fcd_hair_mean": fcd_hair_mean,
                    "hfte_hair_mean": hfte_hair_mean,
                    "eoj_hair_mean": eoj_hair_mean,
                    "phase_hair_mean": phase_hair_mean,
                    "fcd_hair_p95": fcd_hair_p95,
                    "fcd_hair_burst": fcd_hair_burst,
                    "fcd_hair_ratio": fcd_hair_ratio,
                    "hfte_hair_p95": hfte_hair_p95,
                    "hfte_hair_burst": hfte_hair_burst,
                    "hfte_hair_ratio": hfte_hair_ratio,
                    "eoj_hair_p95": eoj_hair_p95,
                    "eoj_hair_burst": eoj_hair_burst,
                    "eoj_hair_ratio": eoj_hair_ratio,
                    "phase_hair_p95": phase_hair_p95,
                    "phase_hair_burst": phase_hair_burst,
                    "phase_hair_ratio": phase_hair_ratio,
                    "fcd_edge_mean": fcd_edge_mean,
                    "hfte_edge_mean": hfte_edge_mean,
                    "eoj_edge_mean": eoj_edge_mean,
                    "phase_edge_mean": phase_edge_mean,
                    "fcd_edge_p95": fcd_edge_p95,
                    "fcd_edge_burst": fcd_edge_burst,
                    "fcd_edge_ratio": fcd_edge_ratio,
                    "hfte_edge_p95": hfte_edge_p95,
                    "hfte_edge_burst": hfte_edge_burst,
                    "hfte_edge_ratio": hfte_edge_ratio,
                    "eoj_edge_p95": eoj_edge_p95,
                    "eoj_edge_burst": eoj_edge_burst,
                    "eoj_edge_ratio": eoj_edge_ratio,
                    "phase_edge_p95": phase_edge_p95,
                    "phase_edge_burst": phase_edge_burst,
                    "phase_edge_ratio": phase_edge_ratio,
                    "fcd_calm_ratio": fcd_calm_ratio,
                    "hfte_calm_ratio": hfte_calm_ratio,
                    "fcd_hair_calm_ratio": fcd_hair_calm_ratio,
                    "hfte_hair_calm_ratio": hfte_hair_calm_ratio,
                    "fcd_edge_calm_ratio": fcd_edge_calm_ratio,
                    "hfte_edge_calm_ratio": hfte_edge_calm_ratio,
                    "fcd_calm_longest": fcd_calm_longest,
                    "fcd_calm_mean_streak": fcd_calm_mean_streak,
                    "hfte_calm_longest": hfte_calm_longest,
                    "hfte_calm_mean_streak": hfte_calm_mean_streak,
                    "fcd_hair_calm_longest": fcd_hair_calm_longest,
                    "fcd_hair_calm_mean_streak": fcd_hair_calm_mean_streak,
                    "hfte_hair_calm_longest": hfte_hair_calm_longest,
                    "hfte_hair_calm_mean_streak": hfte_hair_calm_mean_streak,
                    "fcd_edge_calm_longest": fcd_edge_calm_longest,
                    "fcd_edge_calm_mean_streak": fcd_edge_calm_mean_streak,
                    "hfte_edge_calm_longest": hfte_edge_calm_longest,
                    "hfte_edge_calm_mean_streak": hfte_edge_calm_mean_streak,
                    "fcd_calm_longest": fcd_calm_longest,
                    "fcd_calm_mean_streak": fcd_calm_mean_streak,
                    "hfte_calm_longest": hfte_calm_longest,
                    "hfte_calm_mean_streak": hfte_calm_mean_streak,
                    "fcd_hair_calm_longest": fcd_hair_calm_longest,
                    "fcd_hair_calm_mean_streak": fcd_hair_calm_mean_streak,
                    "hfte_hair_calm_longest": hfte_hair_calm_longest,
                    "hfte_hair_calm_mean_streak": hfte_hair_calm_mean_streak,
                    "fcd_edge_calm_longest": fcd_edge_calm_longest,
                    "fcd_edge_calm_mean_streak": fcd_edge_calm_mean_streak,
                    "hfte_edge_calm_longest": hfte_edge_calm_longest,
                    "hfte_edge_calm_mean_streak": hfte_edge_calm_mean_streak,
                    "frame_pairs": len(fcd_list),
                    "frame_pairs_hair": hair_pairs,
                    "frame_pairs_edge": edge_pairs,
                    "fcd_hair_hotspot_ratio": hair_hotspot["ratio"],
                    "fcd_hair_hotspot_longest": hair_hotspot["longest"],
                    "fcd_hair_hotspot_mean_span": hair_hotspot["mean_span"],
                    "fcd_hair_hotspot_count": hair_hotspot["count"],
                    "hair_hotspot_coverage_mean": hair_hotspot["coverage"],
                    "fcd_edge_hotspot_ratio": edge_hotspot["ratio"],
                    "fcd_edge_hotspot_longest": edge_hotspot["longest"],
                    "fcd_edge_hotspot_mean_span": edge_hotspot["mean_span"],
                    "fcd_edge_hotspot_count": edge_hotspot["count"],
                    "edge_hotspot_coverage_mean": edge_hotspot["coverage"],
                    "exposure_calm_ratio": exposure_drift_calm_ratio,
                    "exposure_hair_calm_ratio": exposure_drift_hair_calm_ratio,
                    "exposure_edge_calm_ratio": exposure_drift_edge_calm_ratio,
                    "exposure_calm_longest": exposure_drift_calm_longest,
                    "exposure_calm_mean_streak": exposure_drift_calm_mean_streak,
                    "exposure_hair_calm_longest": exposure_drift_hair_calm_longest,
                    "exposure_hair_calm_mean_streak": exposure_drift_hair_calm_mean_streak,
                    "exposure_edge_calm_longest": exposure_drift_edge_calm_longest,
                    "exposure_edge_calm_mean_streak": exposure_drift_edge_calm_mean_streak,
                    "chroma_calm_longest": chroma_drift_calm_longest,
                    "chroma_calm_mean_streak": chroma_drift_calm_mean_streak,
                    "chroma_hair_calm_longest": chroma_drift_hair_calm_longest,
                    "chroma_hair_calm_mean_streak": chroma_drift_hair_calm_mean_streak,
                    "chroma_edge_calm_longest": chroma_drift_edge_calm_longest,
                    "chroma_edge_calm_mean_streak": chroma_drift_edge_calm_mean_streak,
                }
            )
        exposure_summary_bits: List[str] = []
        if exposure_drift_mean is not None:
            tail_bits = [f"mean={exposure_drift_mean:.6f}"]
            if exposure_drift_p95 is not None:
                tail_bits.append(f"p95={exposure_drift_p95:.6f}")
            if exposure_drift_burst is not None:
                tail_bits.append(f"burst={exposure_drift_burst:.2f}")
            exposure_summary_bits.append("Global " + ", ".join(tail_bits))
        if exposure_drift_hair_mean is not None:
            tail_bits = [f"mean={exposure_drift_hair_mean:.6f}"]
            if exposure_drift_hair_p95 is not None:
                tail_bits.append(f"p95={exposure_drift_hair_p95:.6f}")
            if exposure_drift_hair_burst is not None:
                tail_bits.append(f"burst={exposure_drift_hair_burst:.2f}")
            exposure_summary_bits.append("Hair " + ", ".join(tail_bits))
        if exposure_drift_edge_mean is not None:
            tail_bits = [f"mean={exposure_drift_edge_mean:.6f}"]
            if exposure_drift_edge_p95 is not None:
                tail_bits.append(f"p95={exposure_drift_edge_p95:.6f}")
            if exposure_drift_edge_burst is not None:
                tail_bits.append(f"burst={exposure_drift_edge_burst:.2f}")
            exposure_summary_bits.append("Boundary " + ", ".join(tail_bits))
        if exposure_summary_bits:
            report("Exposure drift (LAB L-channel, flow-compensated): " + " | ".join(exposure_summary_bits))
        exposure_calm_summary_bits: List[str] = []
        if exposure_drift_calm_ratio is not None:
            calm_bits = [f"ratio={exposure_drift_calm_ratio:.2f}"]
            if exposure_drift_calm_longest is not None:
                calm_bits.append(f"longest={int(exposure_drift_calm_longest)}")
            if exposure_drift_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={exposure_drift_calm_mean_streak:.2f}")
            exposure_calm_summary_bits.append("Global " + ", ".join(calm_bits))
        if exposure_drift_hair_calm_ratio is not None:
            calm_bits = [f"ratio={exposure_drift_hair_calm_ratio:.2f}"]
            if exposure_drift_hair_calm_longest is not None:
                calm_bits.append(f"longest={int(exposure_drift_hair_calm_longest)}")
            if exposure_drift_hair_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={exposure_drift_hair_calm_mean_streak:.2f}")
            exposure_calm_summary_bits.append("Hair " + ", ".join(calm_bits))
        if exposure_drift_edge_calm_ratio is not None:
            calm_bits = [f"ratio={exposure_drift_edge_calm_ratio:.2f}"]
            if exposure_drift_edge_calm_longest is not None:
                calm_bits.append(f"longest={int(exposure_drift_edge_calm_longest)}")
            if exposure_drift_edge_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={exposure_drift_edge_calm_mean_streak:.2f}")
            exposure_calm_summary_bits.append("Boundary " + ", ".join(calm_bits))
        if exposure_calm_summary_bits:
            report("Exposure calm streaks: " + " | ".join(exposure_calm_summary_bits))
        chroma_summary_bits: List[str] = []
        if chroma_drift_mean is not None:
            tail_bits = [f"mean={chroma_drift_mean:.6f}"]
            if chroma_drift_p95 is not None:
                tail_bits.append(f"p95={chroma_drift_p95:.6f}")
            if chroma_drift_burst is not None:
                tail_bits.append(f"burst={chroma_drift_burst:.2f}")
            chroma_summary_bits.append("Global " + ", ".join(tail_bits))
        if chroma_drift_hair_mean is not None:
            tail_bits = [f"mean={chroma_drift_hair_mean:.6f}"]
            if chroma_drift_hair_p95 is not None:
                tail_bits.append(f"p95={chroma_drift_hair_p95:.6f}")
            if chroma_drift_hair_burst is not None:
                tail_bits.append(f"burst={chroma_drift_hair_burst:.2f}")
            chroma_summary_bits.append("Hair " + ", ".join(tail_bits))
        if chroma_drift_edge_mean is not None:
            tail_bits = [f"mean={chroma_drift_edge_mean:.6f}"]
            if chroma_drift_edge_p95 is not None:
                tail_bits.append(f"p95={chroma_drift_edge_p95:.6f}")
            if chroma_drift_edge_burst is not None:
                tail_bits.append(f"burst={chroma_drift_edge_burst:.2f}")
            chroma_summary_bits.append("Boundary " + ", ".join(tail_bits))
        if chroma_summary_bits:
            report("Chroma drift (LAB a/b channels, flow-compensated): " + " | ".join(chroma_summary_bits))
        chroma_calm_summary_bits: List[str] = []
        if chroma_drift_calm_ratio is not None:
            calm_bits = [f"ratio={chroma_drift_calm_ratio:.2f}"]
            if chroma_drift_calm_longest is not None:
                calm_bits.append(f"longest={int(chroma_drift_calm_longest)}")
            if chroma_drift_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={chroma_drift_calm_mean_streak:.2f}")
            chroma_calm_summary_bits.append("Global " + ", ".join(calm_bits))
        if chroma_drift_hair_calm_ratio is not None:
            calm_bits = [f"ratio={chroma_drift_hair_calm_ratio:.2f}"]
            if chroma_drift_hair_calm_longest is not None:
                calm_bits.append(f"longest={int(chroma_drift_hair_calm_longest)}")
            if chroma_drift_hair_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={chroma_drift_hair_calm_mean_streak:.2f}")
            chroma_calm_summary_bits.append("Hair " + ", ".join(calm_bits))
        if chroma_drift_edge_calm_ratio is not None:
            calm_bits = [f"ratio={chroma_drift_edge_calm_ratio:.2f}"]
            if chroma_drift_edge_calm_longest is not None:
                calm_bits.append(f"longest={int(chroma_drift_edge_calm_longest)}")
            if chroma_drift_edge_calm_mean_streak is not None:
                calm_bits.append(f"mean_streak={chroma_drift_edge_calm_mean_streak:.2f}")
            chroma_calm_summary_bits.append("Boundary " + ", ".join(calm_bits))
        if chroma_calm_summary_bits:
            report("Chroma calm streaks: " + " | ".join(chroma_calm_summary_bits))
        corr_summary_bits: List[str] = []
        if exposure_chroma_corr is not None:
            corr_summary_bits.append(f"Global={exposure_chroma_corr:.3f}")
        if exposure_chroma_hair_corr is not None:
            corr_summary_bits.append(f"Hair={exposure_chroma_hair_corr:.3f}")
        if exposure_chroma_edge_corr is not None:
            corr_summary_bits.append(f"Boundary={exposure_chroma_edge_corr:.3f}")
        if corr_summary_bits:
            report("Luma↔Chroma drift correlation: " + " | ".join(corr_summary_bits))
        all_csv_rows.append(
            {
                    "run_id": run_id,
                    "notes": notes,
                    "dataset": str(args.dataset),
                    "sequence": sequence.name,
                    "sequence_index": seq_index,
                    "frames": frame_count,
                    "frame_pairs": len(fcd_list),
                    "model_type": args.model_type,
                    "model_path": str(args.model),
                    "providers": providers_label,
                    "input_size": input_size_repr,
                    "downsample_ratio": args.downsample_ratio,
                    "method": name,
                    "ema_decay": args.ema_decay if name.startswith("EMA") else "",
                    "fcd": fcd_mean,
                    "fcd_p95": fcd_p95,
                    "fcd_burst": fcd_burst,
                    "hfte": hfte_mean,
                    "hfte_p95": hfte_p95,
                    "hfte_burst": hfte_burst,
                    "eoj": eoj_mean,
                    "eoj_p95": eoj_p95,
                    "eoj_burst": eoj_burst,
                    "phase": phase_mean,
                    "phase_p95": phase_p95,
                    "phase_burst": phase_burst,
                    "fcd_hair": fcd_hair_mean,
                    "fcd_hair_p95": fcd_hair_p95,
                    "fcd_hair_burst": fcd_hair_burst,
                    "fcd_hair_ratio": fcd_hair_ratio,
                    "hfte_hair": hfte_hair_mean,
                    "hfte_hair_p95": hfte_hair_p95,
                    "hfte_hair_burst": hfte_hair_burst,
                    "hfte_hair_ratio": hfte_hair_ratio,
                    "eoj_hair": eoj_hair_mean,
                    "eoj_hair_p95": eoj_hair_p95,
                    "eoj_hair_burst": eoj_hair_burst,
                    "eoj_hair_ratio": eoj_hair_ratio,
                    "phase_hair": phase_hair_mean,
                    "phase_hair_p95": phase_hair_p95,
                    "phase_hair_burst": phase_hair_burst,
                    "phase_hair_ratio": phase_hair_ratio,
                    "frame_pairs_hair": hair_pairs,
                    "fcd_edge": fcd_edge_mean,
                    "fcd_edge_p95": fcd_edge_p95,
                    "fcd_edge_burst": fcd_edge_burst,
                    "fcd_edge_ratio": fcd_edge_ratio,
                    "hfte_edge": hfte_edge_mean,
                    "hfte_edge_p95": hfte_edge_p95,
                    "hfte_edge_burst": hfte_edge_burst,
                    "hfte_edge_ratio": hfte_edge_ratio,
                    "eoj_edge": eoj_edge_mean,
                    "eoj_edge_p95": eoj_edge_p95,
                    "eoj_edge_burst": eoj_edge_burst,
                    "eoj_edge_ratio": eoj_edge_ratio,
                    "phase_edge": phase_edge_mean,
                    "phase_edge_p95": phase_edge_p95,
                    "phase_edge_burst": phase_edge_burst,
                    "phase_edge_ratio": phase_edge_ratio,
                    "frame_pairs_edge": edge_pairs,
                    "hair_mask_pixels": hair_mask_pixels_mean,
                    "hair_mask_coverage": hair_mask_coverage_mean,
                    "edge_mask_pixels": edge_mask_pixels_mean,
                    "edge_mask_coverage": edge_mask_coverage_mean,
                    "fcd_calm_ratio": fcd_calm_ratio,
                    "hfte_calm_ratio": hfte_calm_ratio,
                    "fcd_hair_calm_ratio": fcd_hair_calm_ratio,
                    "hfte_hair_calm_ratio": hfte_hair_calm_ratio,
                    "fcd_edge_calm_ratio": fcd_edge_calm_ratio,
                    "hfte_edge_calm_ratio": hfte_edge_calm_ratio,
                    "fcd_hair_hotspot_ratio": hair_hotspot["ratio"],
                    "fcd_hair_hotspot_longest": hair_hotspot["longest"],
                    "fcd_hair_hotspot_mean_span": hair_hotspot["mean_span"],
                    "fcd_hair_hotspot_count": hair_hotspot["count"],
                    "hair_hotspot_coverage_mean": hair_hotspot["coverage"],
                    "fcd_edge_hotspot_ratio": edge_hotspot["ratio"],
                    "fcd_edge_hotspot_longest": edge_hotspot["longest"],
                    "fcd_edge_hotspot_mean_span": edge_hotspot["mean_span"],
                    "fcd_edge_hotspot_count": edge_hotspot["count"],
                    "edge_hotspot_coverage_mean": edge_hotspot["coverage"],
                    "occlusion_gated": args.occlusion_gate_metrics,
                    "occlusion_threshold": (
                        args.occlusion_threshold if args.occlusion_gate_metrics else None
                    ),
                    "occlusion_mean_ratio": (
                        occlusion_mean_ratio if args.occlusion_gate_metrics else None
                    ),
                    "exposure_drift": exposure_drift_mean,
                    "exposure_drift_p95": exposure_drift_p95,
                    "exposure_drift_burst": exposure_drift_burst,
                    "exposure_drift_hair": exposure_drift_hair_mean,
                    "exposure_drift_hair_p95": exposure_drift_hair_p95,
                    "exposure_drift_hair_burst": exposure_drift_hair_burst,
                    "exposure_drift_edge": exposure_drift_edge_mean,
                    "exposure_drift_edge_p95": exposure_drift_edge_p95,
                    "exposure_drift_edge_burst": exposure_drift_edge_burst,
                    "exposure_calm_ratio": exposure_drift_calm_ratio,
                    "exposure_hair_calm_ratio": exposure_drift_hair_calm_ratio,
                    "exposure_edge_calm_ratio": exposure_drift_edge_calm_ratio,
                    "exposure_calm_longest": exposure_drift_calm_longest,
                    "exposure_calm_mean_streak": exposure_drift_calm_mean_streak,
                    "exposure_hair_calm_longest": exposure_drift_hair_calm_longest,
                    "exposure_hair_calm_mean_streak": exposure_drift_hair_calm_mean_streak,
                    "exposure_edge_calm_longest": exposure_drift_edge_calm_longest,
                    "exposure_edge_calm_mean_streak": exposure_drift_edge_calm_mean_streak,
                    "chroma_drift": chroma_drift_mean,
                    "chroma_drift_p95": chroma_drift_p95,
                    "chroma_drift_burst": chroma_drift_burst,
                    "chroma_drift_hair": chroma_drift_hair_mean,
                    "chroma_drift_hair_p95": chroma_drift_hair_p95,
                    "chroma_drift_hair_burst": chroma_drift_hair_burst,
                    "chroma_drift_edge": chroma_drift_edge_mean,
                    "chroma_drift_edge_p95": chroma_drift_edge_p95,
                    "chroma_drift_edge_burst": chroma_drift_edge_burst,
                    "chroma_calm_ratio": chroma_drift_calm_ratio,
                    "chroma_hair_calm_ratio": chroma_drift_hair_calm_ratio,
                    "chroma_edge_calm_ratio": chroma_drift_edge_calm_ratio,
                    "chroma_calm_longest": chroma_drift_calm_longest,
                    "chroma_calm_mean_streak": chroma_drift_calm_mean_streak,
                    "chroma_hair_calm_longest": chroma_drift_hair_calm_longest,
                    "chroma_hair_calm_mean_streak": chroma_drift_hair_calm_mean_streak,
                    "chroma_edge_calm_longest": chroma_drift_edge_calm_longest,
                    "chroma_edge_calm_mean_streak": chroma_drift_edge_calm_mean_streak,
                    "chroma_drift": chroma_drift_mean,
                    "chroma_drift_p95": chroma_drift_p95,
                    "chroma_drift_burst": chroma_drift_burst,
                    "chroma_drift_hair": chroma_drift_hair_mean,
                    "chroma_drift_hair_p95": chroma_drift_hair_p95,
                    "chroma_drift_hair_burst": chroma_drift_hair_burst,
                    "chroma_drift_edge": chroma_drift_edge_mean,
                    "chroma_drift_edge_p95": chroma_drift_edge_p95,
                    "chroma_drift_edge_burst": chroma_drift_edge_burst,
                    "chroma_calm_ratio": chroma_drift_calm_ratio,
                    "chroma_hair_calm_ratio": chroma_drift_hair_calm_ratio,
                    "chroma_edge_calm_ratio": chroma_drift_edge_calm_ratio,
                }
            )
        processed_sequences += 1
        processed_frame_total += frame_count
        seq_duration = (datetime.now() - seq_start_time).total_seconds()
        planned_info = sequence_frame_lookup.get((seq_index, sequence.name), {})
        sequence_outcomes.append(
            {
                "sequence": sequence.name,
                "sequence_index": seq_index,
                "processed": True,
                "processed_frames": frame_count,
                "available_frames": planned_info.get("frames"),
                "planned_frames": planned_info.get("planned_frames"),
                "skip_reason": None,
                "duration_seconds": seq_duration,
                "processed_fps": (frame_count / seq_duration) if seq_duration > 0 else None,
                "metrics": per_sequence_metrics,
                "occlusion_mean_ratio": (
                    occlusion_mean_ratio if args.occlusion_gate_metrics else None
                ),
                "hair_mask_pixels_mean": hair_mask_pixels_mean,
                "hair_mask_coverage_mean": hair_mask_coverage_mean,
                "edge_mask_pixels_mean": edge_mask_pixels_mean,
                "edge_mask_coverage_mean": edge_mask_coverage_mean,
                "exposure_drift_mean": exposure_drift_mean,
                "exposure_drift_p95": exposure_drift_p95,
                "exposure_drift_burst": exposure_drift_burst,
                "exposure_drift_hair_mean": exposure_drift_hair_mean,
                "exposure_drift_hair_p95": exposure_drift_hair_p95,
                "exposure_drift_hair_burst": exposure_drift_hair_burst,
                "exposure_drift_edge_mean": exposure_drift_edge_mean,
                "exposure_drift_edge_p95": exposure_drift_edge_p95,
                "exposure_drift_edge_burst": exposure_drift_edge_burst,
                "exposure_calm_ratio": exposure_drift_calm_ratio,
                "exposure_hair_calm_ratio": exposure_drift_hair_calm_ratio,
                "exposure_edge_calm_ratio": exposure_drift_edge_calm_ratio,
                "exposure_calm_longest": exposure_drift_calm_longest,
                "exposure_calm_mean_streak": exposure_drift_calm_mean_streak,
                "exposure_hair_calm_longest": exposure_drift_hair_calm_longest,
                "exposure_hair_calm_mean_streak": exposure_drift_hair_calm_mean_streak,
                "exposure_edge_calm_longest": exposure_drift_edge_calm_longest,
                "exposure_edge_calm_mean_streak": exposure_drift_edge_calm_mean_streak,
                "chroma_drift_mean": chroma_drift_mean,
                "chroma_drift_p95": chroma_drift_p95,
                "chroma_drift_burst": chroma_drift_burst,
                "chroma_drift_hair_mean": chroma_drift_hair_mean,
                "chroma_drift_hair_p95": chroma_drift_hair_p95,
                "chroma_drift_hair_burst": chroma_drift_hair_burst,
                "chroma_drift_edge_mean": chroma_drift_edge_mean,
                "chroma_drift_edge_p95": chroma_drift_edge_p95,
                "chroma_drift_edge_burst": chroma_drift_edge_burst,
                "chroma_calm_ratio": chroma_drift_calm_ratio,
                "chroma_hair_calm_ratio": chroma_drift_hair_calm_ratio,
                "chroma_edge_calm_ratio": chroma_drift_edge_calm_ratio,
                "chroma_calm_longest": chroma_drift_calm_longest,
                "chroma_calm_mean_streak": chroma_drift_calm_mean_streak,
                "chroma_hair_calm_longest": chroma_drift_hair_calm_longest,
                "chroma_hair_calm_mean_streak": chroma_drift_hair_calm_mean_streak,
                "chroma_edge_calm_longest": chroma_drift_edge_calm_longest,
                "chroma_edge_calm_mean_streak": chroma_drift_edge_calm_mean_streak,
            }
        )

    if processed_sequences == 0:
        report("\nNo sequences produced usable metrics.")
    else:
        report(f"\nProcessed {processed_sequences} sequence(s).")

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run_id",
            "notes",
            "dataset",
            "sequence",
            "sequence_index",
            "frames",
            "frame_pairs",
            "model_type",
            "model_path",
            "providers",
            "input_size",
            "downsample_ratio",
            "method",
            "ema_decay",
            "fcd",
            "fcd_p95",
            "fcd_burst",
            "hfte",
            "hfte_p95",
            "hfte_burst",
            "eoj",
            "eoj_p95",
            "eoj_burst",
            "phase",
            "phase_p95",
            "phase_burst",
            "fcd_hair",
            "fcd_hair_p95",
            "fcd_hair_burst",
            "fcd_hair_ratio",
            "hfte_hair",
            "hfte_hair_p95",
            "hfte_hair_burst",
            "hfte_hair_ratio",
            "eoj_hair",
            "eoj_hair_p95",
            "eoj_hair_burst",
            "eoj_hair_ratio",
            "phase_hair",
            "phase_hair_p95",
            "phase_hair_burst",
            "phase_hair_ratio",
            "frame_pairs_hair",
            "hair_mask_pixels",
            "hair_mask_coverage",
            "fcd_edge",
            "fcd_edge_p95",
            "fcd_edge_burst",
            "fcd_edge_ratio",
            "hfte_edge",
            "hfte_edge_p95",
            "hfte_edge_burst",
            "hfte_edge_ratio",
            "eoj_edge",
            "eoj_edge_p95",
            "eoj_edge_burst",
            "eoj_edge_ratio",
            "phase_edge",
            "phase_edge_p95",
            "phase_edge_burst",
            "phase_edge_ratio",
            "frame_pairs_edge",
            "edge_mask_pixels",
            "edge_mask_coverage",
            "fcd_calm_ratio",
            "hfte_calm_ratio",
            "fcd_hair_calm_ratio",
            "hfte_hair_calm_ratio",
            "fcd_edge_calm_ratio",
            "hfte_edge_calm_ratio",
            "fcd_calm_longest",
            "fcd_calm_mean_streak",
            "hfte_calm_longest",
            "hfte_calm_mean_streak",
            "fcd_hair_calm_longest",
            "fcd_hair_calm_mean_streak",
            "hfte_hair_calm_longest",
            "hfte_hair_calm_mean_streak",
            "fcd_edge_calm_longest",
            "fcd_edge_calm_mean_streak",
            "hfte_edge_calm_longest",
            "hfte_edge_calm_mean_streak",
            "fcd_hair_hotspot_ratio",
            "fcd_hair_hotspot_longest",
            "fcd_hair_hotspot_mean_span",
            "fcd_hair_hotspot_count",
            "hair_hotspot_coverage_mean",
            "fcd_edge_hotspot_ratio",
            "fcd_edge_hotspot_longest",
            "fcd_edge_hotspot_mean_span",
            "fcd_edge_hotspot_count",
            "edge_hotspot_coverage_mean",
            "occlusion_gated",
            "occlusion_threshold",
            "occlusion_mean_ratio",
            "exposure_drift",
            "exposure_drift_p95",
            "exposure_drift_burst",
            "exposure_drift_hair",
            "exposure_drift_hair_p95",
            "exposure_drift_hair_burst",
            "exposure_drift_edge",
            "exposure_drift_edge_p95",
            "exposure_drift_edge_burst",
            "exposure_calm_ratio",
            "exposure_hair_calm_ratio",
            "exposure_edge_calm_ratio",
            "exposure_calm_longest",
            "exposure_calm_mean_streak",
            "exposure_hair_calm_longest",
            "exposure_hair_calm_mean_streak",
            "exposure_edge_calm_longest",
            "exposure_edge_calm_mean_streak",
            "chroma_drift",
            "chroma_drift_p95",
            "chroma_drift_burst",
            "chroma_drift_hair",
            "chroma_drift_hair_p95",
            "chroma_drift_hair_burst",
            "chroma_drift_edge",
            "chroma_drift_edge_p95",
            "chroma_drift_edge_burst",
            "chroma_calm_ratio",
            "chroma_hair_calm_ratio",
            "chroma_edge_calm_ratio",
            "chroma_calm_longest",
            "chroma_calm_mean_streak",
            "chroma_hair_calm_longest",
            "chroma_hair_calm_mean_streak",
            "chroma_edge_calm_longest",
            "chroma_edge_calm_mean_streak",
        ]
        append_mode = args.csv_append
        mode = "a" if append_mode else "w"
        write_header = True
        if append_mode and args.csv_out.exists():
            if args.csv_out.stat().st_size == 0:
                write_header = True
            else:
                with args.csv_out.open("r", newline="") as existing_file:
                    reader = csv.reader(existing_file)
                    existing_header = next(reader, None)
                if existing_header == fieldnames:
                    write_header = False
                else:
                    report(
                        f"[quick_benchmark] Existing CSV schema mismatch ({existing_header} vs {fieldnames}); "
                        "overwriting with the latest schema."
                    )
                    append_mode = False
                    mode = "w"
                    write_header = True
        with args.csv_out.open(mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not append_mode or write_header:
                writer.writeheader()
            if all_csv_rows:
                writer.writerows(all_csv_rows)
        if all_csv_rows:
            report(f"\nMetrics written to {args.csv_out}")
        else:
            report(
                "\nNo rows produced but CSV path provided; wrote header only to maintain schema."
            )

    if args.summary_output:
        duration_seconds = (datetime.now() - start_time).total_seconds()
        method_accumulator: Dict[str, Dict[str, List[float]]] = {}
        for row in all_csv_rows:
            method = row["method"]
            stats = method_accumulator.setdefault(
                method,
                {
                    "fcd": [],
                    "hfte": [],
                    "eoj": [],
                    "phase": [],
                    "frame_pairs": [],
                    "fcd_hair": [],
                    "hfte_hair": [],
                    "eoj_hair": [],
                    "phase_hair": [],
                    "fcd_hair_ratio": [],
                    "hfte_hair_ratio": [],
                    "eoj_hair_ratio": [],
                    "phase_hair_ratio": [],
                    "frame_pairs_hair": [],
                    "hair_mask_pixels": [],
                    "hair_mask_coverage": [],
                    "fcd_edge": [],
                    "hfte_edge": [],
                    "eoj_edge": [],
                    "phase_edge": [],
                    "fcd_edge_ratio": [],
                    "hfte_edge_ratio": [],
                    "eoj_edge_ratio": [],
                    "phase_edge_ratio": [],
                    "frame_pairs_edge": [],
                    "edge_mask_pixels": [],
                    "edge_mask_coverage": [],
                    "fcd_hair_hotspot_ratio": [],
                    "fcd_hair_hotspot_longest": [],
                    "fcd_hair_hotspot_mean_span": [],
                    "fcd_hair_hotspot_count": [],
                    "hair_hotspot_coverage_mean": [],
                    "fcd_edge_hotspot_ratio": [],
                    "fcd_edge_hotspot_longest": [],
                    "fcd_edge_hotspot_mean_span": [],
                    "fcd_edge_hotspot_count": [],
                    "edge_hotspot_coverage_mean": [],
                    "fcd_calm_ratio": [],
                    "hfte_calm_ratio": [],
                    "fcd_hair_calm_ratio": [],
                    "hfte_hair_calm_ratio": [],
                    "fcd_edge_calm_ratio": [],
                    "hfte_edge_calm_ratio": [],
                    "fcd_calm_longest": [],
                    "fcd_calm_mean_streak": [],
                    "hfte_calm_longest": [],
                    "hfte_calm_mean_streak": [],
                    "fcd_hair_calm_longest": [],
                    "fcd_hair_calm_mean_streak": [],
                    "hfte_hair_calm_longest": [],
                    "hfte_hair_calm_mean_streak": [],
                    "fcd_edge_calm_longest": [],
                    "fcd_edge_calm_mean_streak": [],
                    "hfte_edge_calm_longest": [],
                    "hfte_edge_calm_mean_streak": [],
                    "exposure_calm_ratio": [],
                    "exposure_hair_calm_ratio": [],
                    "exposure_edge_calm_ratio": [],
                    "chroma_calm_ratio": [],
                    "chroma_hair_calm_ratio": [],
                    "chroma_edge_calm_ratio": [],
                    "exposure_calm_longest": [],
                    "exposure_calm_mean_streak": [],
                    "exposure_hair_calm_longest": [],
                    "exposure_hair_calm_mean_streak": [],
                    "exposure_edge_calm_longest": [],
                    "exposure_edge_calm_mean_streak": [],
                    "chroma_calm_longest": [],
                    "chroma_calm_mean_streak": [],
                    "chroma_hair_calm_longest": [],
                    "chroma_hair_calm_mean_streak": [],
                    "chroma_edge_calm_longest": [],
                    "chroma_edge_calm_mean_streak": [],
                },
            )
            stats["fcd"].append(float(row["fcd"]))
            stats["hfte"].append(float(row["hfte"]))
            if row.get("phase") is not None:
                stats["phase"].append(float(row["phase"]))
            if row.get("eoj") is not None:
                stats["eoj"].append(float(row["eoj"]))
            stats["frame_pairs"].append(float(row.get("frame_pairs") or 0))
            if row.get("fcd_hair") is not None:
                stats["fcd_hair"].append(float(row["fcd_hair"]))
                stats["hfte_hair"].append(float(row.get("hfte_hair") or 0.0))
                if row.get("eoj_hair") is not None:
                    stats["eoj_hair"].append(float(row["eoj_hair"]))
                if row.get("phase_hair") is not None:
                    stats["phase_hair"].append(float(row["phase_hair"]))
                stats["frame_pairs_hair"].append(float(row.get("frame_pairs_hair") or 0))
            if row.get("fcd_hair_ratio") is not None:
                stats["fcd_hair_ratio"].append(float(row["fcd_hair_ratio"]))
            if row.get("hfte_hair_ratio") is not None:
                stats["hfte_hair_ratio"].append(float(row["hfte_hair_ratio"]))
            if row.get("eoj_hair_ratio") is not None:
                stats["eoj_hair_ratio"].append(float(row["eoj_hair_ratio"]))
            if row.get("phase_hair_ratio") is not None:
                stats["phase_hair_ratio"].append(float(row["phase_hair_ratio"]))
            if row.get("hair_mask_pixels") is not None:
                stats["hair_mask_pixels"].append(float(row["hair_mask_pixels"]))
            if row.get("hair_mask_coverage") is not None:
                stats["hair_mask_coverage"].append(float(row["hair_mask_coverage"]))
            if row.get("fcd_edge") is not None:
                stats["fcd_edge"].append(float(row["fcd_edge"]))
                stats["hfte_edge"].append(float(row.get("hfte_edge") or 0.0))
                if row.get("eoj_edge") is not None:
                    stats["eoj_edge"].append(float(row["eoj_edge"]))
                if row.get("phase_edge") is not None:
                    stats["phase_edge"].append(float(row["phase_edge"]))
                stats["frame_pairs_edge"].append(float(row.get("frame_pairs_edge") or 0))
            if row.get("fcd_edge_ratio") is not None:
                stats["fcd_edge_ratio"].append(float(row["fcd_edge_ratio"]))
            if row.get("hfte_edge_ratio") is not None:
                stats["hfte_edge_ratio"].append(float(row["hfte_edge_ratio"]))
            if row.get("eoj_edge_ratio") is not None:
                stats["eoj_edge_ratio"].append(float(row["eoj_edge_ratio"]))
            if row.get("phase_edge_ratio") is not None:
                stats["phase_edge_ratio"].append(float(row["phase_edge_ratio"]))
            if row.get("edge_mask_pixels") is not None:
                stats["edge_mask_pixels"].append(float(row["edge_mask_pixels"]))
            if row.get("edge_mask_coverage") is not None:
                stats["edge_mask_coverage"].append(float(row["edge_mask_coverage"]))
            if row.get("fcd_hair_hotspot_ratio") is not None:
                stats["fcd_hair_hotspot_ratio"].append(float(row["fcd_hair_hotspot_ratio"]))
            if row.get("fcd_hair_hotspot_longest") not in (None, ""):
                stats["fcd_hair_hotspot_longest"].append(float(row["fcd_hair_hotspot_longest"]))
            if row.get("fcd_hair_hotspot_mean_span") is not None:
                stats["fcd_hair_hotspot_mean_span"].append(float(row["fcd_hair_hotspot_mean_span"]))
            if row.get("fcd_hair_hotspot_count") not in (None, ""):
                stats["fcd_hair_hotspot_count"].append(float(row["fcd_hair_hotspot_count"]))
            if row.get("hair_hotspot_coverage_mean") is not None:
                stats["hair_hotspot_coverage_mean"].append(
                    float(row["hair_hotspot_coverage_mean"])
                )
            if row.get("fcd_edge_hotspot_ratio") is not None:
                stats["fcd_edge_hotspot_ratio"].append(float(row["fcd_edge_hotspot_ratio"]))
            if row.get("fcd_edge_hotspot_longest") not in (None, ""):
                stats["fcd_edge_hotspot_longest"].append(float(row["fcd_edge_hotspot_longest"]))
            if row.get("fcd_edge_hotspot_mean_span") is not None:
                stats["fcd_edge_hotspot_mean_span"].append(float(row["fcd_edge_hotspot_mean_span"]))
            if row.get("fcd_edge_hotspot_count") not in (None, ""):
                stats["fcd_edge_hotspot_count"].append(float(row["fcd_edge_hotspot_count"]))
            if row.get("edge_hotspot_coverage_mean") is not None:
                stats["edge_hotspot_coverage_mean"].append(
                    float(row["edge_hotspot_coverage_mean"])
                )
            if row.get("fcd_calm_ratio") is not None:
                stats["fcd_calm_ratio"].append(float(row["fcd_calm_ratio"]))
            if row.get("hfte_calm_ratio") is not None:
                stats["hfte_calm_ratio"].append(float(row["hfte_calm_ratio"]))
            if row.get("fcd_hair_calm_ratio") is not None:
                stats["fcd_hair_calm_ratio"].append(float(row["fcd_hair_calm_ratio"]))
            if row.get("hfte_hair_calm_ratio") is not None:
                stats["hfte_hair_calm_ratio"].append(float(row["hfte_hair_calm_ratio"]))
            if row.get("fcd_edge_calm_ratio") is not None:
                stats["fcd_edge_calm_ratio"].append(float(row["fcd_edge_calm_ratio"]))
            if row.get("hfte_edge_calm_ratio") is not None:
                stats["hfte_edge_calm_ratio"].append(float(row["hfte_edge_calm_ratio"]))
            if row.get("fcd_calm_longest") not in (None, ""):
                stats["fcd_calm_longest"].append(float(row["fcd_calm_longest"]))
            if row.get("fcd_calm_mean_streak") is not None:
                stats["fcd_calm_mean_streak"].append(float(row["fcd_calm_mean_streak"]))
            if row.get("hfte_calm_longest") not in (None, ""):
                stats["hfte_calm_longest"].append(float(row["hfte_calm_longest"]))
            if row.get("hfte_calm_mean_streak") is not None:
                stats["hfte_calm_mean_streak"].append(float(row["hfte_calm_mean_streak"]))
            if row.get("fcd_hair_calm_longest") not in (None, ""):
                stats["fcd_hair_calm_longest"].append(float(row["fcd_hair_calm_longest"]))
            if row.get("fcd_hair_calm_mean_streak") is not None:
                stats["fcd_hair_calm_mean_streak"].append(
                    float(row["fcd_hair_calm_mean_streak"])
                )
            if row.get("hfte_hair_calm_longest") not in (None, ""):
                stats["hfte_hair_calm_longest"].append(float(row["hfte_hair_calm_longest"]))
            if row.get("hfte_hair_calm_mean_streak") is not None:
                stats["hfte_hair_calm_mean_streak"].append(
                    float(row["hfte_hair_calm_mean_streak"])
                )
            if row.get("fcd_edge_calm_longest") not in (None, ""):
                stats["fcd_edge_calm_longest"].append(float(row["fcd_edge_calm_longest"]))
            if row.get("fcd_edge_calm_mean_streak") is not None:
                stats["fcd_edge_calm_mean_streak"].append(
                    float(row["fcd_edge_calm_mean_streak"])
                )
            if row.get("hfte_edge_calm_longest") not in (None, ""):
                stats["hfte_edge_calm_longest"].append(float(row["hfte_edge_calm_longest"]))
            if row.get("hfte_edge_calm_mean_streak") is not None:
                stats["hfte_edge_calm_mean_streak"].append(
                    float(row["hfte_edge_calm_mean_streak"])
                )
            if row.get("exposure_calm_ratio") is not None:
                stats["exposure_calm_ratio"].append(float(row["exposure_calm_ratio"]))
            if row.get("exposure_hair_calm_ratio") is not None:
                stats["exposure_hair_calm_ratio"].append(
                    float(row["exposure_hair_calm_ratio"])
                )
            if row.get("exposure_edge_calm_ratio") is not None:
                stats["exposure_edge_calm_ratio"].append(
                    float(row["exposure_edge_calm_ratio"])
                )
            if row.get("chroma_calm_ratio") is not None:
                stats["chroma_calm_ratio"].append(float(row["chroma_calm_ratio"]))
            if row.get("chroma_hair_calm_ratio") is not None:
                stats["chroma_hair_calm_ratio"].append(
                    float(row["chroma_hair_calm_ratio"])
                )
            if row.get("chroma_edge_calm_ratio") is not None:
                stats["chroma_edge_calm_ratio"].append(
                    float(row["chroma_edge_calm_ratio"])
                )
            if row.get("exposure_calm_longest") not in (None, ""):
                stats["exposure_calm_longest"].append(float(row["exposure_calm_longest"]))
            if row.get("exposure_calm_mean_streak") is not None:
                stats["exposure_calm_mean_streak"].append(
                    float(row["exposure_calm_mean_streak"])
                )
            if row.get("exposure_hair_calm_longest") not in (None, ""):
                stats["exposure_hair_calm_longest"].append(
                    float(row["exposure_hair_calm_longest"])
                )
            if row.get("exposure_hair_calm_mean_streak") is not None:
                stats["exposure_hair_calm_mean_streak"].append(
                    float(row["exposure_hair_calm_mean_streak"])
                )
            if row.get("exposure_edge_calm_longest") not in (None, ""):
                stats["exposure_edge_calm_longest"].append(
                    float(row["exposure_edge_calm_longest"])
                )
            if row.get("exposure_edge_calm_mean_streak") is not None:
                stats["exposure_edge_calm_mean_streak"].append(
                    float(row["exposure_edge_calm_mean_streak"])
                )
            if row.get("chroma_calm_longest") not in (None, ""):
                stats["chroma_calm_longest"].append(float(row["chroma_calm_longest"]))
            if row.get("chroma_calm_mean_streak") is not None:
                stats["chroma_calm_mean_streak"].append(
                    float(row["chroma_calm_mean_streak"])
                )
            if row.get("chroma_hair_calm_longest") not in (None, ""):
                stats["chroma_hair_calm_longest"].append(
                    float(row["chroma_hair_calm_longest"])
                )
            if row.get("chroma_hair_calm_mean_streak") is not None:
                stats["chroma_hair_calm_mean_streak"].append(
                    float(row["chroma_hair_calm_mean_streak"])
                )
            if row.get("chroma_edge_calm_longest") not in (None, ""):
                stats["chroma_edge_calm_longest"].append(
                    float(row["chroma_edge_calm_longest"])
                )
            if row.get("chroma_edge_calm_mean_streak") is not None:
                stats["chroma_edge_calm_mean_streak"].append(
                    float(row["chroma_edge_calm_mean_streak"])
                )

        metrics_summary: Dict[str, Dict[str, float | int | None]] = {}
        for method, values in method_accumulator.items():
            fcd_vals = values["fcd"]
            hfte_vals = values["hfte"]
            eoj_vals = values.get("eoj", [])
            phase_vals = values.get("phase", [])
            pair_counts = values.get("frame_pairs", [])
            total_pairs = float(sum(pair_counts))
            weighted_fcd_sum = sum(val * weight for val, weight in zip(fcd_vals, pair_counts))
            weighted_hfte_sum = sum(val * weight for val, weight in zip(hfte_vals, pair_counts))
            weighted_eoj_sum = sum(val * weight for val, weight in zip(eoj_vals, pair_counts))
            weighted_phase_sum = sum(val * weight for val, weight in zip(phase_vals, pair_counts))
            weighted_fcd_mean = weighted_fcd_sum / total_pairs if total_pairs > 0 else None
            weighted_hfte_mean = weighted_hfte_sum / total_pairs if total_pairs > 0 else None
            weighted_eoj_mean = weighted_eoj_sum / total_pairs if total_pairs > 0 else None
            weighted_phase_mean = weighted_phase_sum / total_pairs if total_pairs > 0 else None

            hair_fcd_vals = values.get("fcd_hair", [])
            hair_hfte_vals = values.get("hfte_hair", [])
            hair_eoj_vals = values.get("eoj_hair", [])
            hair_phase_vals = values.get("phase_hair", [])
            hair_pair_counts = values.get("frame_pairs_hair", [])
            total_hair_pairs = float(sum(hair_pair_counts))
            weighted_fcd_hair_sum = sum(
                val * weight for val, weight in zip(hair_fcd_vals, hair_pair_counts)
            )
            weighted_hfte_hair_sum = sum(
                val * weight for val, weight in zip(hair_hfte_vals, hair_pair_counts)
            )
            weighted_eoj_hair_sum = sum(
                val * weight for val, weight in zip(hair_eoj_vals, hair_pair_counts)
            )
            weighted_phase_hair_sum = sum(
                val * weight for val, weight in zip(hair_phase_vals, hair_pair_counts)
            )
            weighted_fcd_hair_mean = (
                weighted_fcd_hair_sum / total_hair_pairs if total_hair_pairs > 0 else None
            )
            weighted_hfte_hair_mean = (
                weighted_hfte_hair_sum / total_hair_pairs if total_hair_pairs > 0 else None
            )
            weighted_eoj_hair_mean = (
                weighted_eoj_hair_sum / total_hair_pairs if total_hair_pairs > 0 else None
            )
            weighted_phase_hair_mean = (
                weighted_phase_hair_sum / total_hair_pairs if total_hair_pairs > 0 else None
            )
            hair_mask_pixels_vals = values.get("hair_mask_pixels", [])
            hair_mask_coverage_vals = values.get("hair_mask_coverage", [])
            edge_fcd_vals = values.get("fcd_edge", [])
            edge_hfte_vals = values.get("hfte_edge", [])
            edge_eoj_vals = values.get("eoj_edge", [])
            edge_phase_vals = values.get("phase_edge", [])
            edge_pair_counts = values.get("frame_pairs_edge", [])
            total_edge_pairs = float(sum(edge_pair_counts))
            weighted_fcd_edge_sum = sum(
                val * weight for val, weight in zip(edge_fcd_vals, edge_pair_counts)
            )
            weighted_hfte_edge_sum = sum(
                val * weight for val, weight in zip(edge_hfte_vals, edge_pair_counts)
            )
            weighted_eoj_edge_sum = sum(
                val * weight for val, weight in zip(edge_eoj_vals, edge_pair_counts)
            )
            weighted_phase_edge_sum = sum(
                val * weight for val, weight in zip(edge_phase_vals, edge_pair_counts)
            )
            weighted_fcd_edge_mean = (
                weighted_fcd_edge_sum / total_edge_pairs if total_edge_pairs > 0 else None
            )
            weighted_hfte_edge_mean = (
                weighted_hfte_edge_sum / total_edge_pairs if total_edge_pairs > 0 else None
            )
            weighted_eoj_edge_mean = (
                weighted_eoj_edge_sum / total_edge_pairs if total_edge_pairs > 0 else None
            )
            weighted_phase_edge_mean = (
                weighted_phase_edge_sum / total_edge_pairs if total_edge_pairs > 0 else None
            )
            edge_mask_pixels_vals = values.get("edge_mask_pixels", [])
            edge_mask_coverage_vals = values.get("edge_mask_coverage", [])
            hair_ratio_vals = values.get("fcd_hair_ratio", [])
            hair_ratio_hfte_vals = values.get("hfte_hair_ratio", [])
            hair_ratio_eoj_vals = values.get("eoj_hair_ratio", [])
            hair_ratio_phase_vals = values.get("phase_hair_ratio", [])
            edge_ratio_vals = values.get("fcd_edge_ratio", [])
            edge_ratio_hfte_vals = values.get("hfte_edge_ratio", [])
            edge_ratio_eoj_vals = values.get("eoj_edge_ratio", [])
            edge_ratio_phase_vals = values.get("phase_edge_ratio", [])
            fcd_calm_longest_vals = values.get("fcd_calm_longest", [])
            fcd_calm_mean_vals = values.get("fcd_calm_mean_streak", [])
            hfte_calm_longest_vals = values.get("hfte_calm_longest", [])
            hfte_calm_mean_vals = values.get("hfte_calm_mean_streak", [])
            fcd_hair_calm_longest_vals = values.get("fcd_hair_calm_longest", [])
            fcd_hair_calm_mean_vals = values.get("fcd_hair_calm_mean_streak", [])
            hfte_hair_calm_longest_vals = values.get("hfte_hair_calm_longest", [])
            hfte_hair_calm_mean_vals = values.get("hfte_hair_calm_mean_streak", [])
            fcd_edge_calm_longest_vals = values.get("fcd_edge_calm_longest", [])
            fcd_edge_calm_mean_vals = values.get("fcd_edge_calm_mean_streak", [])
            hfte_edge_calm_longest_vals = values.get("hfte_edge_calm_longest", [])
            hfte_edge_calm_mean_vals = values.get("hfte_edge_calm_mean_streak", [])
            exposure_calm_longest_vals = values.get("exposure_calm_longest", [])
            exposure_calm_mean_vals = values.get("exposure_calm_mean_streak", [])
            exposure_hair_calm_longest_vals = values.get("exposure_hair_calm_longest", [])
            exposure_hair_calm_mean_vals = values.get("exposure_hair_calm_mean_streak", [])
            exposure_edge_calm_longest_vals = values.get("exposure_edge_calm_longest", [])
            exposure_edge_calm_mean_vals = values.get("exposure_edge_calm_mean_streak", [])
            chroma_calm_longest_vals = values.get("chroma_calm_longest", [])
            chroma_calm_mean_vals = values.get("chroma_calm_mean_streak", [])
            chroma_hair_calm_longest_vals = values.get("chroma_hair_calm_longest", [])
            chroma_hair_calm_mean_vals = values.get("chroma_hair_calm_mean_streak", [])
            chroma_edge_calm_longest_vals = values.get("chroma_edge_calm_longest", [])
            chroma_edge_calm_mean_vals = values.get("chroma_edge_calm_mean_streak", [])
            hair_hotspot_ratio_vals = values.get("fcd_hair_hotspot_ratio", [])
            hair_hotspot_longest_vals = values.get("fcd_hair_hotspot_longest", [])
            hair_hotspot_mean_span_vals = values.get("fcd_hair_hotspot_mean_span", [])
            hair_hotspot_count_vals = values.get("fcd_hair_hotspot_count", [])
            hair_hotspot_coverage_vals = values.get("hair_hotspot_coverage_mean", [])
            edge_hotspot_ratio_vals = values.get("fcd_edge_hotspot_ratio", [])
            edge_hotspot_longest_vals = values.get("fcd_edge_hotspot_longest", [])
            edge_hotspot_mean_span_vals = values.get("fcd_edge_hotspot_mean_span", [])
            edge_hotspot_count_vals = values.get("fcd_edge_hotspot_count", [])
            edge_hotspot_coverage_vals = values.get("edge_hotspot_coverage_mean", [])

            metrics_summary[method] = {
                "rows": len(fcd_vals),
                "frame_pairs_total": int(total_pairs),
                "fcd_mean": float(np.mean(fcd_vals)) if fcd_vals else None,
                "fcd_std": float(np.std(fcd_vals)) if fcd_vals else None,
                "fcd_min": float(np.min(fcd_vals)) if fcd_vals else None,
                "fcd_max": float(np.max(fcd_vals)) if fcd_vals else None,
                "hfte_mean": float(np.mean(hfte_vals)) if hfte_vals else None,
                "hfte_std": float(np.std(hfte_vals)) if hfte_vals else None,
                "hfte_min": float(np.min(hfte_vals)) if hfte_vals else None,
                "hfte_max": float(np.max(hfte_vals)) if hfte_vals else None,
                "eoj_mean": float(np.mean(eoj_vals)) if eoj_vals else None,
                "eoj_std": float(np.std(eoj_vals)) if eoj_vals else None,
                "eoj_min": float(np.min(eoj_vals)) if eoj_vals else None,
                "eoj_max": float(np.max(eoj_vals)) if eoj_vals else None,
                "phase_mean": float(np.mean(phase_vals)) if phase_vals else None,
                "phase_std": float(np.std(phase_vals)) if phase_vals else None,
                "phase_min": float(np.min(phase_vals)) if phase_vals else None,
                "phase_max": float(np.max(phase_vals)) if phase_vals else None,
                "weighted_fcd_mean": weighted_fcd_mean,
                "weighted_hfte_mean": weighted_hfte_mean,
                "weighted_eoj_mean": weighted_eoj_mean,
                "weighted_phase_mean": weighted_phase_mean,
                "frame_pairs_hair_total": int(total_hair_pairs),
                "fcd_hair_mean": float(np.mean(hair_fcd_vals)) if hair_fcd_vals else None,
                "fcd_hair_std": float(np.std(hair_fcd_vals)) if hair_fcd_vals else None,
                "hfte_hair_mean": float(np.mean(hair_hfte_vals)) if hair_hfte_vals else None,
                "hfte_hair_std": float(np.std(hair_hfte_vals)) if hair_hfte_vals else None,
                "eoj_hair_mean": float(np.mean(hair_eoj_vals)) if hair_eoj_vals else None,
                "eoj_hair_std": float(np.std(hair_eoj_vals)) if hair_eoj_vals else None,
                "phase_hair_mean": float(np.mean(hair_phase_vals)) if hair_phase_vals else None,
                "phase_hair_std": float(np.std(hair_phase_vals)) if hair_phase_vals else None,
                "weighted_fcd_hair_mean": weighted_fcd_hair_mean,
                "weighted_hfte_hair_mean": weighted_hfte_hair_mean,
                "weighted_eoj_hair_mean": weighted_eoj_hair_mean,
                "weighted_phase_hair_mean": weighted_phase_hair_mean,
                "hair_mask_pixels_mean": (
                    float(np.mean(hair_mask_pixels_vals)) if hair_mask_pixels_vals else None
                ),
                "hair_mask_coverage_mean": (
                    float(np.mean(hair_mask_coverage_vals)) if hair_mask_coverage_vals else None
                ),
                "hair_hotspot_coverage_mean": (
                    float(np.mean(hair_hotspot_coverage_vals))
                    if hair_hotspot_coverage_vals
                    else None
                ),
                "fcd_calm_ratio_mean": (
                    float(np.mean(values["fcd_calm_ratio"]))
                    if values["fcd_calm_ratio"]
                    else None
                ),
                "hfte_calm_ratio_mean": (
                    float(np.mean(values["hfte_calm_ratio"]))
                    if values["hfte_calm_ratio"]
                    else None
                ),
                "fcd_hair_calm_ratio_mean": (
                    float(np.mean(values["fcd_hair_calm_ratio"]))
                    if values["fcd_hair_calm_ratio"]
                    else None
                ),
                "hfte_hair_calm_ratio_mean": (
                    float(np.mean(values["hfte_hair_calm_ratio"]))
                    if values["hfte_hair_calm_ratio"]
                    else None
                ),
                "fcd_edge_calm_ratio_mean": (
                    float(np.mean(values["fcd_edge_calm_ratio"]))
                    if values["fcd_edge_calm_ratio"]
                    else None
                ),
                "hfte_edge_calm_ratio_mean": (
                    float(np.mean(values["hfte_edge_calm_ratio"]))
                    if values["hfte_edge_calm_ratio"]
                    else None
                ),
                "fcd_calm_longest_mean": (
                    float(np.mean(fcd_calm_longest_vals)) if fcd_calm_longest_vals else None
                ),
                "fcd_calm_longest_max": (
                    int(np.max(fcd_calm_longest_vals)) if fcd_calm_longest_vals else 0
                ),
                "fcd_calm_mean_streak": (
                    float(np.mean(fcd_calm_mean_vals)) if fcd_calm_mean_vals else None
                ),
                "hfte_calm_longest_mean": (
                    float(np.mean(hfte_calm_longest_vals)) if hfte_calm_longest_vals else None
                ),
                "hfte_calm_longest_max": (
                    int(np.max(hfte_calm_longest_vals)) if hfte_calm_longest_vals else 0
                ),
                "hfte_calm_mean_streak": (
                    float(np.mean(hfte_calm_mean_vals)) if hfte_calm_mean_vals else None
                ),
                "fcd_hair_calm_longest_mean": (
                    float(np.mean(fcd_hair_calm_longest_vals))
                    if fcd_hair_calm_longest_vals
                    else None
                ),
                "fcd_hair_calm_longest_max": (
                    int(np.max(fcd_hair_calm_longest_vals))
                    if fcd_hair_calm_longest_vals
                    else 0
                ),
                "fcd_hair_calm_mean_streak": (
                    float(np.mean(fcd_hair_calm_mean_vals)) if fcd_hair_calm_mean_vals else None
                ),
                "hfte_hair_calm_longest_mean": (
                    float(np.mean(hfte_hair_calm_longest_vals))
                    if hfte_hair_calm_longest_vals
                    else None
                ),
                "hfte_hair_calm_longest_max": (
                    int(np.max(hfte_hair_calm_longest_vals))
                    if hfte_hair_calm_longest_vals
                    else 0
                ),
                "hfte_hair_calm_mean_streak": (
                    float(np.mean(hfte_hair_calm_mean_vals))
                    if hfte_hair_calm_mean_vals
                    else None
                ),
                "fcd_edge_calm_longest_mean": (
                    float(np.mean(fcd_edge_calm_longest_vals))
                    if fcd_edge_calm_longest_vals
                    else None
                ),
                "fcd_edge_calm_longest_max": (
                    int(np.max(fcd_edge_calm_longest_vals))
                    if fcd_edge_calm_longest_vals
                    else 0
                ),
                "fcd_edge_calm_mean_streak": (
                    float(np.mean(fcd_edge_calm_mean_vals))
                    if fcd_edge_calm_mean_vals
                    else None
                ),
                "hfte_edge_calm_longest_mean": (
                    float(np.mean(hfte_edge_calm_longest_vals))
                    if hfte_edge_calm_longest_vals
                    else None
                ),
                "hfte_edge_calm_longest_max": (
                    int(np.max(hfte_edge_calm_longest_vals))
                    if hfte_edge_calm_longest_vals
                    else 0
                ),
                "hfte_edge_calm_mean_streak": (
                    float(np.mean(hfte_edge_calm_mean_vals))
                    if hfte_edge_calm_mean_vals
                    else None
                ),
                "fcd_hair_hotspot_ratio_mean": (
                    float(np.mean(hair_hotspot_ratio_vals)) if hair_hotspot_ratio_vals else None
                ),
                "fcd_hair_hotspot_longest_max": (
                    int(np.max(hair_hotspot_longest_vals)) if hair_hotspot_longest_vals else 0
                ),
                "fcd_hair_hotspot_mean_span": (
                    float(np.mean(hair_hotspot_mean_span_vals))
                    if hair_hotspot_mean_span_vals
                    else None
                ),
                "fcd_hair_hotspot_count_mean": (
                    float(np.mean(hair_hotspot_count_vals)) if hair_hotspot_count_vals else None
                ),
                "frame_pairs_edge_total": int(total_edge_pairs),
                "fcd_edge_mean": float(np.mean(edge_fcd_vals)) if edge_fcd_vals else None,
                "fcd_edge_std": float(np.std(edge_fcd_vals)) if edge_fcd_vals else None,
                "hfte_edge_mean": float(np.mean(edge_hfte_vals)) if edge_hfte_vals else None,
                "hfte_edge_std": float(np.std(edge_hfte_vals)) if edge_hfte_vals else None,
                "eoj_edge_mean": float(np.mean(edge_eoj_vals)) if edge_eoj_vals else None,
                "eoj_edge_std": float(np.std(edge_eoj_vals)) if edge_eoj_vals else None,
                "phase_edge_mean": float(np.mean(edge_phase_vals)) if edge_phase_vals else None,
                "phase_edge_std": float(np.std(edge_phase_vals)) if edge_phase_vals else None,
                "weighted_fcd_edge_mean": weighted_fcd_edge_mean,
                "weighted_hfte_edge_mean": weighted_hfte_edge_mean,
                "weighted_eoj_edge_mean": weighted_eoj_edge_mean,
                "weighted_phase_edge_mean": weighted_phase_edge_mean,
                "edge_mask_pixels_mean": (
                    float(np.mean(edge_mask_pixels_vals)) if edge_mask_pixels_vals else None
                ),
                "edge_mask_coverage_mean": (
                    float(np.mean(edge_mask_coverage_vals)) if edge_mask_coverage_vals else None
                ),
                "edge_hotspot_coverage_mean": (
                    float(np.mean(edge_hotspot_coverage_vals))
                    if edge_hotspot_coverage_vals
                    else None
                ),
                "exposure_calm_ratio_mean": (
                    float(np.mean(values["exposure_calm_ratio"]))
                    if values["exposure_calm_ratio"]
                    else None
                ),
                "exposure_hair_calm_ratio_mean": (
                    float(np.mean(values["exposure_hair_calm_ratio"]))
                    if values["exposure_hair_calm_ratio"]
                    else None
                ),
                "exposure_edge_calm_ratio_mean": (
                    float(np.mean(values["exposure_edge_calm_ratio"]))
                    if values["exposure_edge_calm_ratio"]
                    else None
                ),
                "exposure_calm_longest_mean": (
                    float(np.mean(exposure_calm_longest_vals))
                    if exposure_calm_longest_vals
                    else None
                ),
                "exposure_calm_longest_max": (
                    int(np.max(exposure_calm_longest_vals)) if exposure_calm_longest_vals else 0
                ),
                "exposure_calm_mean_streak": (
                    float(np.mean(exposure_calm_mean_vals)) if exposure_calm_mean_vals else None
                ),
                "exposure_hair_calm_longest_mean": (
                    float(np.mean(exposure_hair_calm_longest_vals))
                    if exposure_hair_calm_longest_vals
                    else None
                ),
                "exposure_hair_calm_longest_max": (
                    int(np.max(exposure_hair_calm_longest_vals))
                    if exposure_hair_calm_longest_vals
                    else 0
                ),
                "exposure_hair_calm_mean_streak": (
                    float(np.mean(exposure_hair_calm_mean_vals))
                    if exposure_hair_calm_mean_vals
                    else None
                ),
                "exposure_edge_calm_longest_mean": (
                    float(np.mean(exposure_edge_calm_longest_vals))
                    if exposure_edge_calm_longest_vals
                    else None
                ),
                "exposure_edge_calm_longest_max": (
                    int(np.max(exposure_edge_calm_longest_vals))
                    if exposure_edge_calm_longest_vals
                    else 0
                ),
                "exposure_edge_calm_mean_streak": (
                    float(np.mean(exposure_edge_calm_mean_vals))
                    if exposure_edge_calm_mean_vals
                    else None
                ),
                "chroma_calm_ratio_mean": (
                    float(np.mean(values["chroma_calm_ratio"]))
                    if values["chroma_calm_ratio"]
                    else None
                ),
                "chroma_hair_calm_ratio_mean": (
                    float(np.mean(values["chroma_hair_calm_ratio"]))
                    if values["chroma_hair_calm_ratio"]
                    else None
                ),
                "chroma_edge_calm_ratio_mean": (
                    float(np.mean(values["chroma_edge_calm_ratio"]))
                    if values["chroma_edge_calm_ratio"]
                    else None
                ),
                "chroma_calm_longest_mean": (
                    float(np.mean(chroma_calm_longest_vals))
                    if chroma_calm_longest_vals
                    else None
                ),
                "chroma_calm_longest_max": (
                    int(np.max(chroma_calm_longest_vals)) if chroma_calm_longest_vals else 0
                ),
                "chroma_calm_mean_streak": (
                    float(np.mean(chroma_calm_mean_vals)) if chroma_calm_mean_vals else None
                ),
                "chroma_hair_calm_longest_mean": (
                    float(np.mean(chroma_hair_calm_longest_vals))
                    if chroma_hair_calm_longest_vals
                    else None
                ),
                "chroma_hair_calm_longest_max": (
                    int(np.max(chroma_hair_calm_longest_vals))
                    if chroma_hair_calm_longest_vals
                    else 0
                ),
                "chroma_hair_calm_mean_streak": (
                    float(np.mean(chroma_hair_calm_mean_vals))
                    if chroma_hair_calm_mean_vals
                    else None
                ),
                "chroma_edge_calm_longest_mean": (
                    float(np.mean(chroma_edge_calm_longest_vals))
                    if chroma_edge_calm_longest_vals
                    else None
                ),
                "chroma_edge_calm_longest_max": (
                    int(np.max(chroma_edge_calm_longest_vals))
                    if chroma_edge_calm_longest_vals
                    else 0
                ),
                "chroma_edge_calm_mean_streak": (
                    float(np.mean(chroma_edge_calm_mean_vals))
                    if chroma_edge_calm_mean_vals
                    else None
                ),
                "fcd_edge_hotspot_ratio_mean": (
                    float(np.mean(edge_hotspot_ratio_vals)) if edge_hotspot_ratio_vals else None
                ),
                "fcd_edge_hotspot_longest_max": (
                    int(np.max(edge_hotspot_longest_vals)) if edge_hotspot_longest_vals else 0
                ),
                "fcd_edge_hotspot_mean_span": (
                    float(np.mean(edge_hotspot_mean_span_vals))
                    if edge_hotspot_mean_span_vals
                    else None
                ),
                "fcd_edge_hotspot_count_mean": (
                    float(np.mean(edge_hotspot_count_vals)) if edge_hotspot_count_vals else None
                ),
                "fcd_hair_ratio_mean": (
                    float(np.mean(hair_ratio_vals)) if hair_ratio_vals else None
                ),
                "hfte_hair_ratio_mean": (
                    float(np.mean(hair_ratio_hfte_vals)) if hair_ratio_hfte_vals else None
                ),
                "eoj_hair_ratio_mean": (
                    float(np.mean(hair_ratio_eoj_vals)) if hair_ratio_eoj_vals else None
                ),
                "phase_hair_ratio_mean": (
                    float(np.mean(hair_ratio_phase_vals)) if hair_ratio_phase_vals else None
                ),
                "fcd_edge_ratio_mean": (
                    float(np.mean(edge_ratio_vals)) if edge_ratio_vals else None
                ),
                "hfte_edge_ratio_mean": (
                    float(np.mean(edge_ratio_hfte_vals)) if edge_ratio_hfte_vals else None
                ),
                "eoj_edge_ratio_mean": (
                    float(np.mean(edge_ratio_eoj_vals)) if edge_ratio_eoj_vals else None
                ),
                "phase_edge_ratio_mean": (
                    float(np.mean(edge_ratio_phase_vals)) if edge_ratio_phase_vals else None
                ),
                "edge_consistency_index_fcd": _safe_ratio(
                    weighted_fcd_edge_mean, weighted_fcd_mean
                ),
                "edge_consistency_index_hfte": _safe_ratio(
                    weighted_hfte_edge_mean, weighted_hfte_mean
                ),
                "edge_consistency_index_eoj": _safe_ratio(
                    weighted_eoj_edge_mean, weighted_eoj_mean
                ),
                "edge_consistency_index_phase": _safe_ratio(
                    weighted_phase_edge_mean, weighted_phase_mean
                ),
                "hair_consistency_index_fcd": _safe_ratio(
                    weighted_fcd_hair_mean, weighted_fcd_mean
                ),
                "hair_consistency_index_hfte": _safe_ratio(
                    weighted_hfte_hair_mean, weighted_hfte_mean
                ),
                "hair_consistency_index_eoj": _safe_ratio(
                    weighted_eoj_hair_mean, weighted_eoj_mean
                ),
                "hair_consistency_index_phase": _safe_ratio(
                    weighted_phase_hair_mean, weighted_phase_mean
                ),
            }

        skipped_details = [
            {
                "sequence": entry["sequence"],
                "sequence_index": entry["sequence_index"],
                "reason": entry["skip_reason"],
                "available_frames": entry["available_frames"],
                "processed_frames": entry["processed_frames"],
            }
            for entry in sequence_outcomes
            if not entry["processed"] and entry["skip_reason"] is not None
        ]
        processed_fps = (
            processed_frame_total / duration_seconds if duration_seconds > 0 else None
        )
        summary_payload = {
            "dataset": str(args.dataset),
            "generated_at": run_timestamp_iso,
            "duration_seconds": duration_seconds,
            "processed_fps": processed_fps,
            "run_id": run_id,
            "notes": notes,
            "mode": "benchmark",
            "providers": providers_label,
            "model": {
                "type": args.model_type,
                "path": str(args.model),
            },
            "input_size": input_size_repr,
            "downsample_ratio": args.downsample_ratio,
            "ema_decay": args.ema_decay,
            "max_frames": args.max_frames,
            "selectors": selector_metadata,
            "sequence_manifest": selection_summary,
            "sequence_counts": {
                "selected": len(selection_summary),
                "processed": processed_sequences,
                "planned_frames_total": planned_total_frames,
                "processed_frames": processed_frame_total,
                "skipped_for_short_length": len(skipped_sequences),
            },
            "sequence_results": sequence_outcomes,
            "skipped_sequences": skipped_sequences,
            "skipped_sequence_details": skipped_details,
            "csv_output": str(args.csv_out) if args.csv_out else None,
            "metrics": metrics_summary,
            "console_report_lines": console_report_lines,
            "console_report_output": (
                str(args.console_report_output) if args.console_report_output else None
            ),
        }
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_output.open("w", encoding="utf-8") as summary_file:
            json.dump(summary_payload, summary_file, indent=2)
        report(f"\nSummary written to {args.summary_output}")

    if args.per_frame_metrics and per_frame_records is not None:
        args.per_frame_metrics.parent.mkdir(parents=True, exist_ok=True)
        per_frame_payload = {
            "dataset": str(args.dataset),
            "generated_at": run_timestamp_iso,
            "run_id": run_id,
            "model": {
                "type": args.model_type,
                "path": str(args.model),
            },
            "ema_decay": args.ema_decay,
            "max_frames": args.max_frames,
            "records": per_frame_records,
        }
        with args.per_frame_metrics.open("w", encoding="utf-8") as pf:
            json.dump(per_frame_payload, pf, indent=2)
        report(f"Per-frame metrics written to {args.per_frame_metrics}")

    if args.console_report_output:
        try:
            _write_console_report(args.console_report_output, console_report_lines)
        except OSError as exc:
            print(f"Failed to write console report to {args.console_report_output}: {exc}")
        else:
            print(f"Console summary saved to {args.console_report_output}")

    report("\nDone! EC-TSS temporal behavior recorded.")


if __name__ == "__main__":
    main()
