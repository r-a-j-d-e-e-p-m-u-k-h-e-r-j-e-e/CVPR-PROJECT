#!/usr/bin/env python3
"""
Extracts hair-/edge-focused shimmer reductions from per-frame metric dumps.

Given the JSON emitted by quick_benchmark.py --per-frame-metrics, this utility
pairs baseline and target methods on each frame pair, ranks the largest
improvements, and reports aggregate statistics so we can spotlight where
EC-TSS actually suppresses temporal shimmer along hairlines.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from fnmatch import fnmatch
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


MetricField = Tuple[str, str]
PairKey = Tuple[str, str, int]


METRIC_MAP: Dict[str, MetricField] = {
    "global_fcd": ("fcd", "Flow-Compensated Delta"),
    "global_hfte": ("hfte", "High-Frequency Temporal Energy"),
    "hair_fcd": ("fcd_hair", "Hair-weighted Flow-Compensated Delta"),
    "hair_hfte": ("hfte_hair", "Hair-weighted High-Frequency Temporal Energy"),
    "edge_fcd": ("fcd_edge", "Boundary Flow-Compensated Delta"),
    "edge_hfte": ("hfte_edge", "Boundary High-Frequency Temporal Energy"),
}


def build_pair_key(rec: Dict[str, object]) -> PairKey | None:
    """Construct a collision-resistant key for matching frame pairs across datasets."""
    idx = rec.get("pair_index")
    if not isinstance(idx, int):
        return None
    dataset_sequence_path = rec.get("dataset_sequence_path")
    dataset = rec.get("dataset")
    if dataset_sequence_path:
        dataset_component = str(dataset_sequence_path)
    elif dataset:
        dataset_component = str(dataset)
    else:
        dataset_component = "unknown_dataset"
    sequence = rec.get("sequence")
    sequence_component = str(sequence) if sequence is not None else "unknown_sequence"
    return (dataset_component, sequence_component, idx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze per-frame shimmer logs for method-to-method improvements."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more per-frame metrics JSON files produced by quick_benchmark.py.",
    )
    parser.add_argument(
        "--base-method",
        type=str,
        default="Per-frame",
        help="Baseline method name to compare against (default: Per-frame).",
    )
    parser.add_argument(
        "--target-method",
        type=str,
        default="EC-TSS",
        help="Method whose improvements should be highlighted (default: EC-TSS).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=sorted(METRIC_MAP),
        default="hair_fcd",
        help="Metric field to analyze (default: hair_fcd).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Report the top-K frame pairs with largest absolute improvement.",
    )
    parser.add_argument(
        "--min-baseline",
        type=float,
        default=1e-6,
        help="Ignore pairs where the baseline metric magnitude is below this threshold.",
    )
    parser.add_argument(
        "--min-hair-pixels",
        type=int,
        default=0,
        help="Minimum number of hair-mask pixels required when analyzing hair_* metrics.",
    )
    parser.add_argument(
        "--min-edge-pixels",
        type=int,
        default=0,
        help="Minimum number of boundary-mask pixels required for edge_* metrics.",
    )
    parser.add_argument(
        "--group-by",
        type=str,
        choices=("dataset", "sequence", "dataset_sequence_path"),
        help="Aggregate improvement statistics by the chosen provenance field.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional path to dump the numeric summary (overall + grouped) as JSON.",
    )
    parser.add_argument(
        "--top-json",
        type=Path,
        help="Optional path to store the top-K improvement records for downstream tools.",
    )
    parser.add_argument(
        "--regressions-json",
        type=Path,
        help="Optional path to store the largest regressions where the target worsens.",
    )
    parser.add_argument(
        "--regressions-k",
        type=int,
        default=10,
        help="Number of worst regressions to record when --regressions-json is set.",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=Path.cwd(),
        help="Base directory for resolving relative frame paths (default: CWD).",
    )
    parser.add_argument(
        "--export-frames-dir",
        type=Path,
        help="Optional directory to copy the top improvement frame pairs for visual inspection.",
    )
    parser.add_argument(
        "--export-frames-limit",
        type=int,
        help="Maximum number of frame pairs to export per category (default equals the top/regression counts).",
    )
    parser.add_argument(
        "--export-regression-frames",
        action="store_true",
        help="When exporting frames, also copy the largest regression pairs for comparison.",
    )
    parser.add_argument(
        "--include-dataset",
        action="append",
        default=[],
        help="Restrict analysis to records whose dataset exactly matches one of these values.",
    )
    parser.add_argument(
        "--exclude-dataset",
        action="append",
        default=[],
        help="Skip records whose dataset exactly matches any of these values.",
    )
    parser.add_argument(
        "--include-dataset-pattern",
        action="append",
        default=[],
        help="Restrict analysis to datasets whose names or sequence paths match any glob (fnmatch) pattern.",
    )
    parser.add_argument(
        "--exclude-dataset-pattern",
        action="append",
        default=[],
        help="Skip datasets whose names or sequence paths match any glob (fnmatch) pattern.",
    )
    parser.add_argument(
        "--include-sequence",
        action="append",
        default=[],
        help="Restrict analysis to the listed sequence names.",
    )
    parser.add_argument(
        "--exclude-sequence",
        action="append",
        default=[],
        help="Skip records whose sequence name appears in this list.",
    )
    parser.add_argument(
        "--include-sequence-pattern",
        action="append",
        default=[],
        help="Restrict analysis to sequences whose names match any glob (fnmatch) pattern.",
    )
    parser.add_argument(
        "--exclude-sequence-pattern",
        action="append",
        default=[],
        help="Skip sequences whose names match any glob (fnmatch) pattern.",
    )
    return parser.parse_args()


def load_records(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError(f"records field must be a list in {path}")
    return records


def pair_records(
    records: List[Dict[str, object]],
    base_method: str,
    target_method: str,
) -> Dict[PairKey, Tuple[Dict[str, object], Dict[str, object]]]:
    pairs: Dict[PairKey, Tuple[Dict[str, object], Dict[str, object]]] = {}
    base_lookup: Dict[PairKey, Dict[str, object]] = {}
    target_lookup: Dict[PairKey, Dict[str, object]] = {}

    for rec in records:
        method = rec.get("method")
        key = build_pair_key(rec)
        if key is None or method is None:
            continue
        if method == base_method:
            base_lookup[key] = rec
        elif method == target_method:
            target_lookup[key] = rec

    for key, base in base_lookup.items():
        target = target_lookup.get(key)
        if target:
            pairs[key] = (base, target)
    return pairs


def extract_metric(record: Dict[str, object], field: str) -> float | None:
    value = record.get(field)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percentile(data: List[float], q: float) -> float:
    if not data:
        return float("nan")
    sorted_vals = sorted(data)
    pos = (len(sorted_vals) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_vals[int(pos)]
    frac = pos - lower
    return (1 - frac) * sorted_vals[lower] + frac * sorted_vals[upper]


def summarize_stats(deltas: List[float], percents: List[float]) -> Dict[str, float]:
    if not deltas:
        return {
            "pairs": 0,
            "mean_delta": float("nan"),
            "median_delta": float("nan"),
            "p90_delta": float("nan"),
            "mean_percent": float("nan"),
            "median_percent": float("nan"),
        }
    mean_delta = statistics.fmean(deltas)
    median_delta = statistics.median(deltas)
    p90_delta = percentile(deltas, 0.9)
    mean_percent = statistics.fmean(percents) if percents else float("nan")
    median_percent = statistics.median(percents) if percents else float("nan")
    return {
        "pairs": len(deltas),
        "mean_delta": mean_delta,
        "median_delta": median_delta,
        "p90_delta": p90_delta,
        "mean_percent": mean_percent,
        "median_percent": median_percent,
    }


def resolve_frame_path(path_value: object, frames_root: Path) -> Path | None:
    """Resolve a stored frame path against the provided root, if present."""
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_absolute():
        path = frames_root / path
    return path


def record_passes_filters(
    rec: Dict[str, object],
    include_datasets: set[str],
    exclude_datasets: set[str],
    include_sequences: set[str],
    exclude_sequences: set[str],
    include_dataset_patterns: List[str],
    exclude_dataset_patterns: List[str],
    include_sequence_patterns: List[str],
    exclude_sequence_patterns: List[str],
) -> bool:
    dataset = rec.get("dataset")
    sequence = rec.get("sequence")
    dataset_str = str(dataset) if dataset is not None else None
    sequence_str = str(sequence) if sequence is not None else None
    dataset_path = rec.get("dataset_sequence_path")
    dataset_path_str = str(dataset_path) if dataset_path is not None else None

    def any_match(value: str | None, patterns: List[str]) -> bool:
        if value is None or not patterns:
            return False
        return any(fnmatch(value, pattern) for pattern in patterns)

    if include_datasets and dataset_str not in include_datasets:
        return False
    if exclude_datasets and dataset_str in exclude_datasets:
        return False
    dataset_values = [value for value in (dataset_str, dataset_path_str) if value]
    if include_dataset_patterns:
        if not any(any_match(value, include_dataset_patterns) for value in dataset_values):
            return False
    if exclude_dataset_patterns and any(
        any_match(value, exclude_dataset_patterns) for value in dataset_values
    ):
        return False
    if include_sequences and sequence_str not in include_sequences:
        return False
    if exclude_sequences and sequence_str in exclude_sequences:
        return False
    if include_sequence_patterns and not any_match(sequence_str, include_sequence_patterns):
        return False
    if exclude_sequence_patterns and any_match(sequence_str, exclude_sequence_patterns):
        return False
    return True


def export_frame_pairs(
    entries: List[Dict[str, object]],
    dest_root: Path,
    prefix: str,
    limit: int | None,
    frames_root: Path,
) -> int:
    """Copy referenced frame pairs to the destination for qualitative review."""
    max_items = limit or len(entries)
    if max_items <= 0:
        return 0
    exported = 0
    for idx, entry in enumerate(entries[:max_items]):
        seq = str(entry.get("sequence") or "unknown_seq")
        pair_idx = int(entry.get("pair_index") or 0)
        pair_dir = dest_root / prefix / f"{idx:03d}_{seq}_pair{pair_idx:04d}"
        pair_dir.mkdir(parents=True, exist_ok=True)
        copied_any = False
        for role in ("prev", "curr"):
            key = f"frame_{role}_path"
            src = resolve_frame_path(entry.get(key), frames_root)
            if src is None or not src.exists():
                print(f"[warn] Unable to resolve {key} for {seq} pair {pair_idx}: {entry.get(key)}")
                continue
            dst = pair_dir / f"{role}{src.suffix}"
            shutil.copy2(src, dst)
            copied_any = True
        if copied_any:
            exported += 1
    return exported


def main() -> None:
    args = parse_args()
    frames_root = args.frames_root.expanduser().resolve()
    input_paths = [path.expanduser().resolve() for path in args.input]
    include_datasets = {item for item in args.include_dataset if item is not None}
    exclude_datasets = {item for item in args.exclude_dataset if item is not None}
    include_sequences = {item for item in args.include_sequence if item is not None}
    exclude_sequences = {item for item in args.exclude_sequence if item is not None}
    include_dataset_patterns = [item for item in args.include_dataset_pattern if item]
    exclude_dataset_patterns = [item for item in args.exclude_dataset_pattern if item]
    include_sequence_patterns = [item for item in args.include_sequence_pattern if item]
    exclude_sequence_patterns = [item for item in args.exclude_sequence_pattern if item]
    metric_field, metric_label = METRIC_MAP[args.metric]
    metric_requires_hair = args.metric.startswith("hair_")
    metric_requires_edge = args.metric.startswith("edge_")
    records: List[Dict[str, object]] = []
    for input_path in input_paths:
        file_records = load_records(input_path)
        if not isinstance(file_records, list):
            continue
        for rec in file_records:
            if not isinstance(rec, dict):
                continue
            rec.setdefault("source_log", str(input_path))
            if not record_passes_filters(
                rec,
                include_datasets=include_datasets,
                exclude_datasets=exclude_datasets,
                include_sequences=include_sequences,
                exclude_sequences=exclude_sequences,
                include_dataset_patterns=include_dataset_patterns,
                exclude_dataset_patterns=exclude_dataset_patterns,
                include_sequence_patterns=include_sequence_patterns,
                exclude_sequence_patterns=exclude_sequence_patterns,
            ):
                continue
            records.append(rec)
    paired = pair_records(records, args.base_method, args.target_method)
    if not paired:
        raise SystemExit(
            f"No overlapping frame pairs for {args.base_method} vs {args.target_method}."
        )

    improvements: List[Dict[str, object]] = []
    for (_dataset_key, sequence, pair_index), (base_rec, target_rec) in paired.items():
        base_value = extract_metric(base_rec, metric_field)
        target_value = extract_metric(target_rec, metric_field)
        if base_value is None or target_value is None:
            continue
        if abs(base_value) < args.min_baseline:
            continue
        hair_pixels = int(base_rec.get("hair_mask_pixels") or 0)
        edge_pixels = int(base_rec.get("edge_mask_pixels") or 0)
        if metric_requires_hair and hair_pixels < args.min_hair_pixels:
            continue
        if metric_requires_edge and edge_pixels < args.min_edge_pixels:
            continue
        delta = base_value - target_value
        percent = delta / abs(base_value)
        improvements.append(
            {
                "sequence": sequence,
                "dataset": base_rec.get("dataset"),
                "dataset_sequence_path": base_rec.get("dataset_sequence_path"),
                "pair_index": pair_index,
                "baseline": base_value,
                "target": target_value,
                "delta": delta,
                "percent_reduction": percent,
                "run_id": base_rec.get("run_id"),
                "frames": (
                    f"{base_rec.get('frame_prev_index')}->{base_rec.get('frame_curr_index')}"
                ),
                "frame_prev_index": base_rec.get("frame_prev_index"),
                "frame_curr_index": base_rec.get("frame_curr_index"),
                "frame_prev_path": base_rec.get("frame_prev_path"),
                "frame_curr_path": base_rec.get("frame_curr_path"),
                "hair_mask_pixels": hair_pixels,
                "edge_mask_pixels": edge_pixels,
                "baseline_log": base_rec.get("source_log"),
                "target_log": target_rec.get("source_log"),
            }
        )

    if not improvements:
        raise SystemExit("No valid improvements to report with the given settings.")

    improvements.sort(key=lambda item: item["delta"], reverse=True)
    top_k = improvements[: max(1, args.top_k)]

    print(
        f"\nTop {len(top_k)} {metric_label} reductions "
        f"({args.base_method} ➜ {args.target_method}, metric={args.metric})"
    )
    print("-" * 96)
    print(
        f"{'Seq':20s} {'Pair':>6s} {'Frames':>9s} "
        f"{'Baseline':>12s} {'Target':>12s} {'Δ':>12s} {'Δ%':>9s}"
    )
    print("-" * 96)
    for entry in top_k:
        print(
            f"{entry['sequence'][:20]:20s} "
            f"{entry['pair_index']:6d} "
            f"{entry['frames']:>9s} "
            f"{entry['baseline']:12.6f} "
            f"{entry['target']:12.6f} "
            f"{entry['delta']:12.6f} "
            f"{entry['percent_reduction']*100:8.2f}%"
        )
    print("-" * 96)

    if args.export_frames_dir:
        export_root = args.export_frames_dir
        export_root.mkdir(parents=True, exist_ok=True)
        exported = export_frame_pairs(
            top_k,
            export_root,
            prefix="improvements",
            limit=args.export_frames_limit,
            frames_root=frames_root,
        )
        print(
            f"Copied {exported} top improvement frame pair(s) into {export_root / 'improvements'}"
        )

    if args.top_json:
        args.top_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metric": args.metric,
            "metric_label": metric_label,
            "base_method": args.base_method,
            "target_method": args.target_method,
            "top_k": len(top_k),
            "records": top_k,
        }
        with args.top_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nTop-K export written to {args.top_json}")

    regressions = [item for item in improvements if item["delta"] < 0]
    regressions.sort(key=lambda item: item["delta"])
    if regressions:
        worst_k = regressions[: max(1, args.regressions_k)]
        print(
            f"\nLargest {len(worst_k)} regressions "
            f"(negative {metric_label} deltas, {args.base_method} ➜ {args.target_method})"
        )
        print("-" * 96)
        for entry in worst_k:
            print(
                f"{entry['sequence'][:20]:20s} "
                f"{entry['pair_index']:6d} "
                f"{entry['frames']:>9s} "
                f"{entry['baseline']:12.6f} "
                f"{entry['target']:12.6f} "
                f"{entry['delta']:12.6f} "
                f"{entry['percent_reduction']*100:8.2f}%"
            )
        print("-" * 96)

        if args.regressions_json:
            args.regressions_json.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "metric": args.metric,
                "metric_label": metric_label,
                "base_method": args.base_method,
                "target_method": args.target_method,
                "regressions_k": len(worst_k),
                "records": worst_k,
            }
            with args.regressions_json.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            print(f"Regression export written to {args.regressions_json}")
        if args.export_frames_dir and args.export_regression_frames:
            export_root = args.export_frames_dir
            export_root.mkdir(parents=True, exist_ok=True)
            exported_reg = export_frame_pairs(
                worst_k,
                export_root,
                prefix="regressions",
                limit=args.export_frames_limit,
                frames_root=frames_root,
            )
            print(
                f"Copied {exported_reg} regression frame pair(s) into {export_root / 'regressions'}"
            )
    elif args.regressions_json:
        args.regressions_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metric": args.metric,
            "metric_label": metric_label,
            "base_method": args.base_method,
            "target_method": args.target_method,
            "regressions_k": 0,
            "records": [],
        }
        with args.regressions_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"No regressions detected; empty export written to {args.regressions_json}")

    deltas = [item["delta"] for item in improvements]
    percents = [item["percent_reduction"] * 100 for item in improvements]
    overall_stats = summarize_stats(deltas, percents)

    print("\nAggregate improvement statistics:")
    print(f"  Pairs analyzed: {overall_stats['pairs']}")
    print(f"  Mean delta:     {overall_stats['mean_delta']:.6f}")
    print(f"  Median delta:   {overall_stats['median_delta']:.6f}")
    print(f"  90th pct delta: {overall_stats['p90_delta']:.6f}")
    print(f"  Mean reduction: {overall_stats['mean_percent']:.2f}%")
    print(f"  Median reduct.: {overall_stats['median_percent']:.2f}%")

    group_summaries: Dict[str, Dict[str, float]] = {}
    if args.group_by:
        grouped_deltas: Dict[str, List[float]] = defaultdict(list)
        grouped_percents: Dict[str, List[float]] = defaultdict(list)
        for item in improvements:
            key = item.get(args.group_by)
            if key is None:
                continue
            grouped_deltas[str(key)].append(item["delta"])
            grouped_percents[str(key)].append(item["percent_reduction"] * 100)

        if grouped_deltas:
            print(f"\nGrouped statistics by {args.group_by}:")
            print("-" * 96)
            print(
                f"{'Group':36s} {'Pairs':>7s} {'Mean Δ':>12s} "
                f"{'Median Δ':>12s} {'90th Δ':>12s} {'Mean Δ%':>10s}"
            )
            print("-" * 96)
            for group, deltas_list in sorted(
                grouped_deltas.items(),
                key=lambda kv: statistics.fmean(kv[1]),
                reverse=True,
            ):
                stats = summarize_stats(deltas_list, grouped_percents[group])
                group_summaries[group] = stats
                print(
                    f"{group[:36]:36s} {stats['pairs']:7d} "
                    f"{stats['mean_delta']:12.6f} {stats['median_delta']:12.6f} "
                    f"{stats['p90_delta']:12.6f} {stats['mean_percent']:9.2f}%"
                )
            print("-" * 96)

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "inputs": [str(path) for path in input_paths],
            "metric": args.metric,
            "metric_label": metric_label,
            "base_method": args.base_method,
            "target_method": args.target_method,
            "top_k": len(top_k),
            "overall": overall_stats,
            "group_by": args.group_by,
            "groups": group_summaries,
        }
        with args.summary_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nSummary written to {args.summary_json}")

if __name__ == "__main__":
    main()
