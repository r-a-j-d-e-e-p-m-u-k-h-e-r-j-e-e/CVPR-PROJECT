#!/usr/bin/env python3
"""
Utility for aggregating and visualizing EC-TSS temporal metrics.

Given one or more log directories produced by the evaluation/ablation scripts
(`--temporal-log-dir`), this script scans for `temporal_metrics.csv` files,
prints summary statistics, and optionally plots FCD/HFTE traces for selected
sequences. The resulting figures are helpful when preparing qualitative plots
for the paper or debugging temporal instabilities across configs.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TemporalTrace:
    frame: List[int]
    fcd: List[float]
    hfte: List[float]

    @property
    def frame_count(self) -> int:
        return len(self.frame)

    def stats(self) -> Mapping[str, float]:
        if not self.fcd:
            return {}

        fcd_arr = np.asarray(self.fcd, dtype=float)
        hfte_arr = np.asarray(self.hfte, dtype=float) if self.hfte else np.zeros_like(fcd_arr)

        return {
            "FCD_mean": float(np.mean(fcd_arr)),
            "FCD_p95": float(np.percentile(fcd_arr, 95)),
            "FCD_max": float(np.max(fcd_arr)),
            "HFTE_mean": float(np.mean(hfte_arr)),
            "HFTE_p95": float(np.percentile(hfte_arr, 95)),
            "HFTE_max": float(np.max(hfte_arr)),
        }


SUMMARY_METRIC_FIELDS = {
    "FCD": "FCD_mean",
    "HFTE": "HFTE_mean",
}


def parse_summary_metrics(raw: str | None) -> List[str]:
    if not raw:
        return ["FCD", "HFTE"]
    metrics = [token.strip().upper() for token in raw.split(",") if token.strip()]
    for metric in metrics:
        if metric not in SUMMARY_METRIC_FIELDS:
            raise ValueError(f"Unsupported summary metric '{metric}'. Valid options: {sorted(SUMMARY_METRIC_FIELDS)}.")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate and plot FCD/HFTE traces.")
    parser.add_argument(
        "--log-dirs",
        nargs="+",
        required=True,
        type=Path,
        help="One or more temporal log directories (each containing sequence folders).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional human-friendly labels for each log dir (defaults to directory names).",
    )
    parser.add_argument(
        "--sequence",
        dest="sequences",
        action="append",
        default=[],
        help="Sequence id or glob to plot/print (can be passed multiple times). Defaults to all sequences.",
    )
    parser.add_argument(
        "--rolling",
        type=int,
        default=1,
        help="Optional rolling-window size for smoothing traces before plotting.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save a matplotlib figure (PNG/PDF). If omitted, no plot is generated.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Figure DPI when saving plots.",
    )
    parser.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="Only list the discovered sequences per log dir without computing stats.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Optional CSV path for aggregated run-level stats (label/metric/mean/CI95/std/max/delta).",
    )
    parser.add_argument(
        "--summary-metrics",
        type=str,
        default="FCD,HFTE",
        help="Comma-separated metrics to aggregate (subset of FCD,HFTE).",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default=None,
        help="Label to treat as the baseline run when computing Δ columns (defaults to the first log).",
    )
    return parser.parse_args()


def rolling_mean(values: Sequence[float], window: int) -> List[float]:
    if window <= 1 or len(values) < window:
        return list(values)

    arr = np.asarray(values, dtype=float)
    kernel = np.ones(window, dtype=float) / float(window)
    smoothed = np.convolve(arr, kernel, mode="valid")

    # Pad the beginning so output aligns with the original length.
    pad_count = len(values) - len(smoothed)
    if pad_count > 0:
        pad = np.full(pad_count, smoothed[0], dtype=float)
        smoothed = np.concatenate([pad, smoothed])
    return smoothed.tolist()


def load_trace(csv_path: Path) -> TemporalTrace:
    frames: List[int] = []
    fcd: List[float] = []
    hfte: List[float] = []

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                frames.append(int(row.get("frame", len(frames) + 1)))
            except ValueError:
                frames.append(len(frames) + 1)
            try:
                fcd.append(float(row.get("FCD", 0.0)))
            except ValueError:
                fcd.append(0.0)
            try:
                hfte.append(float(row.get("HFTE", 0.0)))
            except ValueError:
                hfte.append(0.0)

    if len(frames) != len(fcd):
        frames = list(range(1, len(fcd) + 1))

    return TemporalTrace(frame=frames, fcd=fcd, hfte=hfte)


def collect_traces(root: Path) -> Dict[str, TemporalTrace]:
    traces: Dict[str, TemporalTrace] = {}
    for csv_path in sorted(root.rglob("temporal_metrics.csv")):
        rel_parent = csv_path.relative_to(root).parent
        sequence_id = str(rel_parent) if str(rel_parent) else csv_path.stem
        traces[sequence_id] = load_trace(csv_path)
    return traces


def filter_sequences(names: Iterable[str], patterns: Sequence[str]) -> List[str]:
    if not patterns:
        return sorted(names)
    selected: List[str] = []
    for name in sorted(names):
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            selected.append(name)
    return selected


def ensure_labels(paths: Sequence[Path], labels: Sequence[str] | None) -> List[str]:
    if labels:
        if len(labels) != len(paths):
            raise ValueError("Labels must match the number of log dirs.")
        return list(labels)
    return [path.name or str(path) for path in paths]


def print_summary(label: str, traces: Mapping[str, TemporalTrace], sequences: Sequence[str]) -> None:
    header = f"[{label}]"
    print(header)
    print("-" * len(header))
    if not sequences:
        print("No matching sequences.\n")
        return

    print(f"{'Sequence':40s} {'Frames':>8s} {'FCD_mean':>10s} {'FCD_p95':>10s} "
          f"{'HFTE_mean':>10s} {'HFTE_p95':>10s}")
    for seq in sequences:
        trace = traces.get(seq)
        if trace is None:
            print(f"{seq:40s} {'-':>8s} {'-':>10s} {'-':>10s} {'-':>10s} {'-':>10s}")
            continue
        stats = trace.stats()
        print(
            f"{seq:40s} {trace.frame_count:8d} "
            f"{stats.get('FCD_mean', float('nan')):10.4f} "
            f"{stats.get('FCD_p95', float('nan')):10.4f} "
            f"{stats.get('HFTE_mean', float('nan')):10.4f} "
            f"{stats.get('HFTE_p95', float('nan')):10.4f}"
        )
    print()


def aggregate_metric(values: Sequence[float]) -> Mapping[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    max_val = float(np.max(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "mean": mean,
        "median": median,
        "std": std,
        "ci95": ci95,
        "max": max_val,
        "count": int(arr.size),
    }


def summarize_runs(
    runs: Sequence[Tuple[str, Mapping[str, TemporalTrace]]],
    sequences: Sequence[str],
    metrics: Sequence[str],
    baseline_label: Optional[str] = None,
) -> List[Mapping[str, Any]]:
    if not sequences or not runs:
        return []

    label_to_stats: Dict[str, Dict[str, Mapping[str, float]]] = {}
    for label, trace_map in runs:
        metric_stats: Dict[str, Mapping[str, float]] = {}
        for metric in metrics:
            field = SUMMARY_METRIC_FIELDS[metric]
            values: List[float] = []
            for seq in sequences:
                trace = trace_map.get(seq)
                if trace is None:
                    continue
                stats = trace.stats()
                value = stats.get(field)
                if value is None:
                    continue
                values.append(float(value))
            agg = aggregate_metric(values)
            if agg:
                metric_stats[metric] = agg
        if metric_stats:
            label_to_stats[label] = metric_stats

    if not label_to_stats:
        return []

    if baseline_label is None:
        baseline_label = next(iter(label_to_stats.keys()))
    elif baseline_label not in label_to_stats:
        raise ValueError(
            f"Baseline label '{baseline_label}' not found. Available labels: {sorted(label_to_stats.keys())}."
        )

    rows: List[Mapping[str, Any]] = []
    for label, metric_stats in label_to_stats.items():
        for metric in metrics:
            agg = metric_stats.get(metric)
            if not agg:
                continue
            baseline_mean = label_to_stats.get(baseline_label, {}).get(metric, {}).get("mean")
            if baseline_mean is None:
                baseline_mean = agg["mean"]
            delta = agg["mean"] - baseline_mean
            rows.append(
                {
                    "label": label,
                    "metric": metric,
                    "mean": agg["mean"],
                    "median": agg["median"],
                    "ci95": agg["ci95"],
                    "std": agg["std"],
                    "max": agg["max"],
                    "count": agg["count"],
                    "delta_vs_base": delta,
                }
            )

    return rows


def print_aggregate_table(rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return

    print("Aggregated statistics")
    print("---------------------")
    header = (
        f"{'Label':20s} {'Metric':>8s} {'Count':>8s} {'Mean':>10s} {'Median':>10s} "
        f"{'CI95':>10s} {'Std':>10s} {'Max':>10s} {'Δ vs base':>12s}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['label']:20s} {row['metric']:>8s} {row['count']:8d} "
            f"{row['mean']:10.4f} {row['median']:10.4f} {row['ci95']:10.4f} "
            f"{row['std']:10.4f} {row['max']:10.4f} {row['delta_vs_base']:12.4f}"
        )
    print()


def write_summary_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["label", "metric", "count", "mean", "median", "ci95", "std", "max", "delta_vs_base"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    print(f"Wrote summary CSV to {path}")


def plot_sequences(
    output_path: Path,
    dpi: int,
    runs: Sequence[Tuple[str, Mapping[str, TemporalTrace]]],
    sequences: Sequence[str],
    rolling: int,
) -> None:
    if not sequences:
        print("No sequences to plot; skipping figure generation.")
        return

    # Use a non-interactive backend since we only save figures.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_sequences = len(sequences)
    fig, axes = plt.subplots(
        num_sequences, 2, figsize=(10, 3.0 * num_sequences), sharex="col", squeeze=False
    )

    for row_idx, sequence_id in enumerate(sequences):
        ax_fcd, ax_hfte = axes[row_idx]
        for label, trace_map in runs:
            trace = trace_map.get(sequence_id)
            if trace is None:
                continue
            frames = trace.frame
            fcd_vals = rolling_mean(trace.fcd, rolling)
            hfte_vals = rolling_mean(trace.hfte, rolling)
            ax_fcd.plot(frames, fcd_vals, label=label)
            ax_hfte.plot(frames, hfte_vals, label=label)

        ax_fcd.set_title(f"{sequence_id} — FCD")
        ax_fcd.set_ylabel("FCD")
        ax_fcd.grid(True, alpha=0.3, linestyle="--")

        ax_hfte.set_title(f"{sequence_id} — HFTE")
        ax_hfte.set_xlabel("Frame")
        ax_hfte.set_ylabel("HFTE")
        ax_hfte.grid(True, alpha=0.3, linestyle="--")

        if row_idx == 0:
            ax_fcd.legend(loc="upper right")
            ax_hfte.legend(loc="upper right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"Wrote plot to {output_path}")


def main() -> None:
    args = parse_args()
    try:
        summary_metrics = parse_summary_metrics(args.summary_metrics)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    labels = ensure_labels(args.log_dirs, args.labels)

    runs: List[Tuple[str, Dict[str, TemporalTrace]]] = []
    for label, log_dir in zip(labels, args.log_dirs):
        if not log_dir.exists():
            print(f"Warning: {log_dir} does not exist; skipping.", file=sys.stderr)
            continue
        traces = collect_traces(log_dir)
        runs.append((label, traces))
        if args.list_only:
            print(f"[{label}] {sorted(traces.keys())}")

    if args.list_only:
        return

    if not runs:
        print("No valid log directories found.")
        return

    universe: MutableMapping[str, None] = {}
    for _, traces in runs:
        for name in traces.keys():
            universe[name] = None

    selected_sequences = filter_sequences(universe.keys(), args.sequences)

    for label, traces in runs:
        print_summary(label, traces, selected_sequences)

    try:
        summary_rows = summarize_runs(
            runs,
            selected_sequences,
            summary_metrics,
            baseline_label=args.baseline_label,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    if summary_rows:
        print_aggregate_table(summary_rows)
        if args.summary_csv:
            write_summary_csv(args.summary_csv, summary_rows)
    elif args.summary_csv:
        print("No aggregate data available; summary CSV not written.", file=sys.stderr)

    if args.output:
        plot_sequences(args.output, args.dpi, runs, selected_sequences, args.rolling)


if __name__ == "__main__":
    main()
