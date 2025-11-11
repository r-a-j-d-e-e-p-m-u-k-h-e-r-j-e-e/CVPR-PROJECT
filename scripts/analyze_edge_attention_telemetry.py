#!/usr/bin/env python3
"""Analyze EC-TSS edge-attention telemetry exports.

This utility ingests one or more JSONL telemetry files produced by
`run_temporal_benchmark.py --edge-attention-telemetry-jsonl ...` and surfaces
how the adaptive gating behaved. It reports dataset-level activation rates,
gain statistics, and their correlation with the tail-metric improvements so we
can quantify whether the edge-aware confidence gate actually helped.
"""

from __future__ import annotations

import argparse
import json
import math
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


@dataclass
class RunningStats:
    """Track the running mean for optional values."""

    total: float = 0.0
    count: int = 0

    def add(self, value: float | None) -> None:
        if value is None:
            return
        if isinstance(value, (int, float)) and math.isfinite(value):
            self.total += float(value)
            self.count += 1

    def mean(self) -> float | None:
        if self.count == 0:
            return None
        return self.total / self.count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--telemetry-jsonl",
        nargs="+",
        required=True,
        help="One or more telemetry JSONL files from run_temporal_benchmark.py.",
    )
    parser.add_argument(
        "--output-json",
        help="Optional path to write a structured JSON summary for downstream analysis.",
    )
    parser.add_argument(
        "--sequence-report-csv",
        help="Optional path to write per-sequence readiness details for further inspection.",
    )
    parser.add_argument(
        "--blocking-report-csv",
        help="Optional path to write per-dataset blocking stats for targeted reruns.",
    )
    parser.add_argument(
        "--dataset-throughput-json",
        type=str,
        default=None,
        help=(
            "Optional path to a JSON file mapping dataset names to sequences/hour. "
            "Overrides the global throughput estimate when computing dataset ETAs."
        ),
    )
    parser.add_argument(
        "--dataset-weight-json",
        type=str,
        default=None,
        help=(
            "Optional path to a JSON file mapping dataset names to weighting factors. "
            "Weighted readiness/ETA calculations will honor these priorities."
        ),
    )
    parser.add_argument(
        "--baseline-summary-json",
        type=str,
        default=None,
        help=(
            "Optional path to a prior analyzer JSON summary for novelty delta reporting. "
            "When set, the report will highlight readiness improvements/regressions versus the baseline."
        ),
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="How many high-activation sequences to print (default: 5).",
    )
    parser.add_argument(
        "--top-blockers",
        type=int,
        default=5,
        help="How many blocking sequences (largest shortfalls/missing metrics) to print (default: 5).",
    )
    parser.add_argument(
        "--activation-threshold",
        type=float,
        default=0.2,
        help="Activation rate threshold for bucketized summaries (default: 0.2).",
    )
    parser.add_argument(
        "--novelty-target-activation",
        type=float,
        default=0.35,
        help="Edge-attention activation rate required for a sequence to count toward novelty readiness (default: 0.35).",
    )
    parser.add_argument(
        "--novelty-target-tail-hfte",
        type=float,
        default=1.5,
        help="Tail HFTE percent improvement required for novelty readiness (default: 1.5).",
    )
    parser.add_argument(
        "--novelty-target-tail-fcd",
        type=float,
        default=1.5,
        help="Tail FCD percent improvement required for novelty readiness (default: 1.5).",
    )
    parser.add_argument(
        "--novelty-target-edge-consistency",
        type=float,
        default=None,
        help=(
            "Edge consistency gain percent required for novelty readiness; "
            "omit to disable this component."
        ),
    )
    parser.add_argument(
        "--novelty-target-readiness-fraction",
        type=float,
        default=0.6,
        help=(
            "Fraction of sequences that must meet the activation + tail gain targets "
            "before we consider the novelty goal achieved (default: 0.6)."
        ),
    )
    parser.add_argument(
        "--near-ready-delta",
        type=float,
        default=0.05,
        help=(
            "Absolute shortfall tolerance (in activation/tail-gain units) used to flag near-ready "
            "sequences that are within reach of the novelty targets (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--readiness-throughput-seqs-per-hour",
        type=float,
        default=None,
        help=(
            "Optional throughput estimate (sequences/hour) for future telemetry runs. "
            "Used to convert the remaining ready-sequence gap into an ETA."
        ),
    )
    parser.add_argument(
        "--readiness-confidence-alpha",
        type=float,
        default=0.05,
        help=(
            "Two-sided alpha for the Wilson confidence interval on readiness fractions "
            "(default: 0.05 for a 95% CI). Set to 0 or a negative value to disable CI reporting."
        ),
    )
    return parser.parse_args()


def _load_entries(paths: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    entries: list[dict[str, Any]] = []
    file_entry_counts: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Telemetry file not found: {path}")
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    entry = json.loads(stripped)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Failed to parse JSON in {path} at line {line_number}: {error}"
                    ) from error
                entries.append(entry)
                count += 1
        file_entry_counts[str(path.resolve())] = count
    return entries, file_entry_counts


def _load_dataset_throughputs(path_str: str | None) -> dict[str, float]:
    """Load dataset throughput overrides from a JSON file."""

    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset throughput file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Dataset throughput JSON must be an object mapping dataset -> seq/hr.")
    overrides: dict[str, float] = {}
    for key, value in data.items():
        if not isinstance(value, (int, float)):
            raise ValueError(f"Throughput for dataset '{key}' must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"Throughput for dataset '{key}' must be a positive finite number.")
        overrides[str(key)] = numeric
    return overrides


def _load_dataset_weights(path_str: str | None) -> dict[str, float]:
    """Load dataset weighting factors from a JSON file."""

    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset weight file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Dataset weight JSON must be an object mapping dataset -> weight.")
    weights: dict[str, float] = {}
    for key, value in data.items():
        if not isinstance(value, (int, float)):
            raise ValueError(f"Weight for dataset '{key}' must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"Weight for dataset '{key}' must be a positive finite number.")
        weights[str(key)] = numeric
    return weights


def _load_baseline_summary(path_str: str | None) -> dict[str, Any] | None:
    """Load a previously exported analyzer summary for delta comparisons."""

    if not path_str:
        return None
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Baseline summary file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Baseline summary JSON must be an object.")
    return data


def _finite_trace(values: Iterable[Any]) -> list[float]:
    finite: list[float] = []
    for value in values:
        if isinstance(value, (int, float)):
            numeric = float(value)
            if math.isfinite(numeric):
                finite.append(numeric)
    return finite


def _extract_gain_stats(entry: dict[str, Any]) -> dict[str, Any]:
    edge_block = entry.get("edge_attention", {})
    gain_stats = edge_block.get("gain_stats", {})
    gain_trace = edge_block.get("gain_trace") or []
    finite_trace = _finite_trace(gain_trace)
    return {
        "mean": gain_stats.get("mean"),
        "std": gain_stats.get("std"),
        "min": gain_stats.get("min"),
        "max": gain_stats.get("max"),
        "last": gain_stats.get("last"),
        "dev_mean": gain_stats.get("dev_mean"),
        "dev_p95": gain_stats.get("dev_p95"),
        "active_rate": gain_stats.get("active_rate"),
        "trace_length": len(finite_trace),
        "trace_mean": float(np.mean(finite_trace)) if finite_trace else None,
    }


def _extract_tail_gains(entry: dict[str, Any]) -> dict[str, Any]:
    tails = entry.get("tail_gains", {})
    return {
        "TailGain_FCD_percent": tails.get("TailGain_FCD_percent"),
        "TailGain_HFTE_percent": tails.get("TailGain_HFTE_percent"),
        "EdgeConsistencyGain_percent": tails.get("EdgeConsistencyGain_percent"),
    }


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
    return None


def _wilson_interval(successes: int, total: int, alpha: float | None) -> tuple[float, float] | None:
    """Return the two-sided Wilson confidence interval for a binomial proportion."""

    if (
        not isinstance(alpha, (int, float))
        or alpha <= 0.0
        or alpha >= 1.0
        or not isinstance(total, (int, float))
        or total <= 0
    ):
        return None
    clamped_successes = min(max(int(successes), 0), int(total))
    total_int = int(total)
    if total_int == 0:
        return None
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    phat = clamped_successes / total_int
    denom = 1.0 + (z * z) / total_int
    center = phat + (z * z) / (2.0 * total_int)
    radius = z * math.sqrt(
        (phat * (1.0 - phat) / total_int) + (z * z) / (4.0 * total_int * total_int)
    )
    lower = (center - radius) / denom
    upper = (center + radius) / denom
    return max(0.0, lower), min(1.0, upper)


def _two_proportion_z_test(
    current_successes: int,
    current_total: int,
    baseline_successes: int,
    baseline_total: int,
) -> dict[str, float] | None:
    """Run a two-proportion z-test; returns z-score/p-value if computable."""

    if min(current_total, baseline_total) <= 0:
        return None
    if any(value < 0 for value in [current_successes, baseline_successes]):
        return None
    current_failures = current_total - current_successes
    baseline_failures = baseline_total - baseline_successes
    if current_failures < 0 or baseline_failures < 0:
        return None
    pooled_total = current_total + baseline_total
    pooled_successes = current_successes + baseline_successes
    if pooled_total == 0:
        return None
    pooled_rate = pooled_successes / pooled_total
    denominator = pooled_rate * (1.0 - pooled_rate)
    if denominator <= 0:
        return None
    standard_error = math.sqrt(
        denominator * (1.0 / current_total + 1.0 / baseline_total)
    )
    if standard_error == 0:
        return None
    current_fraction = current_successes / current_total
    baseline_fraction = baseline_successes / baseline_total
    clamp = lambda value: min(1.0, max(0.0, value))
    try:
        effect_size = 2.0 * math.asin(math.sqrt(clamp(current_fraction))) - 2.0 * math.asin(
            math.sqrt(clamp(baseline_fraction))
        )
    except ValueError:
        effect_size = None
    z_score = (current_fraction - baseline_fraction) / standard_error
    normal = NormalDist()
    p_value = 2.0 * (1.0 - normal.cdf(abs(z_score)))
    return {
        "z_score": z_score,
        "p_value": p_value,
        "delta": current_fraction - baseline_fraction,
        "effect_size_h": effect_size,
    }


def _effect_size_label(effect_size: float | None) -> str | None:
    """Return a simple descriptor for Cohen's h magnitude/direction."""

    if not isinstance(effect_size, (int, float)) or not math.isfinite(effect_size):
        return None
    magnitude = abs(effect_size)
    if magnitude < 0.2:
        bucket = "negligible"
    elif magnitude < 0.5:
        bucket = "small"
    elif magnitude < 0.8:
        bucket = "medium"
    else:
        bucket = "large"
    if effect_size > 0:
        direction = "lift"
    elif effect_size < 0:
        direction = "drop"
    else:
        direction = "change"
    return f"{bucket} {direction}"


def _sequences_needed_for_fraction(
    ready: int,
    total: int,
    target_fraction: float | None,
) -> int | None:
    """Return how many additional ready sequences are needed to hit the target."""

    if target_fraction is None or target_fraction <= 0:
        return 0
    if total <= 0:
        return None
    if target_fraction >= 1.0:
        return 0 if ready >= total else None

    current_fraction = ready / total
    if current_fraction >= target_fraction:
        return 0

    numerator = target_fraction * total - ready
    denominator = 1.0 - target_fraction
    needed = math.ceil(max(0.0, numerator) / denominator)
    return int(needed)


def summarize(
    entries: Sequence[dict[str, Any]],
    activation_threshold: float,
    novelty_targets: dict[str, float],
    near_ready_delta: float | None,
    throughput_sequences_per_hour: float | None,
    dataset_throughputs: Mapping[str, float] | None,
    dataset_weights: Mapping[str, float] | None,
    readiness_confidence_alpha: float | None,
) -> dict[str, Any]:
    dataset_stats: dict[str, Dict[str, RunningStats]] = defaultdict(lambda: defaultdict(RunningStats))
    dataset_counts: dict[str, int] = defaultdict(int)
    edge_consistency_target = novelty_targets.get("edge_consistency")
    component_order = ["activation", "tail_hfte", "tail_fcd"]
    if edge_consistency_target is not None:
        component_order.append("edge_consistency")
    dataset_throughput_overrides: dict[str, float] = {}
    if dataset_throughputs:
        for key, value in dataset_throughputs.items():
            if isinstance(value, (int, float)) and value > 0.0:
                dataset_throughput_overrides[str(key)] = float(value)
    dataset_weight_overrides: dict[str, float] = {}
    if dataset_weights:
        for key, value in dataset_weights.items():
            if isinstance(value, (int, float)) and value > 0.0:
                dataset_weight_overrides[str(key)] = float(value)
    gain_partition_metrics = ["tail_hfte", "tail_fcd"]
    if edge_consistency_target is not None:
        gain_partition_metrics.append("edge_consistency")

    def _partition_factory() -> dict[str, RunningStats]:
        return {
            "ready": RunningStats(),
            "blocking": RunningStats(),
        }

    dataset_gain_partitions: defaultdict[
        str, defaultdict[str, dict[str, RunningStats]]
    ] = defaultdict(lambda: defaultdict(_partition_factory))
    global_gain_partitions: defaultdict[str, dict[str, RunningStats]] = defaultdict(
        _partition_factory
    )

    def make_ready_counts() -> dict[str, int]:
        counts = {"ready": 0}
        for component in component_order:
            counts[component] = 0
        return counts

    def make_block_counts() -> dict[str, int]:
        return {component: 0 for component in component_order}

    def make_shortfall_stats() -> dict[str, RunningStats]:
        return {component: RunningStats() for component in component_order}

    def make_missing_counts() -> dict[str, int]:
        return {component: 0 for component in component_order}

    def make_near_ready_counts() -> dict[str, int]:
        counts = {component: 0 for component in component_order}
        counts["all_components"] = 0
        return counts

    dataset_ready_counts: dict[str, dict[str, int]] = defaultdict(make_ready_counts)
    dataset_block_counts: dict[str, dict[str, int]] = defaultdict(make_block_counts)
    dataset_combo_block_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    global_stats: dict[str, RunningStats] = defaultdict(RunningStats)
    activation_pairs_hfte: list[tuple[float, float]] = []
    activation_pairs_fcd: list[tuple[float, float]] = []
    top_sequences: list[dict[str, Any]] = []
    blocking_sequences: list[dict[str, Any]] = []
    bucket_stats: dict[str, Dict[str, RunningStats]] = {
        "high": defaultdict(RunningStats),
        "low": defaultdict(RunningStats),
        "missing": defaultdict(RunningStats),
    }
    bucket_counts: dict[str, int] = {key: 0 for key in bucket_stats}
    component_shortfall_stats: dict[str, RunningStats] = {
        component: RunningStats() for component in component_order
    }
    dataset_shortfall_stats: dict[str, dict[str, RunningStats]] = defaultdict(make_shortfall_stats)
    dataset_activation_pairs_hfte: dict[str, list[tuple[float, float]]] = defaultdict(list)
    dataset_activation_pairs_fcd: dict[str, list[tuple[float, float]]] = defaultdict(list)
    component_missing_counts: dict[str, int] = {component: 0 for component in component_order}
    dataset_missing_counts: dict[str, dict[str, int]] = defaultdict(make_missing_counts)
    dataset_near_ready_counts: dict[str, dict[str, int]] = defaultdict(make_near_ready_counts)
    activation_target = novelty_targets.get("activation")
    tail_hfte_target = novelty_targets.get("tail_hfte")
    tail_fcd_target = novelty_targets.get("tail_fcd")
    near_ready_threshold: float | None = (
        float(near_ready_delta)
        if isinstance(near_ready_delta, (int, float)) and near_ready_delta >= 0.0
        else None
    )
    throughput_estimate: float | None = (
        float(throughput_sequences_per_hour)
        if isinstance(throughput_sequences_per_hour, (int, float))
        and throughput_sequences_per_hour > 0.0
        else None
    )
    readiness_ci_alpha: float | None = (
        float(readiness_confidence_alpha)
        if isinstance(readiness_confidence_alpha, (int, float))
        and 0.0 < readiness_confidence_alpha < 1.0
        else None
    )

    ready_sequences = 0
    activation_ready = 0
    tail_hfte_ready = 0
    tail_fcd_ready = 0
    edge_consistency_ready = 0
    component_block_counts: dict[str, int] = {component: 0 for component in component_order}
    combo_block_counts: dict[str, int] = defaultdict(int)
    near_ready_component_counts: dict[str, int] = {component: 0 for component in component_order}
    near_ready_all_components = 0
    weighted_total_sequences = 0.0
    weighted_ready_sequences_total = 0.0
    weighted_component_ready_sequences: dict[str, float] = {
        component: 0.0 for component in component_order
    }
    weighted_near_ready_component_counts: dict[str, float] = {
        component: 0.0 for component in component_order
    }
    weighted_near_ready_component_counts["all_components"] = 0.0

    for entry in entries:
        dataset = entry.get("dataset", "unknown")
        sequence = entry.get("sequence", "unknown")
        dataset_counts[dataset] += 1
        gain_stats = _extract_gain_stats(entry)
        tails = _extract_tail_gains(entry)

        def add_stat(bucket: dict[str, RunningStats], key: str, value: Any) -> None:
            bucket[key].add(_safe_float(value))

        add_stat(dataset_stats[dataset], "gain_mean", gain_stats["mean"])
        add_stat(dataset_stats[dataset], "gain_std", gain_stats["std"])
        add_stat(dataset_stats[dataset], "gain_dev_mean", gain_stats["dev_mean"])
        add_stat(dataset_stats[dataset], "gain_active_rate", gain_stats["active_rate"])
        add_stat(dataset_stats[dataset], "tail_gain_hfte", tails["TailGain_HFTE_percent"])
        add_stat(dataset_stats[dataset], "tail_gain_fcd", tails["TailGain_FCD_percent"])
        add_stat(dataset_stats[dataset], "edge_consistency_gain", tails["EdgeConsistencyGain_percent"])
        add_stat(dataset_stats[dataset], "trace_length", gain_stats["trace_length"])
        edge_consistency_gain = _safe_float(tails["EdgeConsistencyGain_percent"])

        add_stat(global_stats, "gain_mean", gain_stats["mean"])
        add_stat(global_stats, "gain_active_rate", gain_stats["active_rate"])
        add_stat(global_stats, "tail_gain_hfte", tails["TailGain_HFTE_percent"])
        add_stat(global_stats, "tail_gain_fcd", tails["TailGain_FCD_percent"])
        add_stat(global_stats, "edge_consistency_gain", edge_consistency_gain)
        add_stat(global_stats, "trace_length", gain_stats["trace_length"])

        active_rate = _safe_float(gain_stats["active_rate"])
        tail_gain_hfte = _safe_float(tails["TailGain_HFTE_percent"])
        tail_gain_fcd = _safe_float(tails["TailGain_FCD_percent"])
        activation_missing = activation_target is not None and active_rate is None
        tail_hfte_missing = tail_hfte_target is not None and tail_gain_hfte is None
        tail_fcd_missing = tail_fcd_target is not None and tail_gain_fcd is None
        edge_consistency_missing = (
            edge_consistency_target is not None and edge_consistency_gain is None
        )
        meets_edge_consistency = (
            edge_consistency_target is None
            or (
                edge_consistency_gain is not None
                and edge_consistency_gain >= edge_consistency_target
            )
        )
        if active_rate is not None and tail_gain_hfte is not None:
            activation_pairs_hfte.append((active_rate, tail_gain_hfte))
            dataset_activation_pairs_hfte[dataset].append((active_rate, tail_gain_hfte))
        if active_rate is not None and tail_gain_fcd is not None:
            activation_pairs_fcd.append((active_rate, tail_gain_fcd))
            dataset_activation_pairs_fcd[dataset].append((active_rate, tail_gain_fcd))

        if active_rate is None:
            bucket_key = "missing"
        elif active_rate >= activation_threshold:
            bucket_key = "high"
        else:
            bucket_key = "low"
        bucket_counts[bucket_key] += 1
        bucket_stats[bucket_key]["gain_active_rate"].add(active_rate)
        bucket_stats[bucket_key]["tail_gain_hfte"].add(tail_gain_hfte)
        bucket_stats[bucket_key]["tail_gain_fcd"].add(tail_gain_fcd)
        bucket_stats[bucket_key]["gain_mean"].add(_safe_float(gain_stats["mean"]))

        meets_activation = (
            active_rate is not None
            and activation_target is not None
            and active_rate >= activation_target
        )
        meets_tail_hfte = (
            tail_gain_hfte is not None
            and tail_hfte_target is not None
            and tail_gain_hfte >= tail_hfte_target
        )
        meets_tail_fcd = (
            tail_gain_fcd is not None
            and tail_fcd_target is not None
            and tail_gain_fcd >= tail_fcd_target
        )

        activation_shortfall_value: float | None = None
        tail_hfte_shortfall_value: float | None = None
        tail_fcd_shortfall_value: float | None = None
        edge_consistency_shortfall_value: float | None = None
        if activation_target is not None:
            if activation_missing:
                component_missing_counts["activation"] += 1
                dataset_missing_counts[dataset]["activation"] += 1
            else:
                activation_shortfall_value = max(0.0, activation_target - active_rate)
                if not meets_activation:
                    component_shortfall_stats["activation"].add(activation_shortfall_value)
                    dataset_shortfall_stats[dataset]["activation"].add(activation_shortfall_value)
        if tail_hfte_target is not None:
            if tail_hfte_missing:
                component_missing_counts["tail_hfte"] += 1
                dataset_missing_counts[dataset]["tail_hfte"] += 1
            else:
                tail_hfte_shortfall_value = max(0.0, tail_hfte_target - tail_gain_hfte)
                if not meets_tail_hfte:
                    component_shortfall_stats["tail_hfte"].add(tail_hfte_shortfall_value)
                    dataset_shortfall_stats[dataset]["tail_hfte"].add(tail_hfte_shortfall_value)
        if tail_fcd_target is not None:
            if tail_fcd_missing:
                component_missing_counts["tail_fcd"] += 1
                dataset_missing_counts[dataset]["tail_fcd"] += 1
            else:
                tail_fcd_shortfall_value = max(0.0, tail_fcd_target - tail_gain_fcd)
                if not meets_tail_fcd:
                    component_shortfall_stats["tail_fcd"].add(tail_fcd_shortfall_value)
                    dataset_shortfall_stats[dataset]["tail_fcd"].add(tail_fcd_shortfall_value)
        if edge_consistency_target is not None:
            if edge_consistency_missing:
                component_missing_counts["edge_consistency"] += 1
                dataset_missing_counts[dataset]["edge_consistency"] += 1
            else:
                edge_consistency_shortfall_value = max(
                    0.0, edge_consistency_target - edge_consistency_gain
                )
                if not meets_edge_consistency:
                    component_shortfall_stats["edge_consistency"].add(
                        edge_consistency_shortfall_value
                    )
                    dataset_shortfall_stats[dataset]["edge_consistency"].add(
                        edge_consistency_shortfall_value
                    )

        dataset_ready = dataset_ready_counts[dataset]
        if meets_activation:
            activation_ready += 1
            dataset_ready["activation"] += 1
        if meets_tail_hfte:
            tail_hfte_ready += 1
            dataset_ready["tail_hfte"] += 1
        if meets_tail_fcd:
            tail_fcd_ready += 1
            dataset_ready["tail_fcd"] += 1
        if edge_consistency_target is not None and meets_edge_consistency:
            edge_consistency_ready += 1
            dataset_ready["edge_consistency"] += 1
        overall_ready = meets_activation and meets_tail_hfte and meets_tail_fcd
        if edge_consistency_target is not None:
            overall_ready = overall_ready and meets_edge_consistency
        if overall_ready:
            ready_sequences += 1
            dataset_ready["ready"] += 1

        readiness_bucket = "ready" if overall_ready else "blocking"
        for metric_key, metric_value in (
            ("tail_hfte", tail_gain_hfte),
            ("tail_fcd", tail_gain_fcd),
            ("edge_consistency", edge_consistency_gain),
        ):
            if metric_key == "edge_consistency" and edge_consistency_target is None:
                continue
            if metric_value is None:
                continue
            dataset_gain_partitions[dataset][metric_key][readiness_bucket].add(metric_value)
            global_gain_partitions[metric_key][readiness_bucket].add(metric_value)

        blocking_components: list[str] = []
        if not meets_activation:
            blocking_components.append("activation")
        if not meets_tail_hfte:
            blocking_components.append("tail_hfte")
        if not meets_tail_fcd:
            blocking_components.append("tail_fcd")
        if edge_consistency_target is not None and not meets_edge_consistency:
            blocking_components.append("edge_consistency")

        near_ready_activation = False
        near_ready_tail_hfte = False
        near_ready_tail_fcd = False
        near_ready_edge_consistency = False
        near_ready_overall = False
        if near_ready_threshold is not None:
            if (
                not meets_activation
                and not activation_missing
                and activation_shortfall_value is not None
                and activation_shortfall_value <= near_ready_threshold
            ):
                near_ready_activation = True
                near_ready_component_counts["activation"] += 1
                dataset_near_ready_counts[dataset]["activation"] += 1
            if (
                not meets_tail_hfte
                and not tail_hfte_missing
                and tail_hfte_shortfall_value is not None
                and tail_hfte_shortfall_value <= near_ready_threshold
            ):
                near_ready_tail_hfte = True
                near_ready_component_counts["tail_hfte"] += 1
                dataset_near_ready_counts[dataset]["tail_hfte"] += 1
            if (
                not meets_tail_fcd
                and not tail_fcd_missing
                and tail_fcd_shortfall_value is not None
                and tail_fcd_shortfall_value <= near_ready_threshold
            ):
                near_ready_tail_fcd = True
                near_ready_component_counts["tail_fcd"] += 1
                dataset_near_ready_counts[dataset]["tail_fcd"] += 1
            if (
                edge_consistency_target is not None
                and not meets_edge_consistency
                and not edge_consistency_missing
                and edge_consistency_shortfall_value is not None
                and edge_consistency_shortfall_value <= near_ready_threshold
            ):
                near_ready_edge_consistency = True
                near_ready_component_counts["edge_consistency"] += 1
                dataset_near_ready_counts[dataset]["edge_consistency"] += 1
            all_components_observed = not (
                activation_missing
                or tail_hfte_missing
                or tail_fcd_missing
                or edge_consistency_missing
            )
            if blocking_components and all_components_observed:
                within_delta = True
                if not meets_activation:
                    within_delta = within_delta and (
                        activation_shortfall_value is not None
                        and activation_shortfall_value <= near_ready_threshold
                    )
                if not meets_tail_hfte:
                    within_delta = within_delta and (
                        tail_hfte_shortfall_value is not None
                        and tail_hfte_shortfall_value <= near_ready_threshold
                    )
                if not meets_tail_fcd:
                    within_delta = within_delta and (
                        tail_fcd_shortfall_value is not None
                        and tail_fcd_shortfall_value <= near_ready_threshold
                    )
                if edge_consistency_target is not None and not meets_edge_consistency:
                    within_delta = within_delta and (
                        edge_consistency_shortfall_value is not None
                        and edge_consistency_shortfall_value <= near_ready_threshold
                    )
                if within_delta:
                    near_ready_overall = True
                    near_ready_all_components += 1
                    dataset_near_ready_counts[dataset]["all_components"] += 1

        if blocking_components:
            for component in blocking_components:
                component_block_counts[component] += 1
                dataset_block_counts[dataset][component] += 1
            combo_block_counts["+".join(blocking_components)] += 1
            dataset_combo_block_counts[dataset]["+".join(blocking_components)] += 1
        else:
            combo_block_counts["ready"] += 1
            dataset_combo_block_counts[dataset]["ready"] += 1

        shortfall_values = [
            value
            for value in (
                activation_shortfall_value,
                tail_hfte_shortfall_value,
                tail_fcd_shortfall_value,
                edge_consistency_shortfall_value,
            )
            if isinstance(value, (int, float))
        ]
        shortfall_sum = float(sum(shortfall_values)) if shortfall_values else 0.0
        missing_components = []
        if activation_missing:
            missing_components.append("activation")
        if tail_hfte_missing:
            missing_components.append("tail_hfte")
        if tail_fcd_missing:
            missing_components.append("tail_fcd")
        if edge_consistency_missing:
            missing_components.append("edge_consistency")
        entry_record = {
            "dataset": dataset,
            "sequence": sequence,
            "active_rate": active_rate,
            "gain_mean": _safe_float(gain_stats["mean"]),
            "tail_gain_hfte": tail_gain_hfte,
            "tail_gain_fcd": tail_gain_fcd,
            "edge_consistency_gain": edge_consistency_gain,
            "frames_processed": entry.get("frames_processed"),
            "ready_overall": overall_ready,
            "ready_activation": meets_activation,
            "ready_tail_hfte": meets_tail_hfte,
            "ready_tail_fcd": meets_tail_fcd,
            "ready_edge_consistency": (
                meets_edge_consistency if edge_consistency_target is not None else None
            ),
            "blocking_components": blocking_components,
            "activation_shortfall": activation_shortfall_value,
            "tail_hfte_shortfall": tail_hfte_shortfall_value,
            "tail_fcd_shortfall": tail_fcd_shortfall_value,
            "edge_consistency_shortfall": edge_consistency_shortfall_value,
            "missing_components": missing_components,
            "missing_component_count": len(missing_components),
            "shortfall_sum": shortfall_sum,
            "blocking_reason": "+".join(blocking_components) if blocking_components else "ready",
            "near_ready_overall": near_ready_overall,
            "near_ready_components": [
                component
                for component, flag in (
                    ("activation", near_ready_activation),
                    ("tail_hfte", near_ready_tail_hfte),
                    ("tail_fcd", near_ready_tail_fcd),
                    (
                        "edge_consistency",
                        near_ready_edge_consistency if edge_consistency_target is not None else False,
                    ),
                )
                if flag
            ],
            "near_ready_edge_consistency": (
                near_ready_edge_consistency if edge_consistency_target is not None else None
            ),
        }
        top_sequences.append(entry_record)
        if blocking_components:
            blocking_sequences.append(entry_record)

    def correlation(pairs: list[tuple[float, float]]) -> float | None:
        if len(pairs) < 2:
            return None
        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)
        if np.isclose(x.std(), 0.0) or np.isclose(y.std(), 0.0):
            return None
        return float(np.corrcoef(x, y)[0, 1])

    total_sequences = len(entries)
    target_fraction = novelty_targets.get("readiness_fraction", 0.0)
    readiness_fraction = ready_sequences / total_sequences if total_sequences else 0.0
    readiness_gap = max(0.0, target_fraction - readiness_fraction)
    sequences_needed = _sequences_needed_for_fraction(
        ready_sequences, total_sequences, target_fraction
    )
    component_fractions = {
        key: (count / total_sequences) if total_sequences else 0.0
        for key, count in component_block_counts.items()
    }

    summary = {
        "total_sequences": total_sequences,
        "datasets": {},
        "component_order": component_order,
        "global": {key: stats.mean() for key, stats in global_stats.items()},
        "correlations": {
            "active_rate_vs_tail_gain_hfte": correlation(activation_pairs_hfte),
            "active_rate_vs_tail_gain_fcd": correlation(activation_pairs_fcd),
        },
        "activation_buckets": {},
        "activation_threshold": activation_threshold,
        "novelty_progress": {
            "targets": novelty_targets,
            "ready_sequences": ready_sequences,
            "activation_ready_sequences": activation_ready,
            "tail_hfte_ready_sequences": tail_hfte_ready,
            "tail_fcd_ready_sequences": tail_fcd_ready,
            "edge_consistency_ready_sequences": (
                edge_consistency_ready if edge_consistency_target is not None else None
            ),
            "total_sequences": total_sequences,
            "readiness_fraction": readiness_fraction,
            "target_fraction": target_fraction,
            "readiness_gap": readiness_gap,
            "estimated_sequences_needed": sequences_needed,
            "throughput_sequences_per_hour": throughput_estimate,
            "estimated_hours_needed": (
                (sequences_needed / throughput_estimate)
                if (
                    throughput_estimate
                    and isinstance(sequences_needed, int)
                    and sequences_needed > 0
                )
                else 0.0
                if throughput_estimate and sequences_needed == 0
                else None
            ),
        },
        "blocking_analysis": {
            "component_counts": component_block_counts,
            "component_fractions": component_fractions,
            "component_shortfall_means": {
                key: stats.mean() for key, stats in component_shortfall_stats.items()
            },
            "component_missing_counts": component_missing_counts,
            "combo_counts": dict(combo_block_counts),
        },
    }
    if readiness_ci_alpha is not None:
        global_ci = _wilson_interval(ready_sequences, total_sequences, readiness_ci_alpha)
        if global_ci:
            ci_block: dict[str, Any] = {
                "lower": global_ci[0],
                "upper": global_ci[1],
                "alpha": readiness_ci_alpha,
            }
            if isinstance(target_fraction, (int, float)):
                margin_vs_target = global_ci[0] - target_fraction
                ci_block["margin_vs_target"] = margin_vs_target
                ci_block["clears_target"] = margin_vs_target >= 0.0
            summary["novelty_progress"]["ready_fraction_ci"] = ci_block
    gain_gap_summary: dict[str, dict[str, float | None]] = {}
    for metric_key in gain_partition_metrics:
        metric_stats = global_gain_partitions.get(metric_key)
        ready_mean = None
        blocking_mean = None
        gap_value = None
        if metric_stats:
            ready_mean = metric_stats["ready"].mean()
            blocking_mean = metric_stats["blocking"].mean()
            if ready_mean is not None and blocking_mean is not None:
                gap_value = ready_mean - blocking_mean
        gain_gap_summary[metric_key] = {
            "ready_mean": ready_mean,
            "blocking_mean": blocking_mean,
            "gain_gap": gap_value,
        }
    summary["gain_gap_analysis"] = gain_gap_summary
    if near_ready_threshold is not None:
        summary["near_readiness"] = {
            "delta": near_ready_threshold,
            "component_counts": near_ready_component_counts,
            "component_fractions": {
                key: (count / total_sequences) if total_sequences else 0.0
                for key, count in near_ready_component_counts.items()
            },
            "combined_count": near_ready_all_components,
            "combined_fraction": (
                near_ready_all_components / total_sequences if total_sequences else 0.0
            ),
        }

    dataset_eta_total = 0.0
    dataset_eta_any = False
    for dataset, stats_dict in dataset_stats.items():
        dataset_total = dataset_counts[dataset]
        ready_info = dataset_ready_counts[dataset]
        ready_fraction = (
            ready_info["ready"] / dataset_total if dataset_total else 0.0
        )
        activation_ready_fraction = (
            ready_info["activation"] / dataset_total if dataset_total else 0.0
        )
        tail_hfte_ready_fraction = (
            ready_info["tail_hfte"] / dataset_total if dataset_total else 0.0
        )
        tail_fcd_ready_fraction = (
            ready_info["tail_fcd"] / dataset_total if dataset_total else 0.0
        )
        edge_ready_fraction = None
        if edge_consistency_target is not None:
            edge_ready_fraction = (
                ready_info.get("edge_consistency", 0) / dataset_total if dataset_total else 0.0
            )
        dataset_corr_hfte = correlation(
            dataset_activation_pairs_hfte.get(dataset, [])
        )
        dataset_corr_fcd = correlation(
            dataset_activation_pairs_fcd.get(dataset, [])
        )
        near_ready_info = dataset_near_ready_counts[dataset]
        near_ready_fraction = (
            near_ready_info["all_components"] / dataset_total if dataset_total else 0.0
        )
        gain_gap_fields: dict[str, Any] = {}
        partitions = dataset_gain_partitions.get(dataset)
        for metric_key in gain_partition_metrics:
            ready_mean = None
            blocking_mean = None
            gap_value = None
            if partitions:
                metric_stats = partitions.get(metric_key)
                if metric_stats:
                    ready_mean = metric_stats["ready"].mean()
                    blocking_mean = metric_stats["blocking"].mean()
                    if ready_mean is not None and blocking_mean is not None:
                        gap_value = ready_mean - blocking_mean
            gain_gap_fields[f"{metric_key}_ready_mean"] = ready_mean
            gain_gap_fields[f"{metric_key}_blocking_mean"] = blocking_mean
            gain_gap_fields[f"{metric_key}_gain_gap"] = gap_value
        dataset_weight = dataset_weight_overrides.get(dataset, 1.0)
        summary["datasets"][dataset] = {
            "sequences": dataset_total,
            **{key: stats.mean() for key, stats in stats_dict.items()},
            "ready_sequences": ready_info["ready"],
            "activation_ready_sequences": ready_info["activation"],
            "tail_hfte_ready_sequences": ready_info["tail_hfte"],
            "tail_fcd_ready_sequences": ready_info["tail_fcd"],
            "ready_fraction": ready_fraction,
            "activation_ready_fraction": activation_ready_fraction,
            "tail_hfte_ready_fraction": tail_hfte_ready_fraction,
            "tail_fcd_ready_fraction": tail_fcd_ready_fraction,
            "edge_consistency_ready_sequences": (
                ready_info.get("edge_consistency") if edge_consistency_target is not None else None
            ),
            "edge_consistency_ready_fraction": edge_ready_fraction,
            "blocking_counts": dict(dataset_block_counts[dataset]),
            "blocking_combo_counts": dict(dataset_combo_block_counts[dataset]),
            "blocking_shortfall_means": {
                component: stats.mean()
                for component, stats in dataset_shortfall_stats[dataset].items()
            },
            "blocking_missing_counts": dict(dataset_missing_counts[dataset]),
            "ready_sequences_needed": _sequences_needed_for_fraction(
                ready_info["ready"], dataset_total, target_fraction
            ),
            "activation_tail_hfte_correlation": dataset_corr_hfte,
            "activation_tail_fcd_correlation": dataset_corr_fcd,
            "near_ready_sequences": near_ready_info["all_components"],
            "near_ready_fraction": near_ready_fraction,
            "near_ready_component_counts": dict(near_ready_info),
            "weight": dataset_weight,
            **gain_gap_fields,
        }
        if readiness_ci_alpha is not None and dataset_total > 0:
            dataset_ci = _wilson_interval(ready_info["ready"], dataset_total, readiness_ci_alpha)
            if dataset_ci:
                ci_block = {
                    "lower": dataset_ci[0],
                    "upper": dataset_ci[1],
                    "alpha": readiness_ci_alpha,
                }
                if isinstance(target_fraction, (int, float)):
                    margin_vs_target = dataset_ci[0] - target_fraction
                    ci_block["margin_vs_target"] = margin_vs_target
                    ci_block["clears_target"] = margin_vs_target >= 0.0
                summary["datasets"][dataset]["ready_fraction_ci"] = ci_block
        ready_needed = summary["datasets"][dataset]["ready_sequences_needed"]
        dataset_throughput = dataset_throughput_overrides.get(dataset, throughput_estimate)
        summary["datasets"][dataset]["throughput_sequences_per_hour"] = dataset_throughput
        ready_hours_needed: float | None
        if dataset_throughput and isinstance(ready_needed, int):
            ready_hours_needed = ready_needed / dataset_throughput if ready_needed > 0 else 0.0
        else:
            ready_hours_needed = None
        summary["datasets"][dataset]["ready_hours_needed"] = ready_hours_needed
        if ready_hours_needed is not None:
            dataset_eta_total += ready_hours_needed
            dataset_eta_any = True
        weighted_total_sequences += dataset_weight * dataset_total
        weighted_ready_sequences_total += dataset_weight * ready_info["ready"]
        for component in component_order:
            weighted_component_ready_sequences[component] += dataset_weight * ready_info.get(
                component, 0
            )
            weighted_near_ready_component_counts[component] += dataset_weight * near_ready_info.get(
                component, 0
            )
        weighted_near_ready_component_counts["all_components"] += dataset_weight * near_ready_info.get(
            "all_components", 0
        )

    weighted_readiness_fraction = (
        weighted_ready_sequences_total / weighted_total_sequences
        if weighted_total_sequences > 0.0
        else None
    )
    weighted_component_ready_fractions: dict[str, float | None] = {}
    if weighted_total_sequences > 0.0:
        for component, value in weighted_component_ready_sequences.items():
            weighted_component_ready_fractions[component] = value / weighted_total_sequences
    else:
        for component in component_order:
            weighted_component_ready_fractions[component] = None
    weighted_near_ready_fraction = (
        weighted_near_ready_component_counts["all_components"] / weighted_total_sequences
        if weighted_total_sequences > 0.0
        else None
    )
    weighted_gap_fraction: float | None = None
    weighted_ready_units_needed: float | None = None
    weighted_sequences_needed_estimate: int | None = None
    if (
        weighted_readiness_fraction is not None
        and isinstance(target_fraction, (int, float))
        and target_fraction > 0.0
        and weighted_total_sequences > 0.0
    ):
        weighted_gap_fraction = max(0.0, target_fraction - weighted_readiness_fraction)
        weighted_ready_units_needed = max(
            0.0,
            target_fraction * weighted_total_sequences - weighted_ready_sequences_total,
        )
        if weighted_ready_units_needed == 0.0:
            weighted_sequences_needed_estimate = 0
        else:
            avg_weight_per_sequence = (
                weighted_total_sequences / total_sequences if total_sequences > 0 else None
            )
            if avg_weight_per_sequence and avg_weight_per_sequence > 0.0:
                weighted_sequences_needed_estimate = int(
                    math.ceil(weighted_ready_units_needed / avg_weight_per_sequence)
                )
    summary["weighted_progress"] = {
        "weights_applied": bool(dataset_weight_overrides),
        "total_weighted_sequences": weighted_total_sequences,
        "ready_weighted_sequences": weighted_ready_sequences_total,
        "readiness_fraction": weighted_readiness_fraction,
        "component_ready_weighted_sequences": dict(weighted_component_ready_sequences),
        "component_ready_fractions": weighted_component_ready_fractions,
        "near_ready_weighted_sequences": weighted_near_ready_component_counts["all_components"],
        "near_ready_fraction": weighted_near_ready_fraction,
        "near_ready_component_counts": dict(weighted_near_ready_component_counts),
        "target_fraction": target_fraction,
        "readiness_gap": weighted_gap_fraction,
        "weighted_ready_units_needed": weighted_ready_units_needed,
        "estimated_sequences_needed": weighted_sequences_needed_estimate,
    }

    for bucket_key, stats_dict in bucket_stats.items():
        summary["activation_buckets"][bucket_key] = {
            "count": bucket_counts[bucket_key],
            **{key: stats.mean() for key, stats in stats_dict.items()},
        }

    top_sequences.sort(key=lambda item: (item["active_rate"] is None, -(item["active_rate"] or 0)))
    summary["top_sequences"] = top_sequences
    blocking_sequences.sort(
        key=lambda item: (
            item.get("missing_component_count", 0),
            item.get("shortfall_sum") or 0.0,
        ),
        reverse=True,
    )
    summary["blocking_sequences"] = blocking_sequences
    if dataset_eta_any:
        summary["novelty_progress"]["dataset_weighted_hours_needed"] = dataset_eta_total
        if summary["novelty_progress"].get("estimated_hours_needed") is None:
            summary["novelty_progress"]["estimated_hours_needed"] = dataset_eta_total
    return summary


def _ready_fraction(block: Mapping[str, Any], key: str, total_key: str = "total_sequences") -> float | None:
    """Helper to compute readiness fractions safely."""

    ready_value = block.get(key)
    total_value = block.get(total_key)
    if isinstance(ready_value, (int, float)) and isinstance(total_value, (int, float)) and total_value > 0:
        return float(ready_value) / float(total_value)
    return None


def build_novelty_comparison(
    summary: dict[str, Any],
    baseline: dict[str, Any],
    baseline_label: str | None,
    significance_alpha: float | None,
) -> dict[str, Any]:
    """Compare the current telemetry summary against a baseline run."""

    component_order = summary.get("component_order") or []
    current_novelty = summary.get("novelty_progress") or {}
    baseline_novelty = baseline.get("novelty_progress") or {}
    current_fraction = current_novelty.get("readiness_fraction")
    baseline_fraction = baseline_novelty.get("readiness_fraction")
    readiness_delta = None
    if isinstance(current_fraction, (int, float)) and isinstance(baseline_fraction, (int, float)):
        readiness_delta = current_fraction - baseline_fraction

    readiness_significance: dict[str, Any] | None = None
    if (
        isinstance(significance_alpha, (int, float))
        and 0.0 < significance_alpha < 1.0
        and isinstance(current_novelty.get("ready_sequences"), (int, float))
        and isinstance(current_novelty.get("total_sequences"), (int, float))
        and isinstance(baseline_novelty.get("ready_sequences"), (int, float))
        and isinstance(baseline_novelty.get("total_sequences"), (int, float))
    ):
        test_result = _two_proportion_z_test(
            int(current_novelty["ready_sequences"]),
            int(current_novelty["total_sequences"]),
            int(baseline_novelty["ready_sequences"]),
            int(baseline_novelty["total_sequences"]),
        )
        if test_result:
            readiness_significance = {
                **test_result,
                "alpha": significance_alpha,
                "is_significant": test_result["p_value"] < significance_alpha,
            }
            effect_label = _effect_size_label(test_result.get("effect_size_h"))
            if effect_label:
                readiness_significance["effect_size_label"] = effect_label

    comparison: dict[str, Any] = {
        "baseline_label": baseline_label,
        "global": {
            "current_ready_sequences": current_novelty.get("ready_sequences"),
            "current_total_sequences": current_novelty.get("total_sequences"),
            "current_readiness_fraction": current_fraction,
            "baseline_ready_sequences": baseline_novelty.get("ready_sequences"),
            "baseline_total_sequences": baseline_novelty.get("total_sequences"),
            "baseline_readiness_fraction": baseline_fraction,
            "readiness_fraction_delta": readiness_delta,
            "readiness_significance": readiness_significance,
        },
    }

    component_deltas: dict[str, dict[str, Any]] = {}
    for component in component_order:
        current_fraction_component = _ready_fraction(
            current_novelty, f"{component}_ready_sequences"
        )
        baseline_fraction_component = _ready_fraction(
            baseline_novelty, f"{component}_ready_sequences"
        )
        fraction_delta = None
        if (
            isinstance(current_fraction_component, (int, float))
            and isinstance(baseline_fraction_component, (int, float))
        ):
            fraction_delta = current_fraction_component - baseline_fraction_component
        current_ready_component = current_novelty.get(f"{component}_ready_sequences")
        baseline_ready_component = baseline_novelty.get(f"{component}_ready_sequences")
        current_total_sequences = current_novelty.get("total_sequences")
        baseline_total_sequences = baseline_novelty.get("total_sequences")
        component_entry: dict[str, Any] = {
            "current_fraction": current_fraction_component,
            "baseline_fraction": baseline_fraction_component,
            "delta": fraction_delta,
        }
        if (
            isinstance(significance_alpha, (int, float))
            and 0.0 < significance_alpha < 1.0
            and isinstance(current_total_sequences, (int, float))
            and isinstance(baseline_total_sequences, (int, float))
            and isinstance(current_ready_component, (int, float))
            and isinstance(baseline_ready_component, (int, float))
        ):
            component_test = _two_proportion_z_test(
                int(current_ready_component),
                int(current_total_sequences),
                int(baseline_ready_component),
                int(baseline_total_sequences),
            )
            if component_test:
                component_entry["significance"] = {
                    **component_test,
                    "alpha": significance_alpha,
                    "is_significant": component_test["p_value"] < significance_alpha,
                }
                effect_label = _effect_size_label(component_test.get("effect_size_h"))
                if effect_label:
                    component_entry["significance"]["effect_size_label"] = effect_label
        component_deltas[component] = component_entry
    comparison["components"] = component_deltas

    weighted_current = summary.get("weighted_progress") or {}
    weighted_baseline = baseline.get("weighted_progress") or {}
    weighted_current_fraction = weighted_current.get("readiness_fraction")
    weighted_baseline_fraction = weighted_baseline.get("readiness_fraction")
    weighted_delta = None
    if isinstance(weighted_current_fraction, (int, float)) and isinstance(
        weighted_baseline_fraction, (int, float)
    ):
        weighted_delta = weighted_current_fraction - weighted_baseline_fraction
    comparison["weighted"] = {
        "current_fraction": weighted_current_fraction,
        "baseline_fraction": weighted_baseline_fraction,
        "delta": weighted_delta,
    }

    baseline_datasets = baseline.get("datasets") or {}
    dataset_deltas: list[dict[str, Any]] = []
    for dataset, stats in (summary.get("datasets") or {}).items():
        baseline_stats = baseline_datasets.get(dataset)
        if not isinstance(baseline_stats, dict):
            continue
        current_ready_fraction = stats.get("ready_fraction")
        baseline_ready_fraction = baseline_stats.get("ready_fraction")
        delta_value = None
        if isinstance(current_ready_fraction, (int, float)) and isinstance(
            baseline_ready_fraction, (int, float)
        ):
            delta_value = current_ready_fraction - baseline_ready_fraction
        dataset_entry: dict[str, Any] = {
            "dataset": dataset,
            "current_ready_fraction": current_ready_fraction,
            "baseline_ready_fraction": baseline_ready_fraction,
            "ready_fraction_delta": delta_value,
            "current_sequences": stats.get("sequences"),
            "baseline_sequences": baseline_stats.get("sequences"),
            "current_need": stats.get("ready_sequences_needed"),
            "baseline_need": baseline_stats.get("ready_sequences_needed"),
        }
        if isinstance(significance_alpha, (int, float)) and 0.0 < significance_alpha < 1.0:
            current_ready_sequences = stats.get("ready_sequences")
            baseline_ready_sequences = baseline_stats.get("ready_sequences")
            current_total_sequences = stats.get("sequences")
            baseline_total_sequences = baseline_stats.get("sequences")
            if (
                isinstance(current_ready_sequences, (int, float))
                and isinstance(baseline_ready_sequences, (int, float))
                and isinstance(current_total_sequences, (int, float))
                and isinstance(baseline_total_sequences, (int, float))
            ):
                dataset_test = _two_proportion_z_test(
                    int(current_ready_sequences),
                    int(current_total_sequences),
                    int(baseline_ready_sequences),
                    int(baseline_total_sequences),
                )
                if dataset_test:
                    dataset_entry["significance"] = {
                        **dataset_test,
                        "alpha": significance_alpha,
                        "is_significant": dataset_test["p_value"] < significance_alpha,
                    }
                    effect_label = _effect_size_label(dataset_test.get("effect_size_h"))
                    if effect_label:
                        dataset_entry["significance"]["effect_size_label"] = effect_label
        dataset_deltas.append(dataset_entry)
    dataset_deltas.sort(
        key=lambda item: abs(item.get("ready_fraction_delta") or 0.0), reverse=True
    )
    comparison["datasets"] = dataset_deltas
    return comparison


def _format_float(value: float | None) -> str:
    if value is None:
        return "   n/a"
    return f"{value:7.3f}"


def print_report(summary: dict[str, Any], topk: int, top_blockers: int) -> None:
    print("Edge Attention Telemetry Summary")
    print("Total sequences analyzed:", summary.get("total_sequences", 0))
    component_order = summary.get("component_order") or ["activation", "tail_hfte", "tail_fcd"]
    component_labels = {
        "activation": "activation",
        "tail_hfte": "TailHFTE%",
        "tail_fcd": "TailFCD%",
        "edge_consistency": "EdgeCons%",
    }
    correlations = summary.get("correlations", {})
    for label, value in correlations.items():
        print(f"{label}: {value:.3f}" if value is not None else f"{label}: n/a")

    novelty = summary.get("novelty_progress")
    if novelty:
        targets = novelty.get("targets", {})
        readiness_fraction = novelty.get("readiness_fraction")
        target_fraction = novelty.get("target_fraction")
        gap = novelty.get("readiness_gap")
        sequences_needed = novelty.get("estimated_sequences_needed")
        print("\nNovelty readiness:")
        target_parts: list[str] = []
        for component in component_order:
            target_value = targets.get(component)
            if isinstance(target_value, (int, float)):
                label = component_labels.get(component, component)
                target_parts.append(f"{label} >= {target_value:.2f}")
        if target_parts:
            print("  Targets -> " + ", ".join(target_parts))
        print(
            "  Ready sequences: {ready}/{total} ({frac:.1%} of runs; target {target:.1%})".format(
                ready=novelty.get("ready_sequences", 0),
                total=novelty.get("total_sequences", 0),
                frac=readiness_fraction or 0.0,
                target=target_fraction or 0.0,
            )
        )
        if sequences_needed is None:
            delta_msg = "  Need more telemetry to judge readiness."
        elif sequences_needed <= 0:
            delta_msg = "  Novelty target met — readiness threshold satisfied."
        else:
            delta_msg = (
                "  Need ~{need} additional ready sequences (gap {gap:.1%}) to hit the novelty target."
            ).format(need=int(sequences_needed), gap=gap or 0.0)
        print(delta_msg)
        readiness_ci = novelty.get("ready_fraction_ci") or {}
        ci_lower = readiness_ci.get("lower")
        ci_upper = readiness_ci.get("upper")
        if isinstance(ci_lower, (int, float)) and isinstance(ci_upper, (int, float)):
            alpha = readiness_ci.get("alpha")
            confidence = 1.0 - alpha if isinstance(alpha, (int, float)) else None
            label = f"{confidence * 100:.1f}% CI" if confidence is not None else "CI"
            print(f"  Ready fraction {label}: [{ci_lower:.1%}, {ci_upper:.1%}]")
            margin_vs_target = readiness_ci.get("margin_vs_target")
            if isinstance(margin_vs_target, (int, float)) and isinstance(target_fraction, (int, float)):
                if margin_vs_target >= 0.0:
                    print(
                        "  Confidence margin: CI lower clears the target by {margin:.1%}.".format(
                            margin=margin_vs_target
                        )
                    )
                else:
                    print(
                        "  Confidence margin: CI lower is {margin:.1%} below the target (needs more telemetry).".format(
                            margin=abs(margin_vs_target)
                        )
                    )
        hours_needed = novelty.get("estimated_hours_needed")
        throughput = novelty.get("throughput_sequences_per_hour")
        dataset_hours = novelty.get("dataset_weighted_hours_needed")
        if throughput:
            if hours_needed is None:
                print(
                    f"  Throughput assumption: {throughput:.2f} seq/hr (ETA unavailable until gap is known)"
                )
            else:
                print(
                    "  Throughput assumption: {throughput:.2f} seq/hr -> ETA {eta:.1f} hours to readiness".format(
                        throughput=throughput,
                        eta=hours_needed,
                    )
                )
            if dataset_hours is not None and (
                hours_needed is None or not math.isclose(dataset_hours, hours_needed, rel_tol=1e-9)
            ):
                print(
                    "  Dataset-weighted ETA: {eta:.1f} hours (using per-dataset overrides)".format(
                        eta=dataset_hours
                    )
                )
        elif dataset_hours is not None:
            print(
                "  Dataset-weighted ETA: {eta:.1f} hours (per-dataset throughput overrides)".format(
                    eta=dataset_hours
                )
            )
        readiness_line = []
        total_sequences = novelty.get("total_sequences", 0)
        for component in component_order:
            key = f"{component}_ready_sequences"
            label = component_labels.get(component, component)
            readiness_line.append(f"{label} {novelty.get(key, 0)}/{total_sequences}")
        if readiness_line:
            print("  Component readiness: " + " | ".join(readiness_line))

    near_ready = summary.get("near_readiness")
    if near_ready:
        delta = near_ready.get("delta")
        delta_str = f"{delta:.3f}" if isinstance(delta, (int, float)) else "n/a"
        component_counts = near_ready.get("component_counts", {})
        component_fractions = near_ready.get("component_fractions", {})
        combined_count = near_ready.get("combined_count", 0)
        combined_fraction = near_ready.get("combined_fraction", 0.0) or 0.0
        print(
            "\nNear-ready sequences (<= {delta} shortfall to targets):".format(
                delta=delta_str
            )
        )
        for component in component_order:
            count = component_counts.get(component, 0)
            frac = component_fractions.get(component, 0.0) or 0.0
            label = component_labels.get(component, component)
            print(f"  {label:12}: {count:4d} sequences ({frac:.1%})")
        print(
            "  All components near-ready (but not yet ready): {count} sequences ({frac:.1%})".format(
                count=combined_count,
                frac=combined_fraction,
            )
        )

    gain_gap = summary.get("gain_gap_analysis")
    if gain_gap:
        def _fmt_gain(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.2f}"

        print("\nReady vs blocking tail gains:")
        for metric_key in ("tail_hfte", "tail_fcd", "edge_consistency"):
            stats = gain_gap.get(metric_key)
            if not stats:
                continue
            if (
                stats.get("ready_mean") is None
                and stats.get("blocking_mean") is None
                and stats.get("gain_gap") is None
            ):
                continue
            label = component_labels.get(metric_key, metric_key)
            print(
                "  {label:12}: ready {ready} vs blocking {blocking} (Δ {delta})".format(
                    label=label,
                    ready=_fmt_gain(stats.get("ready_mean")),
                    blocking=_fmt_gain(stats.get("blocking_mean")),
                    delta=_fmt_gain(stats.get("gain_gap")),
                )
            )

    weighted = summary.get("weighted_progress")
    if weighted:
        weights_applied = weighted.get("weights_applied")
        header = (
            "Weighted readiness (dataset priorities applied):"
            if weights_applied
            else "Weighted readiness (uniform weights):"
        )
        print(f"\n{header}")
        weighted_total = weighted.get("total_weighted_sequences")
        weighted_ready = weighted.get("ready_weighted_sequences")
        weighted_fraction = weighted.get("readiness_fraction")
        if weighted_total and weighted_fraction is not None:
            print(
                "  Ready weight units: {ready:.1f}/{total:.1f} ({frac:.1%})".format(
                    ready=weighted_ready or 0.0,
                    total=weighted_total or 0.0,
                    frac=weighted_fraction,
                )
            )
        else:
            print("  Weighted readiness unavailable (no weighted samples).")
        weighted_gap = weighted.get("readiness_gap")
        weighted_sequences_needed = weighted.get("estimated_sequences_needed")
        if weighted_sequences_needed is None:
            print("  Weighted readiness gap: insufficient data to estimate sequences.")
        elif weighted_sequences_needed <= 0:
            print("  Weighted readiness gap cleared — target satisfied under weights.")
        else:
            print(
                "  Need ~{need} weighted-equivalent sequences (gap {gap:.1%}) to hit the target.".format(
                    need=int(weighted_sequences_needed),
                    gap=weighted_gap or 0.0,
                )
            )
        weighted_components = weighted.get("component_ready_fractions", {})
        if weighted_components:
            comp_bits: list[str] = []
            for component in component_order:
                frac = weighted_components.get(component)
                label = component_labels.get(component, component)
                if frac is None:
                    comp_bits.append(f"{label}: n/a")
                else:
                    comp_bits.append(f"{label}: {frac:.1%}")
            print("  Component weighted readiness -> " + " | ".join(comp_bits))
        near_ready_fraction = weighted.get("near_ready_fraction")
        if near_ready_fraction is not None:
            near_ready_count = weighted.get("near_ready_weighted_sequences") or 0.0
            print(
                "  Near-ready weight: {count:.1f} units ({fraction:.1%} of weighted runs)".format(
                    count=near_ready_count,
                    fraction=near_ready_fraction,
                )
            )

    comparison = summary.get("novelty_comparison")
    if comparison:
        baseline_label = comparison.get("baseline_label") or "baseline"
        print(f"\nNovelty delta vs baseline ({baseline_label}):")
        global_comp = comparison.get("global") or {}
        curr_frac = global_comp.get("current_readiness_fraction")
        base_frac = global_comp.get("baseline_readiness_fraction")
        delta_frac = global_comp.get("readiness_fraction_delta")
        if isinstance(curr_frac, (int, float)) and isinstance(base_frac, (int, float)):
            delta_display = f"{delta_frac:+.1%}" if isinstance(delta_frac, (int, float)) else "n/a"
            print(
                "  Ready fraction: {curr:.1%} (Δ {delta} vs {base:.1%})".format(
                    curr=curr_frac,
                    delta=delta_display,
                    base=base_frac,
                )
            )
        else:
            print("  Ready fraction delta unavailable (baseline stats missing).")
        significance = global_comp.get("readiness_significance") or {}
        p_value = significance.get("p_value")
        if isinstance(p_value, (int, float)):
            alpha_value = significance.get("alpha")
            z_score = significance.get("z_score")
            is_sig = significance.get("is_significant")
            effect_size = significance.get("effect_size_h")
            effect_label = significance.get("effect_size_label")
            verdict = "SIGNIFICANT" if is_sig else "not significant"
            alpha_str = f"{alpha_value:.3f}" if isinstance(alpha_value, (int, float)) else "n/a"
            z_str = f"{z_score:+.2f}" if isinstance(z_score, (int, float)) else "n/a"
            effect_str = (
                f"{effect_size:+.3f}"
                if isinstance(effect_size, (int, float))
                else "n/a"
            )
            label_suffix = f" ({effect_label})" if isinstance(effect_label, str) else ""
            print(
                "  Significance test: p={p_value:.4f}, z={z}, h={effect}, alpha={alpha} → {verdict}{label}".format(
                    p_value=p_value,
                    z=z_str,
                    effect=effect_str,
                    alpha=alpha_str,
                    verdict=verdict,
                    label=label_suffix,
                )
            )
        component_deltas = comparison.get("components") or {}
        comp_bits: list[str] = []
        for component in component_order:
            entry = component_deltas.get(component, {})
            curr_value = entry.get("current_fraction")
            base_value = entry.get("baseline_fraction")
            delta_value = entry.get("delta")
            label = component_labels.get(component, component)
            if isinstance(curr_value, (int, float)) and isinstance(base_value, (int, float)):
                delta_str = f"{delta_value:+.1%}" if isinstance(delta_value, (int, float)) else "Δ n/a"
                significance = entry.get("significance") or {}
                sig_suffix = ""
                p_value = significance.get("p_value")
                if isinstance(p_value, (int, float)):
                    verdict = "✓" if significance.get("is_significant") else "×"
                    effect = significance.get("effect_size_h")
                    effect_label = significance.get("effect_size_label")
                    effect_str = (
                        f", h={effect:+.3f}"
                        if isinstance(effect, (int, float))
                        else ""
                    )
                    label_str = (
                        f" ({effect_label})"
                        if isinstance(effect_label, str)
                        else ""
                    )
                    sig_suffix = f" [p={p_value:.4f}, {verdict}{effect_str}{label_str}]"
                comp_bits.append(
                    f"{label}: {curr_value:.1%} ({delta_str} vs {base_value:.1%}){sig_suffix}"
                )
            else:
                comp_bits.append(f"{label}: n/a")
        if comp_bits:
            print("  Component deltas -> " + " | ".join(comp_bits))
        weighted_comp = comparison.get("weighted") or {}
        weighted_curr = weighted_comp.get("current_fraction")
        weighted_base = weighted_comp.get("baseline_fraction")
        weighted_delta = weighted_comp.get("delta")
        if isinstance(weighted_curr, (int, float)) and isinstance(weighted_base, (int, float)):
            weighted_delta_str = (
                f"{weighted_delta:+.1%}" if isinstance(weighted_delta, (int, float)) else "n/a"
            )
            print(
                "  Weighted readiness: {curr:.1%} (Δ {delta} vs {base:.1%})".format(
                    curr=weighted_curr,
                    delta=weighted_delta_str,
                    base=weighted_base,
                )
            )
        dataset_deltas = comparison.get("datasets") or []

        def _print_dataset_delta(records: list[dict[str, Any]], heading: str) -> None:
            filtered = [item for item in records if isinstance(item.get("ready_fraction_delta"), (int, float))]
            if not filtered:
                return
            print(f"  {heading}:")
            for entry in filtered[:3]:
                delta_value = entry.get("ready_fraction_delta") or 0.0
                curr_value = entry.get("current_ready_fraction")
                base_value = entry.get("baseline_ready_fraction")
                significance = entry.get("significance") or {}
                sig_suffix = ""
                p_value = significance.get("p_value")
                if isinstance(p_value, (int, float)):
                    verdict = "✓" if significance.get("is_significant") else "×"
                    effect = significance.get("effect_size_h")
                    effect_label = significance.get("effect_size_label")
                    effect_str = f", h={effect:+.3f}" if isinstance(effect, (int, float)) else ""
                    label_str = (
                        f" ({effect_label})"
                        if isinstance(effect_label, str)
                        else ""
                    )
                    sig_suffix = f" [p={p_value:.4f}, {verdict}{effect_str}{label_str}]"
                print(
                    "    {dataset}: {curr:.1%} (Δ {delta:+.1%} vs {base:.1%}){suffix}".format(
                        dataset=entry.get("dataset"),
                        curr=curr_value or 0.0,
                        delta=delta_value,
                        base=base_value or 0.0,
                        suffix=sig_suffix,
                    )
                )

        improvements = [item for item in dataset_deltas if (item.get("ready_fraction_delta") or 0.0) > 0.0]
        regressions = [item for item in dataset_deltas if (item.get("ready_fraction_delta") or 0.0) < 0.0]
        _print_dataset_delta(improvements, "Top improving datasets")
        _print_dataset_delta(regressions, "Top regressing datasets")

    blocking = summary.get("blocking_analysis") or {}
    component_counts = blocking.get("component_counts") or {}
    component_fractions = blocking.get("component_fractions") or {}
    component_shortfalls = blocking.get("component_shortfall_means") or {}
    component_missing = blocking.get("component_missing_counts") or {}
    combo_counts = blocking.get("combo_counts") or {}
    if component_counts:
        print("\nBlocking breakdown:")
        for component in component_order:
            count = component_counts.get(component, 0)
            fraction = component_fractions.get(component, 0.0)
            label = component_labels.get(component, component)
            line = (
                f"  {label:11}: {count:4d} sequences ({fraction:.1%} of total) missing this criterion"
            )
            extras: list[str] = []
            shortfall = component_shortfalls.get(component)
            if isinstance(shortfall, (int, float)):
                extras.append(f"avg shortfall {shortfall:.3f}")
            missing_count = component_missing.get(component, 0)
            if missing_count:
                extras.append(f"missing data {missing_count}")
            if extras:
                line += " [" + "; ".join(extras) + "]"
            print(line)
        if combo_counts:
            print("  Top blocking combos:")
            combos_sorted = sorted(
                combo_counts.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            for combo, count in combos_sorted[:5]:
                if combo == "ready":
                    label = "ready"
                else:
                    parts = [component_labels.get(part, part) for part in combo.split("+")]
                    label = " + ".join(parts)
                print(f"    {label:15}: {count:4d}")

    print("\nDataset averages:")
    header = (
        f"{'Dataset':20} {'Seqs':>5} {'Weight':>8} {'GainMean':>9} {'GainStd':>9} "
        f"{'Active%':>9} {'TailHFTE%':>11} {'TailFCD%':>10} {'TraceLen':>9} "
        f"{'Act~HFTE r':>11} {'Act~FCD r':>11} "
        f"{'Ready%':>8} {'ReadyCI%':>13} {'CIMargin%':>12} {'NearReady%':>12} {'ActReady%':>10} {'HFTEReady%':>12} {'FCDReady%':>11}"
    )
    if "edge_consistency" in component_order:
        header += f" {'EdgeReady%':>11}"
    header += f" {'Seq/hr':>8} {'Need':>6} {'ETA(h)':>8}"
    print(header)
    for dataset in sorted(summary.get("datasets", {})):
        stats = summary["datasets"][dataset]
        def format_pct(value: Any) -> str:
            if isinstance(value, (int, float)):
                return f"{value * 100:6.1f}%"
            return "   n/a"
        ready_str = format_pct(stats.get("ready_fraction"))
        ready_ci_info = stats.get("ready_fraction_ci") or {}
        ready_ci_lower = ready_ci_info.get("lower")
        ready_ci_upper = ready_ci_info.get("upper")
        if isinstance(ready_ci_lower, (int, float)) and isinstance(ready_ci_upper, (int, float)):
            ready_ci_str = f"{ready_ci_lower * 100:5.1f}-{ready_ci_upper * 100:5.1f}%"
        else:
            ready_ci_str = "      n/a"
        ready_ci_margin = ready_ci_info.get("margin_vs_target")
        if isinstance(ready_ci_margin, (int, float)):
            ready_ci_margin_str = f"{ready_ci_margin * 100:6.1f}%"
        else:
            ready_ci_margin_str = "   n/a"
        near_ready_str = format_pct(stats.get("near_ready_fraction"))
        act_ready_str = format_pct(stats.get("activation_ready_fraction"))
        hfte_ready_str = format_pct(stats.get("tail_hfte_ready_fraction"))
        fcd_ready_str = format_pct(stats.get("tail_fcd_ready_fraction"))
        edge_ready_str = None
        if "edge_consistency" in component_order:
            edge_ready_str = format_pct(stats.get("edge_consistency_ready_fraction"))
        needed = stats.get("ready_sequences_needed")
        needed_str = "  n/a" if needed is None else f"{needed:6d}"
        eta_hours = stats.get("ready_hours_needed")
        eta_str = "n/a" if eta_hours is None else f"{eta_hours:.1f}"
        dataset_throughput = stats.get("throughput_sequences_per_hour")
        throughput_str = "n/a" if dataset_throughput is None else f"{dataset_throughput:.2f}"
        corr_hfte_str = _format_float(stats.get("activation_tail_hfte_correlation"))
        corr_fcd_str = _format_float(stats.get("activation_tail_fcd_correlation"))
        weight_value = stats.get("weight")
        if isinstance(weight_value, (int, float)):
            weight_str = f"{weight_value:8.3f}"
        else:
            weight_str = "   n/a"
        row = (
            f"{dataset:20} {stats.get('sequences', 0):5d} {weight_str:>8}"
            f" {_format_float(stats.get('gain_mean')):>9}"
            f" {_format_float(stats.get('gain_std')):>9}"
            f" {_format_float(stats.get('gain_active_rate')):>9}"
            f" {_format_float(stats.get('tail_gain_hfte')):>11}"
            f" {_format_float(stats.get('tail_gain_fcd')):>10}"
            f" {_format_float(stats.get('trace_length')):>9}"
            f" {corr_hfte_str:>11} {corr_fcd_str:>11}"
            f" {ready_str:>8} {ready_ci_str:>13} {ready_ci_margin_str:>12} {near_ready_str:>12} {act_ready_str:>10}"
            f" {hfte_ready_str:>12} {fcd_ready_str:>11}"
        )
        if edge_ready_str is not None:
            row += f" {edge_ready_str:>11}"
        row += f" {throughput_str:>8} {needed_str:>6} {eta_str:>8}"
        print(row)

    buckets = summary.get("activation_buckets", {})
    threshold = summary.get("activation_threshold")
    if buckets:
        label = "Activation buckets"
        if isinstance(threshold, (int, float)):
            label += f" (threshold {threshold:.2f})"
        print(f"\n{label}:")
        bucket_header = (
            f"{'Bucket':15} {'Seqs':>5} {'Active%':>9} {'GainMean':>9} "
            f"{'TailHFTE%':>11} {'TailFCD%':>10}"
        )
        print(bucket_header)
        for key in ("high", "low", "missing"):
            if key not in buckets:
                continue
            stats = buckets[key]
            print(
                f"{key:15} {stats.get('count', 0):5d}"
                f" {_format_float(stats.get('gain_active_rate')):>9}"
                f" {_format_float(stats.get('gain_mean')):>9}"
                f" {_format_float(stats.get('tail_gain_hfte')):>11}"
                f" {_format_float(stats.get('tail_gain_fcd')):>10}"
            )

    print("\nTop sequences by active rate:")
    top_sequences = summary.get("top_sequences", [])[:topk]
    if not top_sequences:
        print("(no telemetry entries)")
    else:
        for idx, entry in enumerate(top_sequences, start=1):
            active = entry["active_rate"]
            gain_mean = entry["gain_mean"]
            tail_hfte = entry["tail_gain_hfte"]
            tail_fcd = entry["tail_gain_fcd"]
            active_str = "n/a" if active is None else f"{active:.3f}"
            gain_str = "n/a" if gain_mean is None else f"{gain_mean:.3f}"
            tail_hfte_str = "n/a" if tail_hfte is None else f"{tail_hfte:.2f}"
            tail_fcd_str = "n/a" if tail_fcd is None else f"{tail_fcd:.2f}"
            print(
                f"{idx:02d}. {entry['dataset']} / {entry['sequence']} - "
                f"active={active_str} gain_mean={gain_str} "
                f"TailHFTE%={tail_hfte_str} TailFCD%={tail_fcd_str}"
            )
    blocking_sequences = summary.get("blocking_sequences", [])[:top_blockers]
    if blocking_sequences:
        print("\nTop blocking sequences (worst shortfalls or missing telemetry):")
        for idx, entry in enumerate(blocking_sequences, start=1):
            blockers = entry.get("blocking_components") or []
            missing = entry.get("missing_components") or []
            shortfalls: list[str] = []
            if isinstance(entry.get("activation_shortfall"), (int, float)):
                shortfalls.append(f"ΔAct={entry['activation_shortfall']:.3f}")
            if isinstance(entry.get("tail_hfte_shortfall"), (int, float)):
                shortfalls.append(f"ΔHFTE={entry['tail_hfte_shortfall']:.3f}")
            if isinstance(entry.get("tail_fcd_shortfall"), (int, float)):
                shortfalls.append(f"ΔFCD={entry['tail_fcd_shortfall']:.3f}")
            if isinstance(entry.get("edge_consistency_shortfall"), (int, float)):
                shortfalls.append(f"ΔEdge={entry['edge_consistency_shortfall']:.3f}")
            blocker_str = ",".join(blockers) if blockers else "ready"
            missing_str = f" missing:{'/'.join(missing)}" if missing else ""
            shortfall_str = f" shortfall_sum={entry.get('shortfall_sum', 0.0):.3f}" if shortfalls else ""
            active = entry["active_rate"]
            tail_hfte = entry["tail_gain_hfte"]
            tail_fcd = entry["tail_gain_fcd"]
            print(
                f"{idx:02d}. {entry['dataset']} / {entry['sequence']} -> blockers={blocker_str}{missing_str}{shortfall_str} "
                f"active={active if active is not None else 'n/a'} TailHFTE%={tail_hfte if tail_hfte is not None else 'n/a'} "
                f"TailFCD%={tail_fcd if tail_fcd is not None else 'n/a'} "
                + ("[" + "; ".join(shortfalls) + "]" if shortfalls else "")
            )


def write_json_summary(path_str: str, summary: dict[str, Any]) -> None:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_sequence_report_csv(path_str: str, summary: dict[str, Any]) -> None:
    sequences = summary.get("top_sequences") or []
    if not sequences:
        return
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "sequence",
        "frames_processed",
        "active_rate",
        "gain_mean",
        "tail_gain_hfte",
        "tail_gain_fcd",
        "edge_consistency_gain",
        "activation_shortfall",
        "tail_hfte_shortfall",
        "tail_fcd_shortfall",
        "edge_consistency_shortfall",
        "ready_overall",
        "ready_activation",
        "ready_tail_hfte",
        "ready_tail_fcd",
        "ready_edge_consistency",
        "blocking_components",
        "missing_components",
        "missing_component_count",
        "shortfall_sum",
        "blocking_reason",
        "near_ready_overall",
        "near_ready_components",
        "near_ready_edge_consistency",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in sequences:
            writer.writerow(
                {
                    "dataset": entry.get("dataset"),
                    "sequence": entry.get("sequence"),
                    "frames_processed": entry.get("frames_processed"),
                    "active_rate": entry.get("active_rate"),
                    "gain_mean": entry.get("gain_mean"),
                    "tail_gain_hfte": entry.get("tail_gain_hfte"),
                    "tail_gain_fcd": entry.get("tail_gain_fcd"),
                    "edge_consistency_gain": entry.get("edge_consistency_gain"),
                    "activation_shortfall": entry.get("activation_shortfall"),
                    "tail_hfte_shortfall": entry.get("tail_hfte_shortfall"),
                    "tail_fcd_shortfall": entry.get("tail_fcd_shortfall"),
                    "edge_consistency_shortfall": entry.get("edge_consistency_shortfall"),
                    "ready_overall": entry.get("ready_overall"),
                    "ready_activation": entry.get("ready_activation"),
                    "ready_tail_hfte": entry.get("ready_tail_hfte"),
                    "ready_tail_fcd": entry.get("ready_tail_fcd"),
                    "ready_edge_consistency": entry.get("ready_edge_consistency"),
                    "blocking_components": ",".join(entry.get("blocking_components", [])),
                    "missing_components": ",".join(entry.get("missing_components", [])),
                    "missing_component_count": entry.get("missing_component_count"),
                    "shortfall_sum": entry.get("shortfall_sum"),
                    "blocking_reason": entry.get("blocking_reason"),
                    "near_ready_overall": entry.get("near_ready_overall"),
                    "near_ready_components": ",".join(
                        entry.get("near_ready_components", [])
                    ),
                    "near_ready_edge_consistency": entry.get("near_ready_edge_consistency"),
                }
            )


def write_blocking_report_csv(path_str: str, summary: dict[str, Any]) -> None:
    datasets = summary.get("datasets") or {}
    if not datasets:
        return
    component_order = summary.get("component_order") or ["activation", "tail_hfte", "tail_fcd"]
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison = summary.get("novelty_comparison") or {}
    baseline_dataset_map: dict[str, dict[str, Any]] = {}
    for entry in comparison.get("datasets") or []:
        dataset_name = entry.get("dataset")
        if isinstance(entry, dict) and isinstance(dataset_name, str):
            baseline_dataset_map[dataset_name] = entry
    block_count_fields = [f"{component}_block_count" for component in component_order]
    block_fraction_fields = [f"{component}_block_fraction" for component in component_order]
    near_ready_component_fields = [f"near_ready_{component}_count" for component in component_order]
    shortfall_fields = [f"{component}_shortfall_mean" for component in component_order]
    missing_fields = [f"{component}_missing_sequences" for component in component_order]
    gain_gap_metrics = ["tail_hfte", "tail_fcd"]
    if "edge_consistency" in component_order:
        gain_gap_metrics.append("edge_consistency")
    gain_gap_fields: list[str] = []
    for metric in gain_gap_metrics:
        gain_gap_fields.extend(
            [
                f"{metric}_ready_mean",
                f"{metric}_blocking_mean",
                f"{metric}_gain_gap",
            ]
        )
    fieldnames = (
        [
            "dataset",
            "dataset_weight",
            "sequences",
            "ready_sequences",
            "ready_fraction",
            "ready_fraction_ci_lower",
            "ready_fraction_ci_upper",
            "ready_fraction_ci_alpha",
            "ready_fraction_ci_margin_vs_target",
            "ready_fraction_ci_clears_target",
            "ready_sequences_needed",
            "baseline_ready_fraction",
            "ready_fraction_delta",
            "ready_fraction_delta_p_value",
            "ready_fraction_delta_is_significant",
            "ready_fraction_delta_z_score",
            "ready_fraction_delta_effect_size_h",
            "ready_fraction_delta_effect_size_label",
            "baseline_sequences",
            "baseline_ready_sequences_needed",
            "ready_sequences_needed_delta",
            "throughput_sequences_per_hour",
            "ready_hours_needed",
        ]
        + block_count_fields
        + block_fraction_fields
        + ["near_ready_sequences", "near_ready_fraction"]
        + near_ready_component_fields
        + gain_gap_fields
        + shortfall_fields
        + missing_fields
        + [
            "top_blocking_combo",
            "top_blocking_combo_count",
            "top_blocking_combo_fraction",
            "activation_tail_hfte_correlation",
            "activation_tail_fcd_correlation",
        ]
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, stats in sorted(datasets.items()):
            total = stats.get("sequences", 0) or 0
            ready = stats.get("ready_sequences", 0) or 0
            combo_counts = stats.get("blocking_combo_counts") or {}
            shortfalls = stats.get("blocking_shortfall_means") or {}
            missing_counts = stats.get("blocking_missing_counts") or {}
            near_ready_info = stats.get("near_ready_component_counts") or {}
            ready_ci = stats.get("ready_fraction_ci") or {}

            def frac(count: int | float) -> float:
                if not total:
                    return 0.0
                return float(count) / float(total)

            top_combo = None
            top_combo_count = 0
            for combo, count in combo_counts.items():
                if combo == "ready":
                    continue
                if count > top_combo_count:
                    top_combo = combo
                    top_combo_count = count

            row = {
                "dataset": dataset,
                "dataset_weight": stats.get("weight"),
                "sequences": total,
                "ready_sequences": ready,
                "ready_fraction": stats.get("ready_fraction"),
                "ready_fraction_ci_lower": ready_ci.get("lower"),
                "ready_fraction_ci_upper": ready_ci.get("upper"),
                "ready_fraction_ci_alpha": ready_ci.get("alpha"),
                "ready_fraction_ci_margin_vs_target": ready_ci.get("margin_vs_target"),
                "ready_fraction_ci_clears_target": ready_ci.get("clears_target"),
                "ready_sequences_needed": stats.get("ready_sequences_needed"),
                "throughput_sequences_per_hour": stats.get("throughput_sequences_per_hour"),
                "ready_hours_needed": stats.get("ready_hours_needed"),
                "near_ready_sequences": near_ready_info.get("all_components", 0),
                "near_ready_fraction": frac(near_ready_info.get("all_components", 0)),
                "top_blocking_combo": top_combo,
                "top_blocking_combo_count": top_combo_count,
                "top_blocking_combo_fraction": frac(top_combo_count),
                "activation_tail_hfte_correlation": stats.get(
                    "activation_tail_hfte_correlation"
                ),
                "activation_tail_fcd_correlation": stats.get(
                    "activation_tail_fcd_correlation"
                ),
            }
            for metric in gain_gap_metrics:
                row[f"{metric}_ready_mean"] = stats.get(f"{metric}_ready_mean")
                row[f"{metric}_blocking_mean"] = stats.get(f"{metric}_blocking_mean")
                row[f"{metric}_gain_gap"] = stats.get(f"{metric}_gain_gap")

            baseline_info = baseline_dataset_map.get(dataset)
            if baseline_info:
                row["baseline_ready_fraction"] = baseline_info.get("baseline_ready_fraction")
                row["ready_fraction_delta"] = baseline_info.get("ready_fraction_delta")
                significance = baseline_info.get("significance") or {}
                row["ready_fraction_delta_p_value"] = significance.get("p_value")
                row["ready_fraction_delta_is_significant"] = significance.get("is_significant")
                row["ready_fraction_delta_z_score"] = significance.get("z_score")
                row["ready_fraction_delta_effect_size_h"] = significance.get("effect_size_h")
                row["ready_fraction_delta_effect_size_label"] = significance.get(
                    "effect_size_label"
                )
                row["baseline_sequences"] = baseline_info.get("baseline_sequences")
                row["baseline_ready_sequences_needed"] = baseline_info.get("baseline_need")
                current_need = stats.get("ready_sequences_needed")
                baseline_need = baseline_info.get("baseline_need")
                if isinstance(current_need, (int, float)) and isinstance(
                    baseline_need, (int, float)
                ):
                    row["ready_sequences_needed_delta"] = float(current_need) - float(
                        baseline_need
                    )
            else:
                row["baseline_ready_fraction"] = None
                row["ready_fraction_delta"] = None
                row["ready_fraction_delta_p_value"] = None
                row["ready_fraction_delta_is_significant"] = None
                row["ready_fraction_delta_z_score"] = None
                row["ready_fraction_delta_effect_size_h"] = None
                row["ready_fraction_delta_effect_size_label"] = None
                row["baseline_sequences"] = None
                row["baseline_ready_sequences_needed"] = None
                row["ready_sequences_needed_delta"] = None

            for component in component_order:
                ready_key = f"{component}_ready_sequences"
                ready_value = stats.get(ready_key, 0) or 0
                block_key = f"{component}_block_count"
                block_fraction_key = f"{component}_block_fraction"
                row[block_key] = total - ready_value
                row[block_fraction_key] = frac(total - ready_value)
                row[f"near_ready_{component}_count"] = near_ready_info.get(component, 0)
                row[f"{component}_shortfall_mean"] = shortfalls.get(component)
                row[f"{component}_missing_sequences"] = missing_counts.get(component, 0)

            writer.writerow(row)


def main() -> None:
    args = parse_args()
    entries, file_counts = _load_entries(args.telemetry_jsonl)
    dataset_throughputs = _load_dataset_throughputs(args.dataset_throughput_json)
    dataset_weights = _load_dataset_weights(args.dataset_weight_json)
    baseline_summary = _load_baseline_summary(args.baseline_summary_json)
    novelty_targets = {
        "activation": args.novelty_target_activation,
        "tail_hfte": args.novelty_target_tail_hfte,
        "tail_fcd": args.novelty_target_tail_fcd,
        "edge_consistency": args.novelty_target_edge_consistency,
        "readiness_fraction": args.novelty_target_readiness_fraction,
    }
    summary = summarize(
        entries,
        args.activation_threshold,
        novelty_targets,
        args.near_ready_delta,
        args.readiness_throughput_seqs_per_hour,
        dataset_throughputs,
        dataset_weights,
        args.readiness_confidence_alpha,
    )
    summary["inputs"] = file_counts
    if baseline_summary:
        summary["novelty_comparison"] = build_novelty_comparison(
            summary,
            baseline_summary,
            args.baseline_summary_json,
            args.readiness_confidence_alpha,
        )
    print_report(summary, args.topk, args.top_blockers)
    if args.output_json:
        write_json_summary(args.output_json, summary)
    if args.sequence_report_csv:
        write_sequence_report_csv(args.sequence_report_csv, summary)
    if args.blocking_report_csv:
        write_blocking_report_csv(args.blocking_report_csv, summary)


if __name__ == "__main__":
    main()
