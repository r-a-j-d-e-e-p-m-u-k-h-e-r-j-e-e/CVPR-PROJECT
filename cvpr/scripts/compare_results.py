#!/usr/bin/env python3
"""Compare two matting experiment CSVs and report metric deltas."""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _load_results(path: Path) -> dict[str, dict[str, float]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows: dict[str, dict[str, float]] = {}
        for row in reader:
            sequence = row.get("sequence")
            if not sequence:
                continue
            rows[sequence] = {k: _parse_float(v) for k, v in row.items()}
        return rows


def _mean(values: list[float]) -> float:
    filtered = [v for v in values if not math.isnan(v)]
    if not filtered:
        return math.nan
    return sum(filtered) / len(filtered)


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def _compute_ci(samples: list[float], confidence: float) -> tuple[float, float]:
    finite = [value for value in samples if math.isfinite(value)]
    if not finite:
        return (math.nan, math.nan)
    finite.sort()
    alpha = 1.0 - confidence
    lower = _quantile(finite, alpha / 2)
    upper = _quantile(finite, 1.0 - alpha / 2)
    return (lower, upper)


def _bootstrap_mean_delta(
    pairs: list[tuple[float, float]],
    iters: int,
    confidence: float,
    rng: random.Random,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if iters <= 0 or len(pairs) < 2:
        return ((math.nan, math.nan), (math.nan, math.nan))
    deltas: list[float] = []
    rel_pct: list[float] = []
    n = len(pairs)
    for _ in range(iters):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        baseline_mean = _mean([item[0] for item in sample])
        candidate_mean = _mean([item[1] for item in sample])
        delta = candidate_mean - baseline_mean
        if math.isnan(baseline_mean):
            rel = math.nan
        elif baseline_mean == 0:
            rel = math.inf if delta > 0 else -math.inf if delta < 0 else 0.0
        else:
            rel = (delta / baseline_mean) * 100.0
        deltas.append(delta)
        rel_pct.append(rel)
    return (_compute_ci(deltas, confidence), _compute_ci(rel_pct, confidence))


def compare_results(
    baseline: Path,
    candidate: Path,
    metrics: list[str],
    output_csv: Path | None = None,
    precision: int = 6,
    bootstrap_iters: int = 0,
    confidence: float = 0.95,
    bootstrap_seed: int | None = None,
) -> None:
    baseline_rows = _load_results(baseline)
    candidate_rows = _load_results(candidate)
    shared_sequences = sorted(set(baseline_rows) & set(candidate_rows))
    baseline_only = sorted(set(baseline_rows) - set(candidate_rows))
    candidate_only = sorted(set(candidate_rows) - set(baseline_rows))

    if not shared_sequences:
        raise SystemExit("No shared sequences between the provided CSVs.")

    print(f"Baseline: {baseline}")
    print(f"Candidate: {candidate}")
    print(
        f"Shared sequences: {len(shared_sequences)} "
        f"(baseline-only: {len(baseline_only)}, candidate-only: {len(candidate_only)})"
    )
    if baseline_only:
        print("Baseline-only sequences:", ", ".join(baseline_only))
    if candidate_only:
        print("Candidate-only sequences:", ", ".join(candidate_only))

    per_sequence_rows: list[dict[str, float | str]] = []
    summary_rows: list[str] = []

    rng = random.Random(bootstrap_seed) if bootstrap_iters > 0 else None

    for metric in metrics:
        pairs: list[tuple[float, float]] = []
        baseline_values = [_parse_float(baseline_rows[seq].get(metric, math.nan)) for seq in shared_sequences]
        candidate_values = [_parse_float(candidate_rows[seq].get(metric, math.nan)) for seq in shared_sequences]
        baseline_mean = _mean(baseline_values)
        candidate_mean = _mean(candidate_values)
        delta = candidate_mean - baseline_mean
        rel = math.nan
        if not math.isnan(baseline_mean):
            if baseline_mean == 0:
                rel = math.inf if delta > 0 else -math.inf if delta < 0 else 0.0
            else:
                rel = (delta / baseline_mean) * 100.0
        for seq in shared_sequences:
            baseline_value = baseline_rows[seq].get(metric, math.nan)
            candidate_value = candidate_rows[seq].get(metric, math.nan)
            if math.isnan(baseline_value) or math.isnan(candidate_value):
                continue
            pairs.append((baseline_value, candidate_value))
        delta_ci = (math.nan, math.nan)
        rel_ci = (math.nan, math.nan)
        if bootstrap_iters > 0 and rng is not None and len(pairs) >= 2:
            delta_ci, rel_ci = _bootstrap_mean_delta(pairs, bootstrap_iters, confidence, rng)
        ci_label = f"{int(confidence * 100)}"
        ci_text = ""
        if not math.isnan(delta_ci[0]) and not math.isnan(delta_ci[1]):
            ci_text += (
                f", delta_CI{ci_label}=({delta_ci[0]:.{precision}f}, {delta_ci[1]:.{precision}f})"
            )
        if not math.isnan(rel_ci[0]) and not math.isnan(rel_ci[1]):
            ci_text += (
                f", rel_CI{ci_label}=({rel_ci[0]:.{precision}f}%, {rel_ci[1]:.{precision}f}%)"
            )
        summary_rows.append(
            f"{metric}: baseline={baseline_mean:.{precision}f}, "
            f"candidate={candidate_mean:.{precision}f}, "
            f"delta={delta:.{precision}f}, "
            f"rel={rel:.{precision}f}%{ci_text}"
        )

    print("\nAggregate metric deltas:")
    for line in summary_rows:
        print("  " + line)

    header = ["sequence"]
    for metric in metrics:
        header.extend(
            [
                f"{metric}_baseline",
                f"{metric}_candidate",
                f"{metric}_delta",
                f"{metric}_rel_pct",
            ]
        )

    for sequence in shared_sequences:
        row: dict[str, float | str] = {"sequence": sequence}
        for metric in metrics:
            baseline_value = baseline_rows[sequence].get(metric, math.nan)
            candidate_value = candidate_rows[sequence].get(metric, math.nan)
            delta = candidate_value - baseline_value
            if math.isnan(baseline_value):
                rel_pct = math.nan
            elif baseline_value == 0:
                rel_pct = math.inf if delta > 0 else -math.inf if delta < 0 else 0.0
            else:
                rel_pct = (delta / baseline_value) * 100.0
            row[f"{metric}_baseline"] = baseline_value
            row[f"{metric}_candidate"] = candidate_value
            row[f"{metric}_delta"] = delta
            row[f"{metric}_rel_pct"] = rel_pct
        per_sequence_rows.append(row)

    fmt = "{:<25}" + " {:>12}" * (len(header) - 1)
    print("\nPer-sequence breakdown:")
    print(fmt.format(*header))
    for row in per_sequence_rows:
        values = [row["sequence"]]
        for metric in metrics:
            values.extend(
                [
                    f"{row[f'{metric}_baseline']:.{precision}f}",
                    f"{row[f'{metric}_candidate']:.{precision}f}",
                    f"{row[f'{metric}_delta']:.{precision}f}",
                    f"{row[f'{metric}_rel_pct']:.{precision}f}",
                ]
            )
        print(fmt.format(*values))

    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            for row in per_sequence_rows:
                writer.writerow(row)
        print(f"\nWrote per-sequence delta CSV to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline vs. candidate matting results.")
    parser.add_argument("baseline_csv", type=Path, help="CSV produced by evaluate_video.py for the baseline run")
    parser.add_argument("candidate_csv", type=Path, help="CSV produced by evaluate_video.py for the candidate run")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["FCD", "HFTE", "FCD_Hair", "HFTE_Hair"],
        help="Metric columns to compare (default: FCD HFTE FCD_Hair HFTE_Hair)",
    )
    parser.add_argument("--output-csv", type=Path, help="Optional file to write the per-sequence delta table")
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Decimal precision used in printed tables (default: 6)",
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=0,
        help="Number of bootstrap iterations used to estimate CI for aggregate deltas (default: disabled)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for bootstrap intervals (default: 0.95)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        help="Optional random seed for the bootstrap sampler",
    )
    args = parser.parse_args()
    compare_results(
        args.baseline_csv,
        args.candidate_csv,
        args.metrics,
        args.output_csv,
        args.precision,
        args.bootstrap_iters,
        args.confidence,
        args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()
