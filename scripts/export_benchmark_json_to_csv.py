#!/usr/bin/env python3
"""Convert EC-TSS benchmark JSON summaries into CSV tables for paper figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def _flatten_sequence_metrics(payload: Dict) -> List[Dict]:
    """Return per-sequence/per-method metric rows."""
    dataset = payload.get("dataset") or "unknown_dataset"
    run_id = payload.get("run_id") or "unknown_run"
    sequence_results = payload.get("sequence_results") or []

    rows: List[Dict] = []
    for sequence_entry in sequence_results:
        seq_name = sequence_entry.get("sequence") or "unknown_sequence"
        metrics_list = sequence_entry.get("metrics") or []
        for metric_entry in metrics_list:
            if not isinstance(metric_entry, dict):
                continue
            row = {
                "dataset": dataset,
                "run_id": run_id,
                "sequence": seq_name,
            }
            row.update(metric_entry)
            rows.append(row)
    return rows


def _collect_fieldnames(rows: Iterable[Dict]) -> List[str]:
    """Determine CSV headers with stable ordering."""
    preferred_order = ["dataset", "run_id", "sequence", "method"]
    seen: Dict[str, None] = {}
    for key in preferred_order:
        seen[key] = None

    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen[key] = None

    return list(seen.keys())


def export_json_to_csv(input_path: Path, output_path: Path) -> int:
    """Load benchmark JSON and emit CSV rows."""
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    rows = _flatten_sequence_metrics(payload)
    if not rows:
        raise SystemExit(f"No sequence metrics found in {input_path}")

    fieldnames = _collect_fieldnames(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path, help="Path to quick_benchmark JSON output")
    parser.add_argument(
        "-o",
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output CSV path (defaults to <input>.csv)",
    )
    args = parser.parse_args()

    input_path = args.input_json.expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input JSON not found: {input_path}")

    output_path = args.output_csv
    if output_path is None:
        output_path = input_path.with_suffix(".csv")
    else:
        output_path = output_path.expanduser().resolve()

    rows_written = export_json_to_csv(input_path, output_path)
    print(f"Wrote {rows_written} rows to {output_path}")


if __name__ == "__main__":
    main()
