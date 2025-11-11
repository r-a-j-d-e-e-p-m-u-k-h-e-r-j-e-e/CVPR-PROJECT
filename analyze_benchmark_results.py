#!/usr/bin/env python3
"""Analyze EC-TSS benchmark results and generate comparison tables for CVPR paper."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TEMPORAL_KEYWORDS: Sequence[str] = (
    'fcd',
    'hfte',
    'flicker',
    'jitter',
    'temporal',
    'edgecons',
    'edge_consistency'
)

EDGE_METRIC_CANDIDATES: Sequence[str] = (
    'EdgeConsistencyGain_percent',
    'edge_consistency_gain_percent',
    'edge_consistency_gain'
)

ANCHOR_METHOD_TOKENS: Sequence[str] = (
    'ec-tss',
    'ectss',
    'ec_tss',
    'ec tss'
)

DEFAULT_EDGE_COVERAGE_THRESHOLDS: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0)

SECONDARY_TEMPORAL_METRIC_CONFIG: Sequence[Tuple[str, Sequence[str], bool]] = (
    # label, candidate column names, lower_is_better flag
    ('FCD', ('flow_compensated_delta', 'FlowCompensatedDelta', 'fcd'), True),
    ('HFTE', ('high_frequency_temporal_energy', 'HighFrequencyTemporalEnergy', 'hfte'), True),
)


def _normalize_metric_slug(label: str, column: str) -> str:
    """Generate a safe suffix for derived column names."""
    raw = column or label
    normalized = ''.join(ch if ch.isalnum() else '_' for ch in raw)
    normalized = normalized.strip('_').lower()
    return normalized or label.lower()


def _detect_secondary_metric_columns(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """Return available secondary temporal stability metrics (e.g., FCD, HFTE)."""
    available: Dict[str, Dict[str, object]] = {}
    for label, candidates, lower_is_better in SECONDARY_TEMPORAL_METRIC_CONFIG:
        for candidate in candidates:
            if candidate in df.columns:
                slug = _normalize_metric_slug(label, candidate)
                available[label] = {
                    'label': label,
                    'column': candidate,
                    'lower_is_better': lower_is_better,
                    'slug': slug
                }
                break
    return available
def _candidate_summary_paths(csv_path: Path, requested: Optional[Path]) -> List[Path]:
    """Return possible summary JSON paths for a results CSV."""
    raw_candidates: List[Path] = []
    if requested:
        raw_candidates.append(requested.expanduser())
    else:
        raw_candidates.append(csv_path.with_suffix(".summary.json"))
        raw_candidates.append(csv_path.with_name(f"{csv_path.stem}_summary.json"))

    candidates: List[Path] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        resolved = candidate.expanduser().resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(resolved)
    return candidates


def _load_summary_payload(csv_path: Path, requested: Optional[Path]) -> Tuple[Optional[dict], Optional[Path]]:
    """Load the benchmark summary JSON (if available)."""
    candidates = _candidate_summary_paths(csv_path, requested)
    selected_path: Optional[Path] = None
    for candidate in candidates:
        if candidate.exists():
            selected_path = candidate
            break
        if selected_path is None:
            selected_path = candidate

    if selected_path and selected_path.exists():
        try:
            with selected_path.open("r", encoding="utf-8") as handle:
                return json.load(handle), selected_path
        except Exception as exc:
            print(f"Warning: failed to parse summary JSON at {selected_path}: {exc}")
            return None, selected_path

    if requested:
        print(f"Warning: summary JSON '{selected_path}' not found.")
    else:
        print(f"No summary JSON located next to {csv_path}; dataset validation metadata unavailable.")
    return None, selected_path


def _summarize_dataset_validation(
    summary_payload: Optional[dict],
    summary_path: Optional[Path],
    require_validation: bool = False,
    require_pristine: bool = False
) -> Optional[Dict[str, object]]:
    """Print dataset validation metadata and return a compact summary."""
    require_payload = require_validation or require_pristine
    if summary_payload is None:
        message = "Dataset validation summary unavailable (no summary JSON found)."
        print(f"\n{message}")
        if require_payload:
            raise SystemExit("Dataset validation required, but no summary JSON could be located.")
        return None

    dataset_validation = summary_payload.get("dataset_validation")
    skipped = bool(summary_payload.get("dataset_validation_skipped"))
    dataset_label = summary_payload.get("dataset")
    dataset_validation_json = summary_payload.get("dataset_validation_json")
    summary_source = str(summary_path) if summary_path else "N/A"

    print("\n" + "=" * 80)
    print("DATASET VALIDATION")
    print("=" * 80)
    print(f"Summary source: {summary_source}")
    if dataset_label:
        print(f"Dataset label: {dataset_label}")

    if skipped:
        warning = "Dataset validation was skipped (benchmark ran with --skip-dataset-check)."
        print(f"WARNING: {warning}")
        if require_payload:
            raise SystemExit("Dataset validation required, but the benchmark skipped the integrity gate.")
        return None

    if not isinstance(dataset_validation, dict):
        message = "Summary JSON is present, but dataset_validation payload is missing."
        print(f"WARNING: {message}")
        if require_payload:
            raise SystemExit("Dataset validation required, but the summary is missing the payload.")
        return None

    fingerprint = dataset_validation.get("dataset_fingerprint")
    scanned = dataset_validation.get("sequences_scanned")
    valid = dataset_validation.get("sequences_valid")
    invalid = dataset_validation.get("sequences_invalid")
    dataset_root = dataset_validation.get("dataset_root")
    pristine_flag: Optional[bool] = None

    def _safe_int(value: object) -> Optional[int]:
        try:
            if value is None:
                return None
            return int(value)
        except (ValueError, TypeError):
            return None

    invalid_count = _safe_int(invalid)
    scanned_count = _safe_int(scanned)
    valid_count = _safe_int(valid)
    if invalid_count is None and scanned_count is not None and valid_count is not None:
        inferred = scanned_count - valid_count
        invalid_count = inferred if inferred >= 0 else None
    if invalid_count is not None:
        pristine_flag = invalid_count == 0

    print(f"Dataset root: {dataset_root or 'N/A'}")
    print(f"Dataset fingerprint: {fingerprint or 'N/A'}")
    print(
        f"Integrity status: {valid} / {scanned} sequences passed "
        f"({invalid} broken)."
    )
    if invalid_count:
        print("WARNING: Integrity report indicates broken sequences—double-check before using these results.")
        if require_pristine and invalid_count is not None:
            raise SystemExit(
                "Pristine dataset required, but the validation summary reports broken sequences."
            )
    if require_pristine and invalid_count is None:
        raise SystemExit(
            "Pristine dataset required, but the validation summary omits the invalid-sequence count."
        )

    extensions = summary_payload.get("dataset_validation_extensions")
    if extensions:
        print(f"Validated extensions: {extensions}")
    if dataset_validation_json:
        print(f"Integrity payload: {dataset_validation_json}")

    compact_summary: Dict[str, object] = {
        "dataset": dataset_label,
        "dataset_root": dataset_root,
        "dataset_fingerprint": fingerprint,
        "sequences_scanned": scanned,
        "sequences_valid": valid,
        "sequences_invalid": invalid,
        "dataset_pristine_required": require_pristine,
        "dataset_pristine_passed": pristine_flag,
        "dataset_validation_json": dataset_validation_json,
        "summary_json_path": summary_source,
        "benchmark_started_at": summary_payload.get("benchmark_started_at"),
        "benchmark_completed_at": summary_payload.get("benchmark_completed_at"),
        "dataset_validation_extensions": extensions,
    }
    return compact_summary


def _append_dataset_context(
    df: Optional[pd.DataFrame],
    dataset_info: Optional[Dict[str, object]]
) -> Optional[pd.DataFrame]:
    """Attach dataset metadata columns (if available) without mutating the input."""
    if df is None or dataset_info is None:
        return df

    extras = {
        'dataset_label': dataset_info.get('dataset'),
        'dataset_root': dataset_info.get('dataset_root'),
        'dataset_fingerprint': dataset_info.get('dataset_fingerprint'),
        'dataset_pristine_passed': dataset_info.get('dataset_pristine_passed'),
        'dataset_pristine_required': dataset_info.get('dataset_pristine_required'),
    }
    if not any(value is not None for value in extras.values()):
        return df

    enriched = df.copy()
    for column, value in extras.items():
        if value is not None:
            enriched[column] = value
    return enriched


def _write_csv_with_context(
    df: Optional[pd.DataFrame],
    path: Path,
    dataset_info: Optional[Dict[str, object]]
) -> None:
    """Persist a DataFrame while embedding dataset metadata columns when available."""
    if df is None:
        return
    enriched = _append_dataset_context(df, dataset_info)
    if enriched is None:
        enriched = df
    enriched.to_csv(path, index=False)


def _dataframe_block(title: str, df: Optional[pd.DataFrame]) -> List[str]:
    """Return a Markdown-formatted section for the provided DataFrame."""
    if df is None or df.empty:
        return []
    table = df.to_string(index=False)
    return [
        f"## {title}",
        "",
        "```",
        table,
        "```",
        ""
    ]


def _write_edge_evidence_card(
    csv_path: Path,
    dataset_info: Optional[Dict[str, object]],
    anchor_payload: Optional[Dict[str, object]],
    leaderboard: Optional[pd.DataFrame] = None,
    win_summary: Optional[pd.DataFrame] = None,
    margin_summary: Optional[pd.DataFrame] = None,
    margin_details: Optional[pd.DataFrame] = None,
    top_sequences: Optional[pd.DataFrame] = None,
    seq_winners: Optional[pd.DataFrame] = None,
    threshold_coverage: Optional[pd.DataFrame] = None,
    secondary_summary: Optional[pd.DataFrame] = None,
    secondary_details: Optional[pd.DataFrame] = None,
    secondary_breach_summary: Optional[pd.DataFrame] = None,
    secondary_breach_details: Optional[pd.DataFrame] = None,
    secondary_joint_summary: Optional[pd.DataFrame] = None,
    secondary_joint_details: Optional[pd.DataFrame] = None
) -> None:
    """Persist a Markdown evidence card that bundles all edge-consistency signals."""
    if not anchor_payload:
        return

    evidence_path = csv_path.with_name(f"{csv_path.stem}_edge_evidence.md")
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    lines: List[str] = [
        "# Edge-Consistency Evidence Card",
        f"Source CSV: {csv_path}",
        f"Generated (UTC): {generated_at}",
        ""
    ]

    if dataset_info:
        valid_sequences = dataset_info.get('sequences_valid')
        scanned_sequences = dataset_info.get('sequences_scanned')
        invalid_sequences = dataset_info.get('sequences_invalid')
        pristine_required = dataset_info.get('dataset_pristine_required')
        pristine_passed = dataset_info.get('dataset_pristine_passed')
        pristine_status = None
        if pristine_passed is True:
            pristine_status = "PASS"
        elif pristine_passed is False:
            pristine_status = "FAIL"

        dataset_lines = [
            "## Dataset Integrity",
            "",
            f"- Label: {dataset_info.get('dataset') or 'N/A'}",
            f"- Root: {dataset_info.get('dataset_root') or 'N/A'}",
            f"- Fingerprint: {dataset_info.get('dataset_fingerprint') or 'N/A'}",
            f"- Summary JSON: {dataset_info.get('summary_json_path') or 'N/A'}",
        ]
        if (
            valid_sequences is not None
            or scanned_sequences is not None
            or invalid_sequences is not None
        ):
            dataset_lines.append(
                f"- Validation counts: {valid_sequences if valid_sequences is not None else 'N/A'} / "
                f"{scanned_sequences if scanned_sequences is not None else 'N/A'} valid "
                f"(invalid={invalid_sequences if invalid_sequences is not None else 'N/A'})"
            )
        if pristine_status:
            requirement_note = "required" if pristine_required else "not required"
            dataset_lines.append(f"- Pristine integrity: {pristine_status} ({requirement_note})")
        dataset_lines.append("")
        lines.extend(dataset_lines)
    else:
        lines.extend([
            "## Dataset Integrity",
            "",
            "Dataset validation metadata unavailable; run with --summary-json or ensure the benchmark emits a summary.",
            ""
        ])

    summary = anchor_payload.get('summary') or {}
    lines.extend([
        "## Anchor Overview",
        "",
        f"- Anchor method: {anchor_payload.get('anchor_method')}",
        f"- Edge metric column: {anchor_payload.get('edge_metric_column')}",
        f"- Sequences evaluated: {summary.get('sequences_evaluated')}",
        f"- Comparable sequences: {summary.get('comparable_sequences')}",
        f"- Improvement rate: {summary.get('edge_improvement_rate_percent')}%",
        f"- Regression rate: {summary.get('edge_regression_rate_percent')}%",
        f"- Mean margin: {summary.get('mean_edge_margin')}",
        f"- Median margin: {summary.get('median_edge_margin')}",
        f"- Vulnerable sequences (< threshold): {summary.get('edge_vulnerable_sequences', 'N/A')}",
        f"- Vulnerable rate: {summary.get('edge_vulnerable_rate_percent', 'N/A')}%",
        f"- Margin threshold: {summary.get('edge_anchor_margin_threshold')}",
        ""
    ])

    bootstrap = anchor_payload.get('bootstrap') or {}
    if bootstrap:
        lines.extend([
            "### Bootstrap Edge-Margin Interval",
            "",
            f"- Samples: {bootstrap.get('samples')}",
            f"- Confidence: {bootstrap.get('confidence')}%",
            f"- Mean: {bootstrap.get('mean')}",
            f"- Lower bound: {bootstrap.get('lower')}",
            f"- Upper bound: {bootstrap.get('upper')}",
            ""
        ])

    regressions = anchor_payload.get('regressions') or []
    if regressions:
        lines.append("### Edge Regressions")
        lines.append("")
        for entry in regressions:
            lines.append(
                f"- {entry.get('sequence')}: margin {entry.get('edge_anchor_margin')} "
                f"(competitor={entry.get('best_competitor_method')})"
            )
        lines.append("")

    vulnerable = anchor_payload.get('vulnerable_sequences') or []
    if vulnerable:
        lines.append("### Vulnerable Sequences")
        lines.append("")
        for entry in vulnerable:
            lines.append(
                f"- {entry.get('sequence')}: margin {entry.get('edge_anchor_margin')} "
                f"(competitor={entry.get('best_competitor_method')})"
            )
        lines.append("")

    competitors = anchor_payload.get('competitors') or []
    if competitors:
        competitor_df = pd.DataFrame(competitors)
        lines.extend(_dataframe_block("Anchor Competitor Distribution", competitor_df))

    lines.extend(_dataframe_block("Method Leaderboard (EdgeConsistency)", leaderboard))
    lines.extend(_dataframe_block("Edge-Consistency Win Summary", win_summary))
    lines.extend(_dataframe_block("Edge Win Margins by Method", margin_summary))
    lines.extend(_dataframe_block("Per-Sequence Edge Win Margins", margin_details))
    lines.extend(_dataframe_block("Edge Margin Coverage", threshold_coverage))
    lines.extend(_dataframe_block("Edge vs FCD/HFTE Harmony", secondary_summary))
    lines.extend(_dataframe_block("Per-Sequence FCD/HFTE Deltas", secondary_details))
    lines.extend(_dataframe_block("Secondary Harmony Breaches", secondary_breach_summary))
    lines.extend(_dataframe_block("Per-Sequence Secondary Breach Details", secondary_breach_details))
    lines.extend(_dataframe_block("Joint Secondary Harmony Summary", secondary_joint_summary))
    lines.extend(_dataframe_block("Per-Sequence Joint Secondary Harmony", secondary_joint_details))
    lines.extend(_dataframe_block("Top Sequences by Edge Gain", top_sequences))
    lines.extend(_dataframe_block("Edge-Consistency Champions", seq_winners))

    with evidence_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")

    print(f"Edge evidence card saved to: {evidence_path}")


def _locate_edge_metric_column(df: pd.DataFrame) -> Optional[str]:
    """Return the column name representing EdgeConsistencyGain if present."""
    for name in EDGE_METRIC_CANDIDATES:
        if name in df.columns:
            return name

    for column in df.columns:
        if 'edgeconsistency' in column.lower():
            return column

    return None


def _gather_temporal_columns(df: pd.DataFrame, edge_col: Optional[str]) -> List[str]:
    """Collect all temporal stability columns, including edge-consistency if present."""
    cols = [
        c for c in df.columns
        if any(keyword in c.lower() for keyword in TEMPORAL_KEYWORDS)
    ]
    if edge_col and edge_col not in cols:
        cols.append(edge_col)
    return cols


def _resolve_anchor_method(methods: Sequence[str], requested: Optional[str]) -> Optional[str]:
    """Return the canonical method name to treat as the edge anchor."""
    if not len(methods):
        return None

    normalized = {method.lower(): method for method in methods}

    if requested:
        match = normalized.get(requested.lower())
        if match:
            return match
        print(f"Warning: requested anchor method '{requested}' not found in results. "
              f"Available methods: {sorted(methods)}")
        return None

    for method in methods:
        lower = method.lower()
        if any(token in lower for token in ANCHOR_METHOD_TOKENS):
            return method

    return None


def _run_edge_anchor_analysis(
    seq_scores: pd.DataFrame,
    anchor_method: str,
    csv_path: Path,
    edge_col: str,
    coverage_thresholds: Optional[Sequence[float]] = None,
    margin_threshold: Optional[float] = None,
    json_path: Optional[Path] = None,
    bootstrap_samples: int = 0,
    bootstrap_seed: Optional[int] = None,
    bootstrap_confidence: float = 0.95,
    dataset_validation_info: Optional[Dict[str, object]] = None,
    secondary_metrics: Optional[Dict[str, Dict[str, object]]] = None,
    secondary_tolerance: float = 0.0,
    require_secondary_harmony: bool = False
) -> Tuple[
    Optional[Dict[str, object]],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame
]:
    """Measure how strongly the anchor method outperforms competitors, including secondary metrics."""
    if seq_scores.empty:
        print("\nEdge-consistency anchor analysis skipped: no sequence-level scores available.")
        empty = pd.DataFrame()
        return None, empty, empty, empty, empty, empty, empty, empty

    anchor_records = []
    for sequence, group in seq_scores.groupby('sequence'):
        anchor_rows = group[group['method'] == anchor_method]
        if anchor_rows.empty:
            continue
        anchor_row = anchor_rows.iloc[0]
        anchor_value = anchor_row[edge_col]
        competitors = group[group['method'] != anchor_method].sort_values(edge_col, ascending=False)
        competitor_row = competitors.iloc[0] if not competitors.empty else None
        if competitor_row is None:
            competitor_method = None
            competitor_value = None
            margin = None
        else:
            competitor_method = competitor_row['method']
            competitor_value = competitor_row[edge_col]
            margin = anchor_value - competitor_value

        secondary_values: Dict[str, object] = {}
        if secondary_metrics:
            for meta in secondary_metrics.values():
                column = meta['column']
                slug = meta['slug']
                anchor_metric_value = anchor_row.get(column, None)
                competitor_metric_value = (
                    competitor_row.get(column, None) if competitor_row is not None else None
                )
                metric_delta = None
                if anchor_metric_value is not None and competitor_metric_value is not None:
                    try:
                        anchor_float = float(anchor_metric_value)
                        competitor_float = float(competitor_metric_value)
                        if meta['lower_is_better']:
                            metric_delta = competitor_float - anchor_float
                        else:
                            metric_delta = anchor_float - competitor_float
                    except Exception:
                        metric_delta = None
                secondary_values[f'anchor_{slug}'] = anchor_metric_value
                secondary_values[f'best_competitor_{slug}'] = competitor_metric_value
                secondary_values[f'{slug}_delta'] = metric_delta

        anchor_record = {
            'sequence': sequence,
            'anchor_method': anchor_method,
            'anchor_edge_gain': anchor_value,
            'best_competitor_method': competitor_method,
            'best_competitor_edge_gain': competitor_value,
            'edge_anchor_margin': margin
        }
        anchor_record.update(secondary_values)
        anchor_records.append(anchor_record)

    if not anchor_records:
        print(f"\nEdge-consistency anchor analysis skipped: anchor '{anchor_method}' "
              "does not appear in the results.")
        empty = pd.DataFrame()
        return None, empty, empty, empty, empty, empty, empty, empty

    anchor_df = pd.DataFrame(anchor_records).sort_values('sequence')
    print(f"\nEdge-consistency anchor analysis (anchor: {anchor_method}):")
    print(anchor_df.to_string(index=False))
    if dataset_validation_info:
        dataset_label = dataset_validation_info.get("dataset") or dataset_validation_info.get("dataset_root")
        fingerprint = dataset_validation_info.get("dataset_fingerprint")
        fingerprint_note = f" | fingerprint: {fingerprint}" if fingerprint else ""
        print(f"Dataset context: {dataset_label}{fingerprint_note}")

    comparable = anchor_df.dropna(subset=['edge_anchor_margin'])
    comparable_count = len(comparable)
    improved = int((comparable['edge_anchor_margin'] > 0).sum())
    tied = int((comparable['edge_anchor_margin'] == 0).sum())
    regressed = int((comparable['edge_anchor_margin'] < 0).sum())
    threshold = margin_threshold if margin_threshold is not None else 0.0
    vulnerable_df = pd.DataFrame()
    if threshold > 0:
        vulnerable_mask = (
            (comparable['edge_anchor_margin'] >= 0) &
            (comparable['edge_anchor_margin'] < threshold)
        )
        vulnerable_df = comparable[vulnerable_mask]
        vulnerable_count = int(vulnerable_mask.sum())
    else:
        vulnerable_count = 0

    def _safe_ratio(numerator: int, denominator: int) -> float:
        return round((numerator / denominator * 100), 2) if denominator else 0.0

    summary_row = {
        'anchor_method': anchor_method,
        'sequences_evaluated': len(anchor_df),
        'comparable_sequences': comparable_count,
        'improved_sequences': improved,
        'tied_sequences': tied,
        'regressed_sequences': regressed,
        'edge_improvement_rate_percent': _safe_ratio(improved, comparable_count),
        'edge_regression_rate_percent': _safe_ratio(regressed, comparable_count),
        'mean_edge_margin': comparable['edge_anchor_margin'].mean() if comparable_count else None,
        'median_edge_margin': comparable['edge_anchor_margin'].median() if comparable_count else None,
        'edge_anchor_margin_threshold': threshold
    }
    if threshold > 0:
        summary_row.update({
            'edge_vulnerable_sequences': vulnerable_count,
            'edge_vulnerable_rate_percent': _safe_ratio(vulnerable_count, comparable_count)
        })

    bootstrap_df = pd.DataFrame()
    coverage_df = pd.DataFrame()
    bootstrap_stats = {}
    if bootstrap_samples and bootstrap_samples > 0 and comparable_count:
        confidence = float(bootstrap_confidence) if bootstrap_confidence else 0.95
        confidence = max(0.0, min(confidence, 0.999))
        margins = comparable['edge_anchor_margin'].to_numpy(dtype=float)
        rng = np.random.default_rng(bootstrap_seed)
        sample_size = len(margins)
        bootstrap_means = np.empty(int(bootstrap_samples), dtype=float)
        for idx in range(int(bootstrap_samples)):
            resample = rng.choice(margins, size=sample_size, replace=True)
            bootstrap_means[idx] = float(np.mean(resample))
        alpha = (1.0 - confidence) / 2.0
        lower = float(np.percentile(bootstrap_means, alpha * 100))
        upper = float(np.percentile(bootstrap_means, (1 - alpha) * 100))
        bootstrap_stats = {
            'samples': int(bootstrap_samples),
            'confidence': confidence,
            'mean_edge_margin': float(np.mean(bootstrap_means)),
            'ci_lower': lower,
            'ci_upper': upper,
            'seed': bootstrap_seed
        }
        summary_row.update({
            'edge_anchor_bootstrap_samples': bootstrap_stats['samples'],
            'edge_anchor_bootstrap_confidence': confidence,
            'edge_anchor_bootstrap_mean_margin': bootstrap_stats['mean_edge_margin'],
            'edge_anchor_bootstrap_ci_lower': lower,
            'edge_anchor_bootstrap_ci_upper': upper
        })
        bootstrap_df = pd.DataFrame({
            'bootstrap_iteration': np.arange(1, bootstrap_stats['samples'] + 1),
            'mean_edge_margin': bootstrap_means
        })
        print(
            "\nBootstrap estimate of mean edge margin "
            f"(n={bootstrap_stats['samples']}, {confidence*100:.1f}% CI): "
            f"{bootstrap_stats['mean_edge_margin']:.4f} "
            f"[{lower:.4f}, {upper:.4f}]"
        )
    elif bootstrap_samples and bootstrap_samples > 0:
        print("\nBootstrap edge-margin estimation skipped: not enough comparable sequences.")

    summary_row['secondary_harmony_required'] = require_secondary_harmony

    summary = pd.DataFrame([summary_row])

    normalized_thresholds: List[float] = []
    if coverage_thresholds:
        normalized_thresholds = sorted({float(value) for value in coverage_thresholds})
    elif margin_threshold is not None:
        normalized_thresholds = [float(margin_threshold)]

    if normalized_thresholds and comparable_count:
        coverage_rows: List[Dict[str, object]] = []
        for threshold_value in normalized_thresholds:
            meeting = int((comparable['edge_anchor_margin'] >= threshold_value).sum())
            coverage_rows.append({
                'margin_threshold': threshold_value,
                'sequences_meeting_threshold': meeting,
                'coverage_rate_percent': _safe_ratio(meeting, comparable_count)
            })
        coverage_df = pd.DataFrame(coverage_rows)
        print("\nEdge anchor coverage by margin threshold:")
        print(coverage_df.to_string(index=False))

    tolerance = float(secondary_tolerance or 0.0)
    if tolerance < 0:
        tolerance = 0.0
    secondary_summary_df = pd.DataFrame()
    secondary_detail_df = pd.DataFrame()
    secondary_breach_summary_df = pd.DataFrame()
    secondary_breach_detail_df = pd.DataFrame()
    secondary_joint_summary_df = pd.DataFrame()
    secondary_joint_detail_df = pd.DataFrame()
    if secondary_metrics:
        detail_frames: List[pd.DataFrame] = []
        breach_frames: List[pd.DataFrame] = []
        summary_rows: List[Dict[str, object]] = []
        for meta in secondary_metrics.values():
            slug = meta['slug']
            label = meta['label']
            anchor_col = f"anchor_{slug}"
            competitor_col = f"best_competitor_{slug}"
            delta_col = f"{slug}_delta"
            expected_cols = {anchor_col, competitor_col, delta_col}
            if not expected_cols.issubset(anchor_df.columns):
                continue
            metric_details = anchor_df[
                ['sequence', 'anchor_method', 'best_competitor_method', anchor_col, competitor_col, delta_col]
            ].copy()
            metric_details = metric_details.rename(columns={
                anchor_col: 'anchor_value',
                competitor_col: 'competitor_value',
                delta_col: 'delta'
            })
            metric_details['metric_label'] = label
            metric_details['tolerance'] = tolerance
            metric_details = metric_details.dropna(subset=['delta'])
            if metric_details.empty:
                continue
            better_mask = metric_details['delta'] > tolerance
            worse_mask = metric_details['delta'] < -tolerance
            within_mask = (~better_mask) & (~worse_mask)
            metric_details['harmony_status'] = 'within_tolerance'
            metric_details.loc[better_mask, 'harmony_status'] = 'anchor_better'
            metric_details.loc[worse_mask, 'harmony_status'] = 'anchor_worse'
            detail_frames.append(metric_details)
            if worse_mask.any():
                breach_frames.append(metric_details[worse_mask].copy())
            summary_rows.append({
                'metric_label': label,
                'metric_column': meta['column'],
                'lower_is_better': meta['lower_is_better'],
                'tolerance': tolerance,
                'sequences_compared': len(metric_details),
                'anchor_better_sequences': int(better_mask.sum()),
                'anchor_worse_sequences': int(worse_mask.sum()),
                'within_tolerance_sequences': int(within_mask.sum()),
                'better_rate_percent': _safe_ratio(int(better_mask.sum()), len(metric_details)),
                'worse_rate_percent': _safe_ratio(int(worse_mask.sum()), len(metric_details)),
                'within_tolerance_rate_percent': _safe_ratio(int(within_mask.sum()), len(metric_details)),
                'mean_delta': metric_details['delta'].mean(),
                'median_delta': metric_details['delta'].median()
            })
        joint_rows: List[Dict[str, object]] = []
        if summary_rows:
            secondary_summary_df = pd.DataFrame(summary_rows)
            print("\nAnchor secondary metric harmony (FCD/HFTE):")
            print(secondary_summary_df.to_string(index=False))
        if detail_frames:
            secondary_detail_df = pd.concat(detail_frames, ignore_index=True)
        if breach_frames:
            secondary_breach_detail_df = pd.concat(breach_frames, ignore_index=True)
            secondary_breach_summary_df = (
                secondary_breach_detail_df.groupby('sequence')
                .agg(
                    metrics_breaching=('metric_label', 'nunique'),
                    total_breaches=('metric_label', 'count'),
                    worst_delta=('delta', 'min')
                )
                .reset_index()
                .sort_values('total_breaches', ascending=False)
            )
            print("\nSecondary metric harmony breaches detected:")
            print(secondary_breach_summary_df.to_string(index=False))
        if detail_frames:
            per_sequence = (
                secondary_detail_df.groupby('sequence')
                .agg(
                    metrics_evaluated=('metric_label', 'count'),
                    anchor_better_metrics=('harmony_status', lambda x: (x == 'anchor_better').sum()),
                    anchor_worse_metrics=('harmony_status', lambda x: (x == 'anchor_worse').sum()),
                    within_tolerance_metrics=('harmony_status', lambda x: (x == 'within_tolerance').sum()),
                    min_delta=('delta', 'min'),
                    max_delta=('delta', 'max')
                )
                .reset_index()
            )
            per_sequence['joint_all_better'] = per_sequence['anchor_better_metrics'] == per_sequence['metrics_evaluated']
            per_sequence['joint_without_losses'] = per_sequence['anchor_worse_metrics'] == 0
            per_sequence['joint_status'] = 'anchor_joint_breach'
            per_sequence.loc[per_sequence['joint_without_losses'], 'joint_status'] = 'anchor_within_or_better'
            per_sequence.loc[per_sequence['joint_all_better'], 'joint_status'] = 'anchor_joint_dominance'
            metrics_present = (
                secondary_detail_df.groupby('sequence')['metric_label']
                .apply(lambda values: ",".join(sorted(set(values))))
            )
            per_sequence = per_sequence.merge(
                metrics_present.rename('metrics_present'),
                on='sequence',
                how='left'
            )
            per_sequence['tolerance'] = tolerance
            secondary_joint_detail_df = per_sequence
            total_sequences = len(per_sequence)
            dominance = int((per_sequence['joint_all_better']).sum())
            safe = int((per_sequence['joint_without_losses']).sum())
            breached = int((per_sequence['anchor_worse_metrics'] > 0).sum())
            joint_rows.append({
                'metric_set': 'all_detected_secondary',
                'tolerance': tolerance,
                'metrics_available': ",".join(sorted(secondary_metrics.keys())),
                'sequences_evaluated': total_sequences,
                'joint_dominance_sequences': dominance,
                'joint_safe_sequences': safe,
                'joint_breach_sequences': breached,
                'joint_dominance_rate_percent': _safe_ratio(dominance, total_sequences),
                'joint_safe_rate_percent': _safe_ratio(safe, total_sequences),
                'joint_breach_rate_percent': _safe_ratio(breached, total_sequences)
            })
        if joint_rows:
            secondary_joint_summary_df = pd.DataFrame(joint_rows)
            print("\nJoint secondary harmony summary:")
            print(secondary_joint_summary_df.to_string(index=False))

    competitor_summary = (
        anchor_df.dropna(subset=['best_competitor_method'])
        .groupby('best_competitor_method')
        .size()
        .reset_index(name='sequences_contested')
        .sort_values('sequences_contested', ascending=False)
    )

    print("\nAnchor advantage summary:")
    print(summary.to_string(index=False))

    if not competitor_summary.empty:
        print("\nMost common competitors challenging the anchor:")
        print(competitor_summary.to_string(index=False))

    detail_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_sequences.csv")
    summary_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_summary.csv")
    competitor_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_competitors.csv")
    regression_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_regressions.csv")
    vulnerable_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_vulnerable.csv")
    bootstrap_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_bootstrap.csv")
    coverage_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_thresholds.csv")
    secondary_summary_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_summary.csv")
    secondary_detail_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_sequences.csv")
    secondary_breach_summary_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_breach_summary.csv")
    secondary_breach_detail_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_breaches.csv")
    secondary_joint_summary_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_joint_summary.csv")
    secondary_joint_detail_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_joint_sequences.csv")

    _write_csv_with_context(anchor_df, detail_path, dataset_validation_info)
    _write_csv_with_context(summary, summary_path, dataset_validation_info)
    _write_csv_with_context(competitor_summary, competitor_path, dataset_validation_info)
    regressions = comparable[comparable['edge_anchor_margin'] < 0]
    if not regressions.empty:
        _write_csv_with_context(regressions, regression_path, dataset_validation_info)
        print(f"Edge anchor regressions saved to: {regression_path}")
    if threshold > 0 and not vulnerable_df.empty:
        _write_csv_with_context(vulnerable_df, vulnerable_path, dataset_validation_info)
        print(f"Edge anchor vulnerable sequences (<{threshold} margin) saved to: {vulnerable_path}")
    if not bootstrap_df.empty:
        _write_csv_with_context(bootstrap_df, bootstrap_path, dataset_validation_info)
        print(f"Edge anchor bootstrap samples saved to: {bootstrap_path}")
    if not coverage_df.empty:
        _write_csv_with_context(coverage_df, coverage_path, dataset_validation_info)
        print(f"Edge anchor threshold coverage saved to: {coverage_path}")
    if not secondary_summary_df.empty:
        _write_csv_with_context(secondary_summary_df, secondary_summary_path, dataset_validation_info)
        print(f"Edge anchor secondary metric summary saved to: {secondary_summary_path}")
    if not secondary_detail_df.empty:
        _write_csv_with_context(secondary_detail_df, secondary_detail_path, dataset_validation_info)
        print(f"Edge anchor secondary metric sequences saved to: {secondary_detail_path}")
    if not secondary_breach_summary_df.empty:
        _write_csv_with_context(secondary_breach_summary_df, secondary_breach_summary_path, dataset_validation_info)
        print(f"Edge anchor secondary breach summary saved to: {secondary_breach_summary_path}")
    if not secondary_breach_detail_df.empty:
        _write_csv_with_context(secondary_breach_detail_df, secondary_breach_detail_path, dataset_validation_info)
        print(f"Edge anchor secondary breach details saved to: {secondary_breach_detail_path}")
    if not secondary_joint_summary_df.empty:
        _write_csv_with_context(secondary_joint_summary_df, secondary_joint_summary_path, dataset_validation_info)
        print(f"Edge anchor joint secondary harmony summary saved to: {secondary_joint_summary_path}")
    if not secondary_joint_detail_df.empty:
        _write_csv_with_context(secondary_joint_detail_df, secondary_joint_detail_path, dataset_validation_info)
        print(f"Edge anchor joint secondary harmony sequences saved to: {secondary_joint_detail_path}")

    if require_secondary_harmony:
        if not secondary_metrics:
            raise SystemExit(
                "Secondary harmony required, but no secondary temporal metrics (FCD/HFTE) "
                "were detected in the benchmark CSV."
            )
        if secondary_detail_df.empty:
            raise SystemExit(
                "Secondary harmony required, but no sequences contained the necessary secondary "
                "metrics to evaluate the tolerance gate."
            )
        if not secondary_breach_detail_df.empty:
            print("\nSecondary harmony requirement FAILED: anchor breaches detected.")
            print(secondary_breach_detail_df.to_string(index=False))
            raise SystemExit(
                "Edge anchor violates the secondary harmony requirement—see the breach table above."
            )
        print("\nSecondary harmony requirement satisfied: anchor is within tolerance for all sequences/metrics.")

    if json_path is None:
        json_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_summary.json")

    payload = {
        'anchor_method': anchor_method,
        'edge_metric_column': edge_col,
        'margin_threshold': threshold,
        'sequences': anchor_df.to_dict(orient='records'),
        'summary': summary_row,
        'competitors': competitor_summary.to_dict(orient='records'),
        'regressions': regressions.to_dict(orient='records') if not regressions.empty else [],
        'vulnerable_sequences': (
            vulnerable_df.to_dict(orient='records') if threshold > 0 and not vulnerable_df.empty else []
        ),
        'bootstrap': bootstrap_stats,
        'threshold_coverage': coverage_df.to_dict(orient='records') if not coverage_df.empty else []
    }
    if dataset_validation_info:
        payload['dataset_validation'] = dataset_validation_info
    if not secondary_summary_df.empty or not secondary_detail_df.empty:
        secondary_payload: Dict[str, object] = {
            'tolerance': tolerance,
            'metrics': secondary_summary_df.to_dict(orient='records') if not secondary_summary_df.empty else [],
            'sequences': (
                secondary_detail_df.to_dict(orient='records') if not secondary_detail_df.empty else []
            )
        }
        if not secondary_breach_detail_df.empty:
            secondary_payload['breaches'] = secondary_breach_detail_df.to_dict(orient='records')
            if not secondary_breach_summary_df.empty:
                secondary_payload['breach_summary'] = secondary_breach_summary_df.to_dict(orient='records')
        if not secondary_joint_summary_df.empty or not secondary_joint_detail_df.empty:
            secondary_payload['joint_harmony'] = {
                'summary': (
                    secondary_joint_summary_df.to_dict(orient='records')
                    if not secondary_joint_summary_df.empty else []
                ),
                'sequences': (
                    secondary_joint_detail_df.to_dict(orient='records')
                    if not secondary_joint_detail_df.empty else []
                )
            }
        payload['secondary_metrics'] = secondary_payload

    payload['secondary_harmony_required'] = require_secondary_harmony

    with open(json_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"Edge anchor JSON summary saved to: {json_path}")

    print(f"\nEdge anchor per-sequence details saved to: {detail_path}")
    print(f"Edge anchor summary saved to: {summary_path}")
    if not competitor_summary.empty:
        print(f"Edge anchor competitor distribution saved to: {competitor_path}")

    return (
        payload,
        coverage_df,
        secondary_summary_df,
        secondary_detail_df,
        secondary_breach_summary_df,
        secondary_breach_detail_df,
        secondary_joint_summary_df,
        secondary_joint_detail_df
    )


def load_and_analyze(
    csv_path: Path,
    edge_anchor_method: Optional[str] = None,
    edge_anchor_margin_threshold: Optional[float] = None,
    edge_anchor_coverage_thresholds: Optional[Sequence[float]] = None,
    edge_anchor_json: Optional[Path] = None,
    edge_anchor_bootstrap_samples: int = 0,
    edge_anchor_bootstrap_seed: Optional[int] = None,
    edge_anchor_bootstrap_confidence: float = 0.95,
    summary_json_path: Optional[Path] = None,
    require_dataset_validation: bool = False,
    require_pristine_dataset: bool = False,
    edge_anchor_secondary_tolerance: float = 0.0,
    require_secondary_harmony: bool = False
) -> pd.DataFrame:
    """Load CSV and compute statistics."""
    df = pd.read_csv(csv_path)
    edge_col = _locate_edge_metric_column(df)
    secondary_metrics = _detect_secondary_metric_columns(df)
    resolved_anchor = None
    if edge_col and 'method' in df.columns:
        resolved_anchor = _resolve_anchor_method(df['method'].unique(), edge_anchor_method)

    summary_payload, resolved_summary_path = _load_summary_payload(csv_path, summary_json_path)
    dataset_validation_info = _summarize_dataset_validation(
        summary_payload,
        resolved_summary_path,
        require_validation=require_dataset_validation,
        require_pristine=require_pristine_dataset
    )

    leaderboard_df: Optional[pd.DataFrame] = None
    win_summary_df: Optional[pd.DataFrame] = None
    seq_winners_df: Optional[pd.DataFrame] = None
    margin_summary_df: Optional[pd.DataFrame] = None
    margin_detail_df: Optional[pd.DataFrame] = None
    top_sequences_df: Optional[pd.DataFrame] = None
    anchor_payload: Optional[Dict[str, object]] = None
    coverage_df: Optional[pd.DataFrame] = None
    secondary_summary_df: Optional[pd.DataFrame] = None
    secondary_detail_df: Optional[pd.DataFrame] = None
    secondary_breach_summary_df: Optional[pd.DataFrame] = None
    secondary_breach_detail_df: Optional[pd.DataFrame] = None
    secondary_joint_summary_df: Optional[pd.DataFrame] = None
    secondary_joint_detail_df: Optional[pd.DataFrame] = None

    print(f"\n{'='*80}")
    print(f"ANALYSIS: {csv_path}")
    print(f"{'='*80}\n")

    # Show basic info
    print(f"Total rows: {len(df)}")
    print(f"Sequences: {df['sequence'].unique() if 'sequence' in df.columns else 'N/A'}")
    print(f"\nColumns: {list(df.columns)}\n")

    # Group by sequence and compute mean metrics
    if 'sequence' in df.columns:
        print("="*80)
        print("PER-SEQUENCE SUMMARY")
        print("="*80)

        temporal_cols = _gather_temporal_columns(df, edge_col)
        if temporal_cols:
            print(f"\nTemporal metrics found: {temporal_cols}\n")
            grouped = df.groupby('sequence')[temporal_cols].agg(['mean', 'std', 'min', 'max'])
            print(grouped.to_string())

        # Spatial metrics
        spatial_cols = [c for c in df.columns if any(x in c.lower() for x in
                       ['sad', 'mse', 'grad', 'conn', 'ssim'])]

        if spatial_cols:
            print(f"\n\nSpatial metrics found: {spatial_cols}\n")
            grouped = df.groupby('sequence')[spatial_cols].agg(['mean', 'std'])
            print(grouped.to_string())

    # Overall statistics
    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80 + "\n")

    numeric_cols = df.select_dtypes(include='number').columns
    stats = df[numeric_cols].describe()
    print(stats.to_string())

    # Check for methods comparison
    if 'method' in df.columns:
        print("\n" + "="*80)
        print("METHOD COMPARISON")
        print("="*80 + "\n")

        temporal_cols = _gather_temporal_columns(df, edge_col)
        method_cols = [c for c in temporal_cols if c in df.columns]
        if method_cols:
            method_comp = df.groupby('method')[method_cols].mean()
            print(method_comp.to_string())

        if edge_col and edge_col in df.columns:
            ranking = df.groupby('method')[edge_col].mean().sort_values(ascending=False)
            print("\nEdge-consistency gain by method (higher is better):")
            print(ranking.to_string())

            top_sequences = (
                df[['sequence', 'method', edge_col]]
                .sort_values(edge_col, ascending=False)
                .head(5)
            )
            print("\nTop sequences by edge-consistency gain:")
            print(top_sequences.to_string(index=False))
            top_sequences_df = top_sequences.copy()

            leaderboard = ranking.reset_index()
            leaderboard.columns = ['method', edge_col]
            leaderboard['edge_rank'] = leaderboard[edge_col].rank(method='dense', ascending=False).astype(int)
            leaderboard_path = csv_path.with_name(f"{csv_path.stem}_edge_leaderboard.csv")
            _write_csv_with_context(leaderboard, leaderboard_path, dataset_validation_info)
            print(f"\nEdge-consistency leaderboard saved to: {leaderboard_path}")
            leaderboard_df = leaderboard.copy()

            if 'sequence' in df.columns:
                idx = df.groupby('sequence')[edge_col].idxmax()
                seq_winners = df.loc[idx, ['sequence', 'method', edge_col]].sort_values('sequence')
                seq_winners_df = seq_winners.copy()

                win_counts = seq_winners['method'].value_counts().sort_values(ascending=False)
                total_sequences = seq_winners['sequence'].nunique()
                win_summary = pd.DataFrame({
                    'method': win_counts.index,
                    'edge_consistency_wins': win_counts.values,
                    'edge_win_rate_percent': (win_counts.values / total_sequences * 100).round(2)
                })
                win_summary_df = win_summary.copy()

                print("\nEdge-consistency wins per method:")
                print(win_summary.to_string(index=False))
                print("\nSequence-level edge-consistency champions:")
                print(seq_winners.to_string(index=False))

                wins_path = csv_path.with_name(f"{csv_path.stem}_edge_wins.csv")
                _write_csv_with_context(win_summary, wins_path, dataset_validation_info)

                champions_path = csv_path.with_name(f"{csv_path.stem}_edge_champions.csv")
                _write_csv_with_context(seq_winners, champions_path, dataset_validation_info)

                print(f"\nEdge-consistency win summary saved to: {wins_path}")
                print(f"Edge-consistency per-sequence champions saved to: {champions_path}")

                # Measure how decisively each method wins the edge metric.
                seq_metric_columns: List[str] = [edge_col]
                if secondary_metrics:
                    for meta in secondary_metrics.values():
                        column = meta['column']
                        if column in df.columns and column not in seq_metric_columns:
                            seq_metric_columns.append(column)

                seq_scores = (
                    df.groupby(['sequence', 'method'])[seq_metric_columns]
                    .mean()
                    .reset_index()
                )

                margin_rows = []
                for sequence, group in seq_scores.groupby('sequence'):
                    sorted_group = group.sort_values(edge_col, ascending=False).reset_index(drop=True)
                    if sorted_group.empty:
                        continue
                    best = sorted_group.iloc[0]
                    runner_value = sorted_group.iloc[1][edge_col] if len(sorted_group) > 1 else None
                    margin = None if runner_value is None else best[edge_col] - runner_value
                    margin_rows.append({
                        'sequence': sequence,
                        'method': best['method'],
                        edge_col: best[edge_col],
                        'edge_win_margin': margin
                    })

                if margin_rows:
                    margin_df = pd.DataFrame(margin_rows)
                    margin_summary = margin_df.groupby('method').agg(
                        edge_margin_mean=('edge_win_margin', 'mean'),
                        edge_margin_median=('edge_win_margin', 'median'),
                        decisive_edge_wins=('edge_win_margin', lambda x: (x > 0.0).sum()),
                        sequences_covered=('sequence', 'nunique')
                    ).reset_index()
                    margin_summary_df = margin_summary.copy()
                    margin_detail_df = margin_df.copy()

                    print("\nEdge-consistency win margins:")
                    print(margin_summary.to_string(index=False))

                    margin_path = csv_path.with_name(f"{csv_path.stem}_edge_margins.csv")
                    _write_csv_with_context(margin_summary, margin_path, dataset_validation_info)
                    detailed_margin_path = csv_path.with_name(f"{csv_path.stem}_edge_margin_sequences.csv")
                    _write_csv_with_context(margin_df, detailed_margin_path, dataset_validation_info)

                    print(f"\nEdge-consistency win margins saved to: {margin_path}")
                    print(f"Per-sequence edge win margins saved to: {detailed_margin_path}")

                if resolved_anchor:
                    anchor_json_path = edge_anchor_json or csv_path.with_name(
                        f"{csv_path.stem}_edge_anchor_summary.json"
                    )
                    (
                        anchor_payload,
                        coverage_df,
                        secondary_summary_df,
                        secondary_detail_df,
                        secondary_breach_summary_df,
                        secondary_breach_detail_df,
                        secondary_joint_summary_df,
                        secondary_joint_detail_df
                    ) = _run_edge_anchor_analysis(
                        seq_scores,
                        resolved_anchor,
                        csv_path,
                        edge_col,
                        coverage_thresholds=edge_anchor_coverage_thresholds,
                        margin_threshold=edge_anchor_margin_threshold,
                        json_path=anchor_json_path,
                        bootstrap_samples=edge_anchor_bootstrap_samples,
                        bootstrap_seed=edge_anchor_bootstrap_seed,
                        bootstrap_confidence=edge_anchor_bootstrap_confidence,
                        dataset_validation_info=dataset_validation_info,
                        secondary_metrics=secondary_metrics,
                        secondary_tolerance=edge_anchor_secondary_tolerance,
                        require_secondary_harmony=require_secondary_harmony
                    )

    _write_edge_evidence_card(
        csv_path,
        dataset_validation_info,
        anchor_payload,
        leaderboard=leaderboard_df,
        win_summary=win_summary_df,
        margin_summary=margin_summary_df,
        margin_details=margin_detail_df,
        top_sequences=top_sequences_df,
        seq_winners=seq_winners_df,
        threshold_coverage=coverage_df,
        secondary_summary=secondary_summary_df,
        secondary_details=secondary_detail_df,
        secondary_breach_summary=secondary_breach_summary_df,
        secondary_breach_details=secondary_breach_detail_df,
        secondary_joint_summary=secondary_joint_summary_df,
        secondary_joint_details=secondary_joint_detail_df
    )

    if (
        require_secondary_harmony
        and secondary_breach_detail_df is not None
        and isinstance(secondary_breach_detail_df, pd.DataFrame)
        and not secondary_breach_detail_df.empty
    ):
        sequences = sorted(secondary_breach_detail_df['sequence'].unique())
        detail_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_breaches.csv")
        summary_path = csv_path.with_name(f"{csv_path.stem}_edge_anchor_secondary_breach_summary.csv")
        sequence_list = ", ".join(sequences)
        raise SystemExit(
            "Secondary metric harmony required, but the anchor violated the tolerance on "
            f"{len(sequences)} sequence(s): {sequence_list}. "
            f"See {detail_path} and {summary_path} for details."
        )

    return df


def generate_latex_table(df: pd.DataFrame, output_path: Path) -> None:
    """Generate LaTeX table for CVPR paper."""
    edge_col = _locate_edge_metric_column(df)

    # Define key metrics for paper
    metrics: List[Tuple[str, str]] = [
        ('FCD', 'flow_compensated_delta'),
        ('HFTE', 'high_frequency_temporal_energy'),
        ('SAD', 'sad'),
        ('MSE', 'mse')
    ]
    if edge_col:
        metrics.append(('EdgeCons%', edge_col))

    # Check which metrics exist
    available_metrics = [(label, col) for label, col in metrics if col in df.columns]

    if not available_metrics:
        print("Warning: No standard metrics found for LaTeX table")
        return

    # Group by sequence and method if available
    metric_cols = [col for _, col in available_metrics]
    if 'sequence' in df.columns and 'method' in df.columns:
        pivot = df.groupby(['sequence', 'method'])[metric_cols].mean()
    elif 'sequence' in df.columns:
        pivot = df.groupby('sequence')[metric_cols].mean()
    else:
        print("Cannot generate table: missing sequence/method columns")
        return

    # Generate LaTeX
    latex_output = output_path.with_suffix('.tex')
    with open(latex_output, 'w') as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{EC-TSS Temporal Stability Results}\n")
        f.write("\\label{tab:ectss_results}\n")
        f.write("\\begin{tabular}{l" + "c"*len(available_metrics) + "}\n")
        f.write("\\toprule\n")
        f.write("Sequence & " + " & ".join(label for label, _ in available_metrics) + " \\\\\n")
        f.write("\\midrule\n")

        for idx, row in pivot.iterrows():
            seq_name = idx if isinstance(idx, str) else idx[0]
            values = " & ".join([f"{row[col]:.4f}" for _, col in available_metrics])
            f.write(f"{seq_name} & {values} \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"\nLaTeX table saved to: {latex_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze EC-TSS benchmark CSVs and generate paper-ready summaries."
    )
    parser.add_argument("csv", type=Path, help="Path to benchmark CSV.")
    parser.add_argument(
        "--edge-anchor-method",
        dest="edge_anchor_method",
        default=None,
        help="Canonical method name to treat as the edge-consistency anchor (default: auto-detect EC-TSS)."
    )
    parser.add_argument(
        "--edge-anchor-margin-threshold",
        dest="edge_anchor_margin_threshold",
        type=float,
        default=0.5,
        help="Highlight anchor wins with less than this EdgeConsistency margin (percent). "
             "Set to 0 to disable vulnerable-sequence tracking."
    )
    parser.add_argument(
        "--edge-anchor-json",
        dest="edge_anchor_json",
        type=Path,
        default=None,
        help="Optional path for the edge anchor JSON payload (default: <csv>_edge_anchor_summary.json)."
    )
    parser.add_argument(
        "--edge-anchor-bootstrap-samples",
        dest="edge_anchor_bootstrap_samples",
        type=int,
        default=0,
        help="Number of bootstrap resamples for estimating the anchor's mean edge margin (0 disables)."
    )
    parser.add_argument(
        "--edge-anchor-bootstrap-seed",
        dest="edge_anchor_bootstrap_seed",
        type=int,
        default=None,
        help="Random seed for edge anchor bootstrap resampling."
    )
    parser.add_argument(
        "--edge-anchor-bootstrap-confidence",
        dest="edge_anchor_bootstrap_confidence",
        type=float,
        default=0.95,
        help="Confidence level (0-1) for the bootstrap edge-margin interval."
    )
    parser.add_argument(
        "--edge-anchor-secondary-tolerance",
        dest="edge_anchor_secondary_tolerance",
        type=float,
        default=0.0,
        help=(
            "Allowable degradation (absolute units) for secondary metrics (FCD/HFTE) when "
            "computing joint dominance coverage."
        )
    )
    parser.add_argument(
        "--require-secondary-harmony",
        dest="require_secondary_harmony",
        action="store_true",
        help=(
            "Abort the analysis if the anchor falls outside the FCD/HFTE tolerance on any sequence."
        )
    )
    parser.add_argument(
        "--edge-anchor-coverage-threshold",
        dest="edge_anchor_coverage_thresholds",
        action="append",
        type=float,
        help=(
            "Add an EdgeConsistency margin threshold (percent) for coverage reporting; "
            "repeat the flag for multiple values."
        )
    )
    parser.add_argument(
        "--summary-json",
        dest="summary_json",
        type=Path,
        default=None,
        help="Optional path to the run_temporal_benchmark summary JSON (auto-detected if omitted)."
    )
    parser.add_argument(
        "--require-dataset-validation",
        dest="require_dataset_validation",
        action="store_true",
        help="Abort if dataset validation metadata is missing or indicates the gate was skipped."
    )
    parser.add_argument(
        "--require-pristine-dataset",
        dest="require_pristine_dataset",
        action="store_true",
        help=(
            "Abort if dataset validation reports any broken sequences or omits the invalid-sequence count."
        )
    )
    args = parser.parse_args()
    coverage_thresholds: Sequence[float]
    if args.edge_anchor_coverage_thresholds:
        coverage_thresholds = args.edge_anchor_coverage_thresholds
    else:
        coverage_thresholds = list(DEFAULT_EDGE_COVERAGE_THRESHOLDS)

    if not args.csv.exists():
        print(f"Error: {args.csv} not found")
        sys.exit(1)

    dataframe = load_and_analyze(
        args.csv,
        edge_anchor_method=args.edge_anchor_method,
        edge_anchor_margin_threshold=args.edge_anchor_margin_threshold,
        edge_anchor_coverage_thresholds=coverage_thresholds,
        edge_anchor_json=args.edge_anchor_json,
        edge_anchor_bootstrap_samples=args.edge_anchor_bootstrap_samples,
        edge_anchor_bootstrap_seed=args.edge_anchor_bootstrap_seed,
        edge_anchor_bootstrap_confidence=args.edge_anchor_bootstrap_confidence,
        summary_json_path=args.summary_json,
        require_dataset_validation=args.require_dataset_validation,
        require_pristine_dataset=args.require_pristine_dataset,
        edge_anchor_secondary_tolerance=args.edge_anchor_secondary_tolerance,
        require_secondary_harmony=args.require_secondary_harmony
    )
    generate_latex_table(dataframe, args.csv)

    print(f"\n{'='*80}")
    print("Analysis complete!")
    print(f"{'='*80}\n")
