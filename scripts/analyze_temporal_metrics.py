#!/usr/bin/env python3
"""Summarize temporal shimmer metrics across benchmark runs.

This utility ingests one or more CSV exports produced by
`run_temporal_benchmark.py`, compares every smoothing method against a
baseline (default: per-frame), and emits JSON/console summaries that quantify
how much each technique improves or regresses on FCD and HFTE.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import string
from collections import defaultdict
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple


ANALYZER_SOURCE_PATH = Path(__file__).resolve()
try:
    ANALYZER_SOURCE_SHA256 = hashlib.sha256(ANALYZER_SOURCE_PATH.read_bytes()).hexdigest()
except OSError:
    ANALYZER_SOURCE_SHA256 = None


EDGE_CONSISTENCY_FIELD = "EdgeConsistencyGain_percent"


NUMERIC_FLOAT_FIELDS = [
    "FCD_mean",
    "FCD_std",
    "FCD_p95",
    "FCD_burst_ratio",
    "HFTE_mean",
    "HFTE_std",
    "HFTE_p95",
    "HFTE_burst_ratio",
    "EdgeFCD_mean",
    "EdgeFCD_std",
    "EdgeFCD_p95",
    "EdgeFCD_burst_ratio",
    "EdgeHFTE_mean",
    "EdgeHFTE_std",
    "EdgeHFTE_p95",
    "EdgeHFTE_burst_ratio",
    "OcclFCD_mean",
    "OcclFCD_std",
    "OcclFCD_p95",
    "OcclFCD_burst_ratio",
    "OcclHFTE_mean",
    "OcclHFTE_std",
    "OcclHFTE_p95",
    "OcclHFTE_burst_ratio",
    EDGE_CONSISTENCY_FIELD,
]
NUMERIC_INT_FIELDS = [
    "frames",
    "frame_pairs",
    "deltas",
    "frame_limit",
    "sequence_count",
    "sample_count",
    "min_frames_required",
]

SUBSET_MANIFEST_FIELD_SPECS = (
    ("subset_manifest_path", "path", "str"),
    ("subset_manifest_uid", "uid", "str"),
    ("subset_manifest_destination", "destination", "str"),
    ("subset_manifest_source", "source", "str"),
    ("subset_manifest_entry_count", "entry_count", "int"),
    ("subset_manifest_hash_files", "hash_files", "bool"),
    ("subset_manifest_hash_algorithm", "hash_algorithm", "str"),
    ("subset_manifest_copy_mode", "copy_mode", "str"),
    ("subset_manifest_max_sequences", "max_sequences", "int"),
    ("subset_manifest_max_frames", "max_frames", "int"),
    ("subset_manifest_shuffle_sequences", "shuffle_sequences", "bool"),
    ("subset_manifest_random_frames", "random_frames", "bool"),
    ("subset_manifest_even_frames", "even_frames", "bool"),
    ("subset_manifest_seed", "seed", "int"),
    ("subset_manifest_verified", "verified", "bool"),
    ("subset_manifest_verified_at", "verified_at", "str"),
    ("subset_manifest_verification_skip_hash", "verification_skip_hash", "bool"),
    ("subset_manifest_image_dir", "image_dir", "str"),
    ("subset_manifest_alpha_dir", "alpha_dir", "str"),
    ("subset_manifest_extensions", "extensions", "str"),
    ("subset_manifest_created_at", "created_at", "str"),
    ("subset_manifest_command", "command", "str"),
    ("subset_manifest_tool", "tool", "str"),
    ("subset_manifest_hostname", "hostname", "str"),
    ("subset_manifest_user", "user", "str"),
    ("subset_manifest_python_version", "python_version", "str"),
    ("subset_manifest_platform", "platform", "str"),
    ("subset_manifest_git_commit", "git_commit", "str"),
    ("subset_manifest_git_branch", "git_branch", "str"),
    ("subset_manifest_git_describe", "git_describe", "str"),
    ("subset_manifest_git_dirty", "git_dirty", "bool"),
    ("subset_manifest_git_root", "git_root", "str"),
)

MANIFEST_FILTER_REASONS = {
    "missing_manifest",
    "include_manifest_meta",
    "exclude_manifest_meta",
    "manifest_created_at_missing",
    "manifest_created_before_window",
    "manifest_created_after_window",
    "unverified_manifest",
    "manifest_missing_hash",
    "manifest_uid_include",
    "manifest_uid_exclude",
    "manifest_path_include",
    "manifest_path_exclude",
    "manifest_path_pat_include",
    "manifest_path_pat_exclude",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more CSV files from run_temporal_benchmark.py.",
    )
    parser.add_argument(
        "--input-digests-json",
        help=(
            "Optional path to write SHA256 fingerprints for every --input CSV so audits can pin "
            "the raw temporal metrics that fed this analyzer run."
        ),
    )
    parser.add_argument(
        "--input-digests-csv",
        help=(
            "Optional path to write the same --input fingerprint table in CSV form "
            "(path, resolved path, bytes, modified timestamp, SHA256)."
        ),
    )
    parser.add_argument(
        "--require-input-digest",
        action="append",
        default=[],
        metavar="PATH=SHA256",
        help=(
            "Require one or more --input CSVs to match a specific SHA256 digest. Each entry must use "
            "PATH=SHA256 (or PATH=sha256:HEX / PATH=@/path/to/digest.txt) syntax referencing a file that "
            "was also passed via --input. The analyzer exits immediately if any required CSV is missing "
            "or its hash differs."
        ),
    )
    parser.add_argument(
        "--baseline-method",
        default="per_frame",
        help="Method key to treat as the baseline (default: per_frame).",
    )
    parser.add_argument(
        "--summary-json",
        help="Optional path to write the structured JSON summary.",
    )
    parser.add_argument(
        "--summary-digest",
        help=(
            "Optional path to write a SHA256 fingerprint of the structured JSON summary "
            "so downstream audits can pin the emitted report."
        ),
    )
    parser.add_argument(
        "--require-summary-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the structured JSON summary. "
            "Values can be raw 64-character digests, sha256:<hex> entries, or file paths "
            "containing the digest. The analyzer exits if the recomputed summary hash "
            "does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--analyzer-digest",
        help=(
            "Optional path to write a SHA256 fingerprint of this analyzer script so audits can pin "
            "the exact code that produced the report."
        ),
    )
    parser.add_argument(
        "--require-analyzer-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for this analyzer script. Each value may be a raw "
            "64-character digest (optionally prefixed with sha256:) or a file path that contains the digest. "
            "The analyzer exits if the computed script hash does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--include-aggregate",
        action="store_true",
        help="Include rows where sequence == 'ALL' (default skips them).",
    )
    parser.add_argument(
        "--include-dataset",
        action="append",
        default=[],
        help="Exact dataset names to include (repeatable).",
    )
    parser.add_argument(
        "--exclude-dataset",
        action="append",
        default=[],
        help="Exact dataset names to exclude (repeatable).",
    )
    parser.add_argument(
        "--include-dataset-pattern",
        action="append",
        default=[],
        help="fnmatch-style dataset patterns to include.",
    )
    parser.add_argument(
        "--exclude-dataset-pattern",
        action="append",
        default=[],
        help="fnmatch-style dataset patterns to exclude.",
    )
    parser.add_argument(
        "--require-dataset",
        action="append",
        default=[],
        help=(
            "Fail if any of the listed dataset names are missing after filtering "
            "(repeatable)."
        ),
    )
    parser.add_argument(
        "--require-dataset-method",
        action="append",
        default=[],
        metavar="DATASET:METHOD",
        help=(
            "Fail if the listed dataset/method pairs are missing after filtering "
            "(repeatable, expects DATASET:METHOD syntax)."
        ),
    )
    parser.add_argument(
        "--require-dataset-sequence-method",
        action="append",
        default=[],
        metavar="DATASET:SEQUENCE:METHOD",
        help=(
            "Fail if the listed dataset/sequence/method triples are missing after filtering. "
            "Accepts DATASET:SEQUENCE:METHOD or DATASET/SEQUENCE:METHOD syntax and can be repeated."
        ),
    )
    parser.add_argument(
        "--require-dataset-sequence-run",
        action="append",
        default=[],
        metavar="DATASET:SEQUENCE:RUN_ID",
        help=(
            "Fail if the listed dataset/sequence/run_id triples are missing after filtering. "
            "Accepts DATASET:SEQUENCE:RUN_ID, DATASET/SEQUENCE:RUN_ID, or DATASET/SEQUENCE@RUN_ID syntax and can be repeated."
        ),
    )
    parser.add_argument(
        "--require-dataset-sequence-run-method",
        action="append",
        default=[],
        metavar="DATASET:SEQUENCE:RUN_ID:METHOD",
        help=(
            "Fail if the listed dataset/sequence/run_id/method combinations are missing after filtering. "
            "Accepts DATASET:SEQUENCE:RUN_ID:METHOD, DATASET/SEQUENCE:RUN_ID:METHOD, or DATASET/SEQUENCE@RUN_ID:METHOD syntax and can be repeated."
        ),
    )
    parser.add_argument(
        "--include-sequence",
        action="append",
        default=[],
        help="Exact sequence names to include.",
    )
    parser.add_argument(
        "--exclude-sequence",
        action="append",
        default=[],
        help="Exact sequence names to exclude.",
    )
    parser.add_argument(
        "--include-sequence-pattern",
        action="append",
        default=[],
        help="fnmatch-style sequence patterns to include.",
    )
    parser.add_argument(
        "--exclude-sequence-pattern",
        action="append",
        default=[],
        help="fnmatch-style sequence patterns to exclude.",
    )
    parser.add_argument(
        "--require-dataset-sequence",
        action="append",
        default=[],
        metavar="DATASET:SEQUENCE",
        help=(
            "Fail if the listed dataset/sequence pairs are missing after filtering. "
            "Accepts DATASET:SEQUENCE or DATASET/SEQUENCE syntax and can be repeated."
        ),
    )
    parser.add_argument(
        "--include-run-id",
        action="append",
        default=[],
        help=(
            "Exact run_id values to include; repeat to focus analytics on specific capture manifests."
        ),
    )
    parser.add_argument(
        "--exclude-run-id",
        action="append",
        default=[],
        help="Exact run_id values to exclude from analysis.",
    )
    parser.add_argument(
        "--include-run-id-pattern",
        action="append",
        default=[],
        help="fnmatch-style run_id patterns to include.",
    )
    parser.add_argument(
        "--exclude-run-id-pattern",
        action="append",
        default=[],
        help="fnmatch-style run_id patterns to exclude.",
    )
    parser.add_argument(
        "--require-run-id",
        action="append",
        default=[],
        help=(
            "Fail if any of the listed run_id values are missing after filtering "
            "(repeatable)."
        ),
    )
    parser.add_argument(
        "--require-method",
        action="append",
        default=[],
        metavar="METHOD",
        help=(
            "Fail if any of the listed method names are missing after filtering "
            "(repeatable, applies to non-baseline methods)."
        ),
    )
    parser.add_argument(
        "--include-method",
        action="append",
        default=[],
        help=(
            "Exact method names to include; repeat to constrain analysis to specific novel submissions "
            "(baseline rows are always retained so deltas remain computable)."
        ),
    )
    parser.add_argument(
        "--exclude-method",
        action="append",
        default=[],
        help="Exact method names to exclude (baseline rows remain included to preserve comparisons).",
    )
    parser.add_argument(
        "--include-method-pattern",
        action="append",
        default=[],
        help=(
            "fnmatch-style patterns for method names to include (useful when novel runs follow a "
            "naming convention); baseline rows always survive."
        ),
    )
    parser.add_argument(
        "--exclude-method-pattern",
        action="append",
        default=[],
        help=(
            "fnmatch-style patterns for method names to exclude, allowing auditors to drop "
            "untrusted baselines or experiments without editing the CSV."
        ),
    )
    parser.add_argument(
        "--require-baseline-coverage",
        action="store_true",
        help=(
            "Fail if any dataset/sequence/run grouping is missing the baseline method after filtering, "
            "ensuring every reported delta has a verified baseline reference."
        ),
    )
    parser.add_argument(
        "--require-subset-manifest",
        action="store_true",
        help="Only include rows that carry subset manifest metadata.",
    )
    parser.add_argument(
        "--require-verified-manifest",
        action="store_true",
        help="Only include rows whose subset manifest verification succeeded.",
    )
    parser.add_argument(
        "--require-manifest-hash",
        action="store_true",
        help=(
            "Only include rows whose subset manifest hashed files and re-verified those hashes "
            "(i.e., hash_files=True and verification did not skip hashing)."
        ),
    )
    parser.add_argument(
        "--require-no-filtered-rows",
        action="store_true",
        help=(
            "Fail the run if any row is filtered for any reason, ensuring EC-TSS deltas only rely on "
            "complete, untrimmed capture data."
        ),
    )
    parser.add_argument(
        "--forbid-filtered-reason",
        action="append",
        default=[],
        metavar="REASON",
        help=(
            "Fail if rows are filtered for the given reason code (repeatable). "
            "Use --filtered-row-reason-counts-json/CSV to enumerate the available reasons before enforcing them."
        ),
    )
    parser.add_argument(
        "--include-manifest-uid",
        action="append",
        default=[],
        help="Restrict analysis to rows whose manifest UID matches (repeatable).",
    )
    parser.add_argument(
        "--exclude-manifest-uid",
        action="append",
        default=[],
        help="Exclude rows whose manifest UID matches (repeatable).",
    )
    parser.add_argument(
        "--include-manifest-path",
        action="append",
        default=[],
        help="Restrict analysis to rows whose manifest path matches exactly.",
    )
    parser.add_argument(
        "--exclude-manifest-path",
        action="append",
        default=[],
        help="Exclude rows whose manifest path matches exactly.",
    )
    parser.add_argument(
        "--include-manifest-path-pattern",
        action="append",
        default=[],
        help="fnmatch-style patterns for manifest paths to include.",
    )
    parser.add_argument(
        "--exclude-manifest-path-pattern",
        action="append",
        default=[],
        help="fnmatch-style patterns for manifest paths to exclude.",
    )
    parser.add_argument(
        "--include-manifest-meta",
        action="append",
        default=[],
        metavar="FIELD=PATTERN",
        help=(
            "Require manifest metadata fields (e.g., hostname, tool, git_commit) to match the given "
            "fnmatch pattern; repeat for multiple constraints."
        ),
    )
    parser.add_argument(
        "--exclude-manifest-meta",
        action="append",
        default=[],
        metavar="FIELD=PATTERN",
        help=(
            "Exclude rows whose manifest metadata fields match the given fnmatch pattern; repeat for multiple constraints."
        ),
    )
    parser.add_argument(
        "--dataset-report",
        action="store_true",
        help="Print a per-dataset table of average deltas vs the baseline.",
    )
    parser.add_argument(
        "--aggregate-summary-json",
        help="Optional path to write just the per-method aggregate JSON.",
    )
    parser.add_argument(
        "--aggregate-summary-csv",
        help="Optional CSV path to write the per-method aggregate table (one row per method).",
    )
    parser.add_argument(
        "--tail-alerts-json",
        help=(
            "Optional path to write sequences whose tail flicker metrics (FCD/HFTE p95 or burst ratios) "
            "exceed the supplied thresholds."
        ),
    )
    parser.add_argument(
        "--tail-alert-fcd-threshold",
        type=float,
        default=0.01,
        help=(
            "Absolute FCD_p95 delta (method - baseline) that triggers a tail alert (default: 0.01). "
            "Set <= 0 to disable this guard."
        ),
    )
    parser.add_argument(
        "--tail-alert-hfte-threshold",
        type=float,
        default=0.01,
        help=(
            "Absolute HFTE_p95 delta (method - baseline) that triggers a tail alert (default: 0.01). "
            "Set <= 0 to disable this guard."
        ),
    )
    parser.add_argument(
        "--tail-alert-edgefcd-threshold",
        type=float,
        default=0.0,
        help=(
            "Absolute EdgeFCD_p95 delta (method - baseline) that triggers a tail alert (default: 0, disabled). "
            "Set > 0 to turn on edge-weighted FCD monitoring."
        ),
    )
    parser.add_argument(
        "--tail-alert-edgehfte-threshold",
        type=float,
        default=0.0,
        help=(
            "Absolute EdgeHFTE_p95 delta (method - baseline) that triggers a tail alert (default: 0, disabled). "
            "Set > 0 to turn on edge-weighted HFTE monitoring."
        ),
    )
    parser.add_argument(
        "--tail-alert-occlfcd-threshold",
        type=float,
        default=0.0,
        help=(
            "Absolute OcclFCD_p95 delta (method - baseline) that triggers a tail alert (default: 0, disabled). "
            "Set > 0 to guard flow-occlusion L1 spikes."
        ),
    )
    parser.add_argument(
        "--tail-alert-occlhfte-threshold",
        type=float,
        default=0.0,
        help=(
            "Absolute OcclHFTE_p95 delta (method - baseline) that triggers a tail alert (default: 0, disabled). "
            "Set > 0 to guard occlusion-weighted HFTE spikes."
        ),
    )
    parser.add_argument(
        "--tail-alert-burst-threshold",
        type=float,
        default=1.25,
        help=(
            "Burst ratio threshold that triggers a tail alert when either FCD or HFTE burst ratios "
            "exceed it (default: 1.25). Set <= 0 to disable burst alerts."
        ),
    )
    parser.add_argument(
        "--dataset-summary-json",
        help="Optional path to write just the per-dataset aggregate JSON.",
    )
    parser.add_argument(
        "--dataset-summary-csv",
        help=(
            "Optional CSV path to write the per-dataset aggregate table (one row per "
            "dataset/method combination)."
        ),
    )
    parser.add_argument(
        "--sequence-summary-json",
        help=(
            "Optional path to write the per-sequence aggregate JSON "
            "(dataset/sequence/method combinations)."
        ),
    )
    parser.add_argument(
        "--sequence-summary-csv",
        help=(
            "Optional CSV path to write the per-sequence aggregate table "
            "(one row per dataset/sequence/method combination)."
        ),
    )
    parser.add_argument(
        "--run-summary-json",
        help=(
            "Optional path to write the per-run aggregate JSON (covers runs even when manifest metadata"
            " is unavailable)."
        ),
    )
    parser.add_argument(
        "--run-summary-csv",
        help=(
            "Optional CSV path to write the per-run aggregate table (one row per run/method combination,"
            " including runs without manifest metadata)."
        ),
    )
    parser.add_argument(
        "--coverage-ledger-json",
        help=(
            "Optional path to write a dataset/sequence/run coverage ledger after filtering "
            "so auditors can prove which capture shards survived."
        ),
    )
    parser.add_argument(
        "--coverage-ledger-csv",
        help=(
            "Optional CSV path to archive the dataset/sequence/run coverage ledger for spreadsheet review."
        ),
    )
    parser.add_argument(
        "--coverage-ledger-digest",
        help=(
            "Optional path to write a SHA256 digest of the dataset/sequence/run coverage ledger "
            "so pipelines can pin a tamper-evident fingerprint."
        ),
    )
    parser.add_argument(
        "--require-coverage-ledger-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the coverage ledger. Each value may be a "
            "raw 64-character hex digest or a path to a file containing the digest. The analyzer "
            "exits with status 1 if the computed ledger hash does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--provenance-digest",
        help=(
            "Optional path to write a single SHA256 fingerprint that combines the filtered-row, "
            "manifest gap, and coverage ledger digests into one tamper-evident bundle."
        ),
    )
    parser.add_argument(
        "--require-provenance-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the combined provenance bundle. Values may be "
            "a raw 64-character digest or a path to a file containing it. The analyzer exits with "
            "status 1 if the recomputed bundle hash does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--provenance-attestation-json",
        help=(
            "Optional path to write a structured attestation that records the analyzer's digest snapshot, "
            "row counts, and all coverage guard requirements in one reproducible JSON payload."
        ),
    )
    parser.add_argument(
        "--provenance-attestation-digest",
        help=(
            "Optional path to write a SHA256 fingerprint of the provenance attestation JSON so auditors "
            "can pin the bundle without storing the full payload in every system-of-record."
        ),
    )
    parser.add_argument(
        "--require-provenance-attestation-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the provenance attestation JSON. Each entry may "
            "be a raw 64-character digest (optionally prefixed with sha256:) or a path to a file "
            "containing the digest. The analyzer exits with status 1 if the new attestation fingerprint "
            "does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--missing-baselines-json",
        help=(
            "Optional path to write the dataset/sequence/run groups missing baseline coverage after filtering."
        ),
    )
    parser.add_argument(
        "--missing-baselines-csv",
        help=(
            "Optional CSV path to archive dataset/sequence/run groups missing baseline coverage "
            "after filtering."
        ),
    )
    parser.add_argument(
        "--sequence-provenance-json",
        help=(
            "Optional path to write per-sequence provenance records after filtering "
            "(includes baseline/method deltas plus subset manifest metadata when available)."
        ),
    )
    parser.add_argument(
        "--sequence-provenance-csv",
        help=(
            "Optional CSV path to write per-sequence provenance rows (one entry per baseline/method "
            "combination plus flattened manifest metadata)."
        ),
    )
    parser.add_argument(
        "--method-provenance-json",
        help=(
            "Optional path to write per-method provenance records after filtering "
            "(lists every dataset/sequence/run contributing to each method along with manifest metadata)."
        ),
    )
    parser.add_argument(
        "--method-provenance-csv",
        help=(
            "Optional CSV path to write per-method provenance rows (one entry per dataset/sequence/run "
            "with flattened manifest metadata and baseline context)."
        ),
    )
    parser.add_argument(
        "--manifest-report",
        action="store_true",
        help="Print a per-manifest table of deltas vs the baseline (requires manifest metadata).",
    )
    parser.add_argument(
        "--manifest-summary-json",
        help="Optional path to write the manifest-level aggregate JSON.",
    )
    parser.add_argument(
        "--manifest-report-csv",
        help=(
            "Optional CSV path to write the per-manifest aggregate table (one row per run/method "
            "plus flattened manifest metadata)."
        ),
    )
    parser.add_argument(
        "--manifest-provenance-json",
        help=(
            "Optional path to write manifest provenance records for every run that survived filtering "
            "(includes manifest metadata, contributing sequences, and per-method deltas)."
        ),
    )
    parser.add_argument(
        "--manifest-coverage-json",
        help=(
            "Optional path to write manifest coverage details for each filtered run "
            "(records dataset/sequence pairs plus whether manifest metadata, verification, and hash checks exist)."
        ),
    )
    parser.add_argument(
        "--manifest-coverage-csv",
        help=(
            "Optional CSV path to write manifest coverage rows (one entry per filtered run "
            "plus flattened manifest metadata and dataset/sequence coverage)."
        ),
    )
    parser.add_argument(
        "--manifest-sequence-overlaps-json",
        help=(
            "Optional path to write dataset/sequence overlap detections across filtered manifests "
            "(records which runs share the same footage)."
        ),
    )
    parser.add_argument(
        "--manifest-sequence-overlaps-csv",
        help=(
            "Optional CSV path to write dataset/sequence overlap detections for spreadsheet review."
        ),
    )
    parser.add_argument(
        "--manifest-gap-json",
        help=(
            "Optional path to write manifest requirement gap detections "
            "(lists identifiers filtered for missing manifest metadata, verification, or hash coverage)."
        ),
    )
    parser.add_argument(
        "--manifest-gap-csv",
        help=(
            "Optional CSV path to write manifest requirement gaps for spreadsheet review "
            "(includes identifiers and the manifest-specific reasons they were dropped)."
        ),
    )
    parser.add_argument(
        "--manifest-gap-reason-counts-json",
        help=(
            "Optional JSON path to write aggregated manifest requirement gaps per reason "
            "(reason + row/identifier counts)."
        ),
    )
    parser.add_argument(
        "--manifest-gap-reason-counts-csv",
        help=(
            "Optional CSV path to write aggregated manifest requirement gap counts for spreadsheet review."
        ),
    )
    parser.add_argument(
        "--manifest-gap-digest",
        help=(
            "Optional path to write a SHA256 digest of the manifest gap report "
            "so provenance audits can pin a tamper-evident fingerprint."
        ),
    )
    parser.add_argument(
        "--require-manifest-gap-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the manifest gap report. Each value may be a "
            "raw 64-character hex digest or a file path containing the digest. The analyzer exits with "
            "status 1 if the recomputed hash does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--forbid-manifest-gap-reason",
        action="append",
        default=[],
        metavar="REASON",
        help=(
            "Fail if rows are rejected for the given manifest gap reason code (repeatable). "
            "Use --manifest-gap-reason-counts-json/CSV to inspect the available reasons before enforcing them."
        ),
    )
    parser.add_argument(
        "--require-manifest-gap-free",
        action="store_true",
        help=(
            "Fail if any rows were rejected for manifest-specific reasons, ensuring manifests and "
            "their verification metadata are intact before reporting EC-TSS deltas."
        ),
    )
    parser.add_argument(
        "--require-manifest-metadata",
        action="store_true",
        help=(
            "Fail if any run lacks subset manifest metadata so every reported capture shard carries "
            "a corresponding manifest."
        ),
    )
    parser.add_argument(
        "--require-verified-manifests",
        action="store_true",
        help=(
            "Fail if any run's subset manifest is unverified, ensuring all reported captures carry "
            "a verification record."
        ),
    )
    parser.add_argument(
        "--require-manifest-hash-checks",
        action="store_true",
        help=(
            "Fail if any run's subset manifest skips hash coverage, guaranteeing every capture shard "
            "has tamper-evident hash verification."
        ),
    )
    parser.add_argument(
        "--filtered-rows-json",
        help=(
            "Optional JSON path for a filter audit log listing every excluded row and the reason it "
            "was dropped (includes manifest metadata when available)."
        ),
    )
    parser.add_argument(
        "--filtered-rows-csv",
        help=(
            "Optional CSV path for the filter audit log so spreadsheet reviews can inspect every "
            "rejected row plus its manifest metadata."
        ),
    )
    parser.add_argument(
        "--filtered-rows-digest",
        help=(
            "Optional path to write a SHA256 digest of the filtered-row audit log "
            "so provenance reviews can prove the log stayed tamper-free."
        ),
    )
    parser.add_argument(
        "--require-filtered-rows-digest",
        action="append",
        default=[],
        metavar="SHA256_OR_PATH",
        help=(
            "One or more expected SHA256 fingerprints for the filtered-row audit log. Each value may be a "
            "raw 64-character hex digest or a path to a file containing the digest. The analyzer exits with "
            "status 1 if the recomputed hash does not match any expected entry."
        ),
    )
    parser.add_argument(
        "--filtered-row-reason-counts-json",
        help=(
            "Optional JSON path for aggregated filter counts so auditors can track how many rows each "
            "provenance gate removed."
        ),
    )
    parser.add_argument(
        "--filtered-row-reason-counts-csv",
        help=(
            "Optional CSV path for the aggregated filter counts (reason + row and identifier totals)."
        ),
    )
    parser.add_argument(
        "--require-unique-manifest-sequences",
        action="store_true",
        help=(
            "Fail if multiple filtered-in manifests reference the same dataset/sequence pair, ensuring "
            "each webcam shard is only counted once in the final EC-TSS deltas."
        ),
    )
    parser.add_argument(
        "--manifest-report-field",
        action="append",
        default=[],
        dest="manifest_report_fields",
        metavar="FIELD[:WIDTH]",
        help=(
            "Extra manifest metadata field to display in the manifest table; "
            "optionally specify a column width (default 20) via FIELD:WIDTH."
        ),
    )
    parser.add_argument(
        "--manifest-created-after",
        help=(
            "Only include rows whose subset manifest created_at timestamp is on/after this ISO 8601 value "
            "(timezone-naive values default to UTC)."
        ),
    )
    parser.add_argument(
        "--manifest-created-before",
        help=(
            "Only include rows whose subset manifest created_at timestamp is on/before this ISO 8601 value "
            "(timezone-naive values default to UTC)."
        ),
    )
    args = parser.parse_args()
    args.include_manifest_meta = _parse_manifest_meta_filters(
        parser, args.include_manifest_meta, "--include-manifest-meta"
    )
    args.exclude_manifest_meta = _parse_manifest_meta_filters(
        parser, args.exclude_manifest_meta, "--exclude-manifest-meta"
    )
    args.manifest_report_fields = _parse_manifest_report_fields(
        parser, args.manifest_report_fields
    )
    args.manifest_created_after = _parse_manifest_created_boundary(
        parser, args.manifest_created_after, "--manifest-created-after"
    )
    args.manifest_created_before = _parse_manifest_created_boundary(
        parser, args.manifest_created_before, "--manifest-created-before"
    )
    args.require_dataset_sequence = _parse_dataset_sequence_requirements(
        parser, args.require_dataset_sequence
    )
    args.require_dataset_method = _parse_dataset_method_requirements(
        parser, args.require_dataset_method
    )
    args.require_dataset_sequence_method = _parse_dataset_sequence_method_requirements(
        parser, args.require_dataset_sequence_method
    )
    args.require_dataset_sequence_run = _parse_dataset_sequence_run_requirements(
        parser, args.require_dataset_sequence_run
    )
    args.require_dataset_sequence_run_method = (
        _parse_dataset_sequence_run_method_requirements(
            parser, args.require_dataset_sequence_run_method
        )
    )
    args.require_input_digest_map = _parse_input_digest_requirements(
        parser, args.require_input_digest
    )
    args.require_coverage_ledger_digest = _parse_coverage_ledger_digest_requirements(
        parser, args.require_coverage_ledger_digest
    )
    args.require_manifest_gap_digest = _parse_manifest_gap_digest_requirements(
        parser, args.require_manifest_gap_digest
    )
    args.require_filtered_rows_digest = _parse_filtered_row_digest_requirements(
        parser, args.require_filtered_rows_digest
    )
    args.require_provenance_digest = _parse_provenance_digest_requirements(
        parser, args.require_provenance_digest
    )
    args.require_summary_digest = _parse_summary_digest_requirements(
        parser, args.require_summary_digest
    )
    args.require_analyzer_digest = _parse_analyzer_digest_requirements(
        parser, args.require_analyzer_digest
    )
    args.require_provenance_attestation_digest = _parse_provenance_attestation_digest_requirements(
        parser, args.require_provenance_attestation_digest
    )
    return args


def load_rows(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row: Dict[str, object] = dict(raw_row)
            for field in NUMERIC_FLOAT_FIELDS:
                val = row.get(field, "")
                row[field] = float(val) if val not in ("", None) else None
            for field in NUMERIC_INT_FIELDS:
                val = row.get(field, "")
                row[field] = int(val) if val not in ("", None) else None
            rows.append(row)
    return rows


def _parse_bool(value: object) -> Optional[bool]:
    if value in ("", None):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    value_str = str(value).strip().lower()
    if value_str in {"true", "1", "yes"}:
        return True
    if value_str in {"false", "0", "no"}:
        return False
    return None


def extract_subset_manifest(row: Dict[str, object]) -> Optional[Dict[str, object]]:
    manifest: Dict[str, object] = {}
    for csv_field, target_key, kind in SUBSET_MANIFEST_FIELD_SPECS:
        if csv_field not in row:
            continue
        raw_value = row[csv_field]
        if raw_value in ("", None):
            continue
        converted: object
        if kind == "int":
            try:
                converted = int(raw_value)
            except (TypeError, ValueError):
                continue
        elif kind == "bool":
            parsed = _parse_bool(raw_value)
            if parsed is None:
                continue
            converted = parsed
        else:
            converted = str(raw_value)
        manifest[target_key] = converted
    return manifest or None


def matches_patterns(value: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch(value, pattern) for pattern in patterns)


def _parse_manifest_meta_filters(
    parser: argparse.ArgumentParser,
    raw_filters: Sequence[str],
    option: str,
) -> List[Tuple[str, str]]:
    filters: List[Tuple[str, str]] = []
    for raw in raw_filters:
        if "=" not in raw:
            parser.error(f"{option} values must use FIELD=PATTERN format (got: {raw!r})")
        field, pattern = raw.split("=", 1)
        field = field.strip()
        pattern = pattern.strip()
        if not field or not pattern:
            parser.error(
                f"{option} values must include both field and pattern (got: {raw!r})"
            )
        filters.append((field, pattern))
    return filters


def _parse_manifest_report_fields(
    parser: argparse.ArgumentParser,
    raw_fields: Sequence[str],
) -> List[Tuple[str, int]]:
    parsed_fields: List[Tuple[str, int]] = []
    for raw in raw_fields:
        if not raw:
            parser.error("--manifest-report-field entries cannot be empty.")
        if ":" in raw:
            field, width_str = raw.split(":", 1)
            field = field.strip()
            width_str = width_str.strip()
            if not field or not width_str:
                parser.error(
                    "--manifest-report-field entries must follow FIELD[:WIDTH] format."
                )
            try:
                width = int(width_str)
            except ValueError:
                parser.error(
                    f"--manifest-report-field width must be an integer (got {width_str!r})."
                )
        else:
            field = raw.strip()
            width = 20
        if width <= 0:
            parser.error("--manifest-report-field width must be positive.")
        parsed_fields.append((field, width))
    return parsed_fields


def _parse_iso8601_datetime(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_manifest_created_boundary(
    parser: argparse.ArgumentParser,
    raw_value: Optional[str],
    option: str,
) -> Optional[datetime]:
    if raw_value in (None, ""):
        return None
    try:
        return _parse_iso8601_datetime(raw_value)
    except ValueError as exc:
        parser.error(f"{option} must be a valid ISO 8601 timestamp (got {raw_value!r}): {exc}")
    return None


def _parse_dataset_sequence_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[Tuple[str, str]]:
    if not specs:
        return []
    requirements: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error("--require-dataset-sequence entries must be non-empty.")
        if ":" in value:
            dataset, sequence = value.split(":", 1)
        elif "/" in value:
            dataset, sequence = value.rsplit("/", 1)
        else:
            parser.error(
                "--require-dataset-sequence expects DATASET:SEQUENCE or DATASET/SEQUENCE entries; "
                f"got {value!r}"
            )
        dataset = dataset.strip()
        sequence = sequence.strip()
        if not dataset or not sequence:
            parser.error(
                "--require-dataset-sequence entries must include both dataset and sequence "
                f"(got {value!r})."
            )
        key = (dataset, sequence)
        if key in seen:
            continue
        seen.add(key)
        requirements.append(key)
    return requirements


def _parse_dataset_method_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[Tuple[str, str]]:
    if not specs:
        return []
    requirements: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error("--require-dataset-method entries must be non-empty.")
        if "::" in value:
            dataset, method = value.split("::", 1)
        elif ":" in value:
            dataset, method = value.split(":", 1)
        else:
            parser.error(
                "--require-dataset-method expects DATASET:METHOD entries "
                f"(got {value!r})."
            )
        dataset = dataset.strip()
        method = method.strip()
        if not dataset or not method:
            parser.error(
                "--require-dataset-method entries must include both dataset and method "
                f"(got {value!r})."
            )
        key = (dataset, method)
        if key in seen:
            continue
        seen.add(key)
        requirements.append(key)
    return requirements


def _parse_dataset_sequence_method_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[Tuple[str, str, str]]:
    if not specs:
        return []
    requirements: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str, str]] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error(
                "--require-dataset-sequence-method entries must be non-empty."
            )
        if "::" in value:
            ds_sequence_part, method = value.split("::", 1)
        elif ":" in value:
            ds_sequence_part, method = value.rsplit(":", 1)
        else:
            parser.error(
                "--require-dataset-sequence-method expects DATASET:SEQUENCE:METHOD "
                f"(or DATASET/SEQUENCE:METHOD) entries; got {value!r}."
            )
        ds_sequence_part = ds_sequence_part.strip()
        method = method.strip()
        if not ds_sequence_part or not method:
            parser.error(
                "--require-dataset-sequence-method entries must include dataset, sequence, "
                f"and method names (got {value!r})."
            )
        if ":" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.split(":", 1)
        elif "/" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.rsplit("/", 1)
        else:
            parser.error(
                "--require-dataset-sequence-method expects DATASET:SEQUENCE:METHOD "
                f"(or DATASET/SEQUENCE:METHOD) entries; got {value!r}."
            )
        dataset = dataset.strip()
        sequence = sequence.strip()
        if not dataset or not sequence:
            parser.error(
                "--require-dataset-sequence-method entries must include dataset, sequence, "
                f"and method names (got {value!r})."
            )
        key = (dataset, sequence, method)
        if key in seen:
            continue
        seen.add(key)
        requirements.append(key)
    return requirements


def _parse_dataset_sequence_run_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[Tuple[str, str, str]]:
    if not specs:
        return []
    requirements: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str, str]] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error("--require-dataset-sequence-run entries must be non-empty.")
        if "::" in value:
            ds_sequence_part, run_id = value.split("::", 1)
        elif "@" in value:
            ds_sequence_part, run_id = value.rsplit("@", 1)
        elif ":" in value:
            ds_sequence_part, run_id = value.rsplit(":", 1)
        else:
            parser.error(
                "--require-dataset-sequence-run expects DATASET:SEQUENCE:RUN_ID "
                "(or DATASET/SEQUENCE:RUN_ID / DATASET/SEQUENCE@RUN_ID) entries; got "
                f"{value!r}."
            )
        ds_sequence_part = ds_sequence_part.strip()
        run_id = run_id.strip()
        if not ds_sequence_part or not run_id:
            parser.error(
                "--require-dataset-sequence-run entries must include dataset, sequence, "
                f"and run identifiers (got {value!r})."
            )
        if ":" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.split(":", 1)
        elif "/" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.rsplit("/", 1)
        else:
            parser.error(
                "--require-dataset-sequence-run expects DATASET:SEQUENCE:RUN_ID "
                "(or DATASET/SEQUENCE:RUN_ID / DATASET/SEQUENCE@RUN_ID) entries; got "
                f"{value!r}."
            )
        dataset = dataset.strip()
        sequence = sequence.strip()
        if not dataset or not sequence:
            parser.error(
                "--require-dataset-sequence-run entries must include dataset, sequence, "
                f"and run identifiers (got {value!r})."
            )
        key = (dataset, sequence, run_id)
        if key in seen:
            continue
        seen.add(key)
        requirements.append(key)
    return requirements


def _parse_dataset_sequence_run_method_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[Tuple[str, str, str, str]]:
    if not specs:
        return []
    requirements: List[Tuple[str, str, str, str]] = []
    seen: set[Tuple[str, str, str, str]] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error(
                "--require-dataset-sequence-run-method entries must be non-empty."
            )
        if "::" in value:
            ds_sequence_run_part, method = value.split("::", 1)
        elif ":" in value:
            ds_sequence_run_part, method = value.rsplit(":", 1)
        else:
            parser.error(
                "--require-dataset-sequence-run-method expects DATASET:SEQUENCE:RUN_ID:METHOD "
                "(or DATASET/SEQUENCE:RUN_ID:METHOD / DATASET/SEQUENCE@RUN_ID:METHOD) entries; "
                f"got {value!r}."
            )
        ds_sequence_run_part = ds_sequence_run_part.strip()
        method = method.strip()
        if not ds_sequence_run_part or not method:
            parser.error(
                "--require-dataset-sequence-run-method entries must include dataset, sequence, "
                f"run identifiers, and method names (got {value!r})."
            )
        if "::" in ds_sequence_run_part:
            ds_sequence_part, run_id = ds_sequence_run_part.split("::", 1)
        elif "@" in ds_sequence_run_part:
            ds_sequence_part, run_id = ds_sequence_run_part.rsplit("@", 1)
        elif ":" in ds_sequence_run_part:
            ds_sequence_part, run_id = ds_sequence_run_part.rsplit(":", 1)
        else:
            parser.error(
                "--require-dataset-sequence-run-method expects DATASET:SEQUENCE:RUN_ID:METHOD "
                "(or DATASET/SEQUENCE:RUN_ID:METHOD / DATASET/SEQUENCE@RUN_ID:METHOD) entries; "
                f"got {value!r}."
            )
        ds_sequence_part = ds_sequence_part.strip()
        run_id = run_id.strip()
        if not ds_sequence_part or not run_id:
            parser.error(
                "--require-dataset-sequence-run-method entries must include dataset, sequence, "
                f"run identifiers, and method names (got {value!r})."
            )
        if ":" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.split(":", 1)
        elif "/" in ds_sequence_part:
            dataset, sequence = ds_sequence_part.rsplit("/", 1)
        else:
            parser.error(
                "--require-dataset-sequence-run-method expects DATASET:SEQUENCE:RUN_ID:METHOD "
                "(or DATASET/SEQUENCE:RUN_ID:METHOD / DATASET/SEQUENCE@RUN_ID:METHOD) entries; "
                f"got {value!r}."
            )
        dataset = dataset.strip()
        sequence = sequence.strip()
        if not dataset or not sequence:
            parser.error(
                "--require-dataset-sequence-run-method entries must include dataset, sequence, "
                f"run identifiers, and method names (got {value!r})."
            )
        key = (dataset, sequence, run_id, method)
        if key in seen:
            continue
        seen.add(key)
        requirements.append(key)
    return requirements


def _parse_input_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> Dict[str, str]:
    if not specs:
        return {}
    requirements: Dict[str, str] = {}
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value or "=" not in value:
            parser.error(
                "--require-input-digest entries must use PATH=SHA256 syntax "
                "(optionally PATH=sha256:HEX or PATH=@/path/to/digest.txt)."
            )
        path_part, digest_part = value.split("=", 1)
        path_text = path_part.strip()
        digest_spec = digest_part.strip()
        if not path_text or not digest_spec:
            parser.error(
                "--require-input-digest entries must provide both a CSV path and the expected digest."
            )
        if digest_spec.startswith("@"):
            digest_path = Path(digest_spec[1:].strip())
            if not digest_path.exists():
                parser.error(
                    f"--require-input-digest could not read digest file {digest_path}."
                )
            try:
                digest_spec = digest_path.read_text().strip()
            except OSError as exc:
                parser.error(
                    f"--require-input-digest failed to read {digest_path}: {exc}"
                )
        if digest_spec.lower().startswith("sha256:"):
            digest_spec = digest_spec.split(":", 1)[1].strip()
        if len(digest_spec) != 64 or any(ch not in string.hexdigits for ch in digest_spec):
            parser.error(
                "--require-input-digest expects SHA256 fingerprints (64 hex chars, optional sha256: prefix "
                f"or @/path reference); got {raw_value!r}."
            )
        normalized_path = str(Path(path_text).resolve())
        normalized_digest = digest_spec.lower()
        existing = requirements.get(normalized_path)
        if existing and existing != normalized_digest:
            parser.error(
                f"--require-input-digest specified conflicting digests for {normalized_path}."
            )
        requirements[normalized_path] = normalized_digest
    return requirements


def _parse_digest_requirements(
    parser: argparse.ArgumentParser,
    specs: Optional[Sequence[str]],
    *,
    flag_name: str,
) -> List[str]:
    if not specs:
        return []
    requirements: List[str] = []
    seen: set[str] = set()
    for raw_value in specs:
        value = (raw_value or "").strip()
        if not value:
            parser.error(
                f"{flag_name} entries must be non-empty hexadecimal digests or file paths."
            )
        candidate_path = Path(value)
        if candidate_path.exists():
            try:
                value = candidate_path.read_text().strip()
            except OSError as exc:
                parser.error(
                    f"{flag_name} could not read {candidate_path}: {exc}"
                )
        if value.lower().startswith("sha256:"):
            value = value.split(":", 1)[1].strip()
        if len(value) != 64 or any(ch not in string.hexdigits for ch in value):
            parser.error(
                f"{flag_name} entries must be 64 hexadecimal characters (optionally prefixed with sha256:) "
                f"or point to files containing the digest (got {raw_value!r})."
            )
        normalized = value.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        requirements.append(normalized)
    return requirements


def _parse_coverage_ledger_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-coverage-ledger-digest"
    )


def _parse_manifest_gap_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-manifest-gap-digest"
    )


def _parse_filtered_row_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-filtered-rows-digest"
    )


def _parse_analyzer_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-analyzer-digest"
    )


def _parse_provenance_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-provenance-digest"
    )


def _parse_summary_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-summary-digest"
    )


def _parse_provenance_attestation_digest_requirements(
    parser: argparse.ArgumentParser, specs: Optional[Sequence[str]]
) -> List[str]:
    return _parse_digest_requirements(
        parser, specs, flag_name="--require-provenance-attestation-digest"
    )


def _try_parse_manifest_created_at(value: Optional[str]) -> Optional[datetime]:
    if value in (None, ""):
        return None
    try:
        return _parse_iso8601_datetime(value)
    except ValueError:
        return None


def manifest_meta_matches_all(manifest: Dict[str, object], filters: Sequence[Tuple[str, str]]) -> bool:
    for field, pattern in filters:
        value = manifest.get(field)
        if value is None or not fnmatch(str(value), pattern):
            return False
    return True


def manifest_meta_matches_any(manifest: Dict[str, object], filters: Sequence[Tuple[str, str]]) -> bool:
    for field, pattern in filters:
        value = manifest.get(field)
        if value is not None and fnmatch(str(value), pattern):
            return True
    return False


def _flatten_manifest_info(manifest: Dict[str, object]) -> Dict[str, object]:
    """Flatten manifest metadata so it can be emitted in CSV form."""
    flat: Dict[str, object] = {}
    for key, value in manifest.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f"{key}.{sub_key}"] = sub_value
        else:
            flat[key] = value
    return flat


def _compute_summary_sha256(summary: Dict[str, object]) -> str:
    """Compute a deterministic SHA256 hash of the structured summary."""
    payload = dict(summary)
    payload.pop("summary_sha256", None)
    serialized = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sorted_unique_strings(values: Optional[Sequence[object]]) -> List[str]:
    if not values:
        return []
    seen: set[str] = set()
    normalized: List[str] = []
    for value in values:
        if value in (None, ""):
            continue
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return sorted(normalized)


def _serialize_tuple_requirements(
    requirements: Optional[Sequence[Sequence[object]]],
) -> List[str]:
    if not requirements:
        return []
    seen: set[str] = set()
    results: List[str] = []
    for requirement in requirements:
        if not requirement:
            continue
        parts: List[str] = []
        skip = False
        for part in requirement:
            if part in (None, ""):
                skip = True
                break
            text = str(part).strip()
            if not text:
                skip = True
                break
            parts.append(text)
        if skip or not parts:
            continue
        key = ":".join(parts)
        if key in seen:
            continue
        seen.add(key)
        results.append(key)
    return sorted(results)


def _build_provenance_attestation(
    summary: Dict[str, object], args: argparse.Namespace
) -> Dict[str, object]:
    digest_snapshot = {
        "analyzer_sha256": summary.get("analyzer_sha256"),
        "summary_sha256": summary.get("summary_sha256"),
        "filtered_row_sha256": summary.get("filtered_row_sha256"),
        "manifest_gap_sha256": summary.get("manifest_gap_sha256"),
        "coverage_ledger_sha256": summary.get("coverage_ledger_sha256"),
        "provenance_bundle_sha256": summary.get("provenance_bundle_sha256"),
    }
    guard_requirements = {
        "require_no_filtered_rows": bool(args.require_no_filtered_rows),
        "forbid_filtered_reason": _sorted_unique_strings(args.forbid_filtered_reason),
        "require_manifest_gap_free": bool(args.require_manifest_gap_free),
        "forbid_manifest_gap_reason": _sorted_unique_strings(args.forbid_manifest_gap_reason),
        "require_manifest_metadata": bool(args.require_manifest_metadata),
        "require_verified_manifests": bool(args.require_verified_manifests),
        "require_manifest_hash_checks": bool(args.require_manifest_hash_checks),
        "require_subset_manifest": bool(args.require_subset_manifest),
        "require_verified_manifest": bool(args.require_verified_manifest),
        "require_manifest_hash": bool(args.require_manifest_hash),
        "require_baseline_coverage": bool(args.require_baseline_coverage),
        "require_unique_manifest_sequences": bool(args.require_unique_manifest_sequences),
        "require_run_id": _sorted_unique_strings(args.require_run_id),
        "require_dataset": _sorted_unique_strings(args.require_dataset),
        "require_method": _sorted_unique_strings(args.require_method),
        "require_dataset_method": _serialize_tuple_requirements(args.require_dataset_method),
        "require_dataset_sequence": _serialize_tuple_requirements(args.require_dataset_sequence),
        "require_dataset_sequence_method": _serialize_tuple_requirements(
            args.require_dataset_sequence_method
        ),
        "require_dataset_sequence_run": _serialize_tuple_requirements(
            args.require_dataset_sequence_run
        ),
        "require_dataset_sequence_run_method": _serialize_tuple_requirements(
            args.require_dataset_sequence_run_method
        ),
        "require_input_digest": [
            f"{path}={digest}"
            for path, digest in sorted((args.require_input_digest_map or {}).items())
        ],
        "require_filtered_rows_digest": _sorted_unique_strings(args.require_filtered_rows_digest),
        "require_manifest_gap_digest": _sorted_unique_strings(args.require_manifest_gap_digest),
        "require_coverage_ledger_digest": _sorted_unique_strings(
            args.require_coverage_ledger_digest
        ),
        "require_analyzer_digest": _sorted_unique_strings(args.require_analyzer_digest),
        "require_provenance_digest": _sorted_unique_strings(args.require_provenance_digest),
        "require_summary_digest": _sorted_unique_strings(args.require_summary_digest),
        "require_provenance_attestation_digest": _sorted_unique_strings(
            args.require_provenance_attestation_digest
        ),
    }
    artifact_exports = {
        "summary_json": bool(args.summary_json),
        "summary_digest": bool(args.summary_digest),
        "input_digests_json": bool(args.input_digests_json),
        "input_digests_csv": bool(args.input_digests_csv),
        "filtered_rows_json": bool(args.filtered_rows_json),
        "filtered_rows_csv": bool(args.filtered_rows_csv),
        "filtered_rows_digest": bool(args.filtered_rows_digest),
        "manifest_gap_json": bool(args.manifest_gap_json),
        "manifest_gap_csv": bool(args.manifest_gap_csv),
        "manifest_gap_reason_counts_json": bool(args.manifest_gap_reason_counts_json),
        "manifest_gap_reason_counts_csv": bool(args.manifest_gap_reason_counts_csv),
        "manifest_gap_digest": bool(args.manifest_gap_digest),
        "coverage_ledger_json": bool(args.coverage_ledger_json),
        "coverage_ledger_csv": bool(args.coverage_ledger_csv),
        "coverage_ledger_digest": bool(args.coverage_ledger_digest),
        "analyzer_digest": bool(args.analyzer_digest),
        "provenance_digest": bool(args.provenance_digest),
        "provenance_attestation_json": bool(args.provenance_attestation_json),
        "provenance_attestation_digest": bool(args.provenance_attestation_digest),
    }
    attestation = {
        "inputs": summary.get("inputs") or [],
        "input_fingerprints": summary.get("input_fingerprints") or [],
        "baseline_method": summary.get("baseline_method"),
        "row_counts": {
            "filtered": summary.get("filtered_row_count"),
            "total": summary.get("total_row_count"),
        },
        "sequence_count": len(summary.get("sequence_summaries") or []),
        "coverage_ledger_entry_count": len(summary.get("coverage_ledger") or []),
        "manifest_gap_record_count": len(summary.get("manifest_gap_records") or []),
        "analyzer": {
            "path": summary.get("analyzer_source_path"),
            "sha256": summary.get("analyzer_sha256"),
        },
        "digest_snapshot": digest_snapshot,
        "guard_requirements": guard_requirements,
        "artifact_exports": artifact_exports,
    }
    serialized = json.dumps(attestation, sort_keys=True, separators=(",", ":"))
    attestation_sha256 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    attestation["provenance_attestation_sha256"] = attestation_sha256
    return attestation


def should_include_row(
    row: Dict[str, object], args: argparse.Namespace
) -> Tuple[bool, Optional[str]]:
    dataset = str(row["dataset"])
    sequence = str(row["sequence"])
    run_id_raw = row.get("run_id")
    run_id = str(run_id_raw) if run_id_raw not in ("", None) else ""
    method_name = str(row.get("method"))
    is_baseline_method = method_name == args.baseline_method
    manifest = extract_subset_manifest(row)
    manifest_uid = manifest.get("uid") if manifest else None
    manifest_path = manifest.get("path") if manifest else None
    manifest_verified = manifest.get("verified") if manifest else None
    manifest_hash_files = manifest.get("hash_files") if manifest else None
    manifest_verification_skip_hash = (
        manifest.get("verification_skip_hash") if manifest else None
    )
    manifest_created_at_raw = manifest.get("created_at") if manifest else None
    manifest_created_at = _try_parse_manifest_created_at(manifest_created_at_raw)

    if args.require_subset_manifest and not manifest:
        return False, "missing_manifest"
    if args.include_manifest_meta:
        if not manifest or not manifest_meta_matches_all(manifest, args.include_manifest_meta):
            return False, "include_manifest_meta"
    if args.exclude_manifest_meta and manifest and manifest_meta_matches_any(
        manifest, args.exclude_manifest_meta
    ):
        return False, "exclude_manifest_meta"
    if args.manifest_created_after:
        if not manifest_created_at:
            return False, "manifest_created_at_missing"
        if manifest_created_at < args.manifest_created_after:
            return False, "manifest_created_before_window"
    if args.manifest_created_before:
        if not manifest_created_at:
            return False, "manifest_created_at_missing"
        if manifest_created_at > args.manifest_created_before:
            return False, "manifest_created_after_window"
    if args.require_verified_manifest and not manifest_verified:
        return False, "unverified_manifest"
    if args.require_manifest_hash and (
        not manifest
        or not manifest_hash_files
        or manifest_verification_skip_hash
    ):
        return False, "manifest_missing_hash"
    if args.include_manifest_uid and (
        not manifest_uid or manifest_uid not in args.include_manifest_uid
    ):
        return False, "manifest_uid_include"
    if args.exclude_manifest_uid and manifest_uid in args.exclude_manifest_uid:
        return False, "manifest_uid_exclude"
    if args.include_manifest_path and (
        not manifest_path or manifest_path not in args.include_manifest_path
    ):
        return False, "manifest_path_include"
    if args.exclude_manifest_path and manifest_path in args.exclude_manifest_path:
        return False, "manifest_path_exclude"
    if args.include_manifest_path_pattern and (
        not manifest_path or not matches_patterns(manifest_path, args.include_manifest_path_pattern)
    ):
        return False, "manifest_path_pat_include"
    if args.exclude_manifest_path_pattern and manifest_path and matches_patterns(
        manifest_path, args.exclude_manifest_path_pattern
    ):
        return False, "manifest_path_pat_exclude"

    if sequence.upper() == "ALL" and not args.include_aggregate:
        return False, "aggregate_row"
    if args.include_dataset and dataset not in args.include_dataset:
        return False, "dataset_include"
    if args.exclude_dataset and dataset in args.exclude_dataset:
        return False, "dataset_exclude"
    if args.include_dataset_pattern and not matches_patterns(dataset, args.include_dataset_pattern):
        return False, "dataset_pattern_include"
    if args.exclude_dataset_pattern and matches_patterns(dataset, args.exclude_dataset_pattern):
        return False, "dataset_pattern_exclude"
    if args.include_sequence and sequence not in args.include_sequence:
        return False, "sequence_include"
    if args.exclude_sequence and sequence in args.exclude_sequence:
        return False, "sequence_exclude"
    if args.include_sequence_pattern and not matches_patterns(sequence, args.include_sequence_pattern):
        return False, "sequence_pattern_include"
    if args.exclude_sequence_pattern and matches_patterns(sequence, args.exclude_sequence_pattern):
        return False, "sequence_pattern_exclude"
    if args.include_run_id and (not run_id or run_id not in args.include_run_id):
        return False, "run_id_include"
    if args.exclude_run_id and run_id in args.exclude_run_id:
        return False, "run_id_exclude"
    if args.include_run_id_pattern and (
        not run_id or not matches_patterns(run_id, args.include_run_id_pattern)
    ):
        return False, "run_id_pattern_include"
    if args.exclude_run_id_pattern and run_id and matches_patterns(
        run_id, args.exclude_run_id_pattern
    ):
        return False, "run_id_pattern_exclude"
    if not is_baseline_method:
        if args.include_method and method_name not in args.include_method:
            return False, "method_include"
        if args.exclude_method and method_name in args.exclude_method:
            return False, "method_exclude"
        if args.include_method_pattern and not matches_patterns(method_name, args.include_method_pattern):
            return False, "method_pattern_include"
        if args.exclude_method_pattern and matches_patterns(
            method_name, args.exclude_method_pattern
        ):
            return False, "method_pattern_exclude"
    return True, None


def pct_change(baseline: Optional[float], value: Optional[float]) -> Optional[float]:
    if baseline in (None, 0) or value is None:
        return None
    return (value - baseline) / baseline * 100.0


def format_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.2f}%"


def truncate_middle(value: str, max_length: int) -> str:
    """Ellipsize long strings so console tables stay readable."""
    if max_length <= 0:
        return ""
    if len(value) <= max_length:
        return value
    if max_length <= 3:
        return value[:max_length]
    keep = max_length - 3
    front = keep // 2
    back = keep - front
    return f"{value[:front]}...{value[-back:]}"


def safe_mean(values: Sequence[float]) -> Optional[float]:
    return mean(values) if values else None


def summarize(args: argparse.Namespace) -> Dict[str, object]:
    inputs = [Path(p) for p in args.input]
    all_rows: List[Dict[str, object]] = []
    input_fingerprints: List[Dict[str, object]] = []
    input_fingerprint_map: Dict[str, str] = {}
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)
        resolved_path = str(path.resolve())
        hasher = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
        except OSError as exc:
            raise OSError(f"Failed to read {path}: {exc}") from exc
        sha256_digest = hasher.hexdigest()
        try:
            stat_result = path.stat()
        except OSError:
            stat_result = None
        modified_at = None
        size_bytes = None
        if stat_result:
            size_bytes = stat_result.st_size
            modified_at = datetime.fromtimestamp(
                stat_result.st_mtime, tz=timezone.utc
            ).isoformat()
        fingerprint_entry = {
            "path": str(path),
            "resolved_path": resolved_path,
            "name": path.name,
            "size_bytes": size_bytes,
            "modified_at": modified_at,
            "sha256": sha256_digest,
        }
        input_fingerprints.append(fingerprint_entry)
        input_fingerprint_map[resolved_path] = sha256_digest
        all_rows.extend(load_rows(path))

    subset_manifest_runs: Dict[str, Dict[str, object]] = {}
    unverified_manifest_runs: set[str] = set()
    hashless_manifest_runs: set[str] = set()
    runs_seen: set[str] = set()
    for row in all_rows:
        run_id_raw = row.get("run_id")
        run_id = str(run_id_raw) if run_id_raw not in ("", None) else ""
        if run_id:
            runs_seen.add(run_id)
        manifest_info = extract_subset_manifest(row)
        if not manifest_info:
            continue
        if not run_id:
            raise ValueError(
                "Encountered subset manifest metadata without an associated run_id; "
                "ensure CSVs include run identifiers."
            )
        existing_manifest = subset_manifest_runs.get(run_id)
        if existing_manifest and existing_manifest != manifest_info:
            raise ValueError(
                f"Conflicting subset manifest metadata detected for run '{run_id}'."
            )
        subset_manifest_runs[run_id] = manifest_info
        if not manifest_info.get("verified"):
            unverified_manifest_runs.add(run_id)
        if not manifest_info.get("hash_files") or manifest_info.get(
            "verification_skip_hash"
        ):
            hashless_manifest_runs.add(run_id)
    runs_missing_manifest = sorted(
        run_id for run_id in runs_seen if run_id not in subset_manifest_runs
    )

    filtered_rows: List[Dict[str, object]] = []
    filtered_row_audit: List[Dict[str, object]] = []
    filter_rejections: Dict[str, set[str]] = defaultdict(set)
    filter_rejection_counts: Dict[str, int] = defaultdict(int)
    for row in all_rows:
        include, reason = should_include_row(row, args)
        if include:
            filtered_rows.append(row)
            continue
        if not reason:
            continue
        run_id_raw = row.get("run_id")
        run_id = str(run_id_raw) if run_id_raw not in ("", None) else ""
        dataset = str(row.get("dataset"))
        sequence = str(row.get("sequence"))
        identifier = run_id or f"{dataset}:{sequence}"
        filter_rejections[reason].add(identifier)
        filter_rejection_counts[reason] += 1
        manifest = extract_subset_manifest(row) or {}
        filtered_row_audit.append(
            {
                "reason": reason,
                "identifier": identifier,
                "run_id": run_id or None,
                "dataset": dataset,
                "sequence": sequence,
                "method": row.get("method"),
                "manifest_uid": manifest.get("uid"),
                "manifest_path": manifest.get("path"),
                "manifest_hostname": manifest.get("hostname"),
                "manifest_tool": manifest.get("tool"),
                "manifest_created_at": manifest.get("created_at"),
            }
        )
    filtered_row_digest = hashlib.sha256(
        json.dumps(
            filtered_row_audit,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest_gap_map: Dict[str, Dict[str, object]] = {}
    for entry in filtered_row_audit:
        reason = entry.get("reason")
        if reason not in MANIFEST_FILTER_REASONS:
            continue
        dataset = entry.get("dataset")
        sequence = entry.get("sequence")
        run_id = entry.get("run_id")
        key = run_id or f"{dataset}:{sequence}"
        record = manifest_gap_map.setdefault(
            key,
            {
                "run_id": run_id,
                "dataset_sequences": set(),
                "reasons": set(),
            },
        )
        if run_id and record.get("run_id") is None:
            record["run_id"] = run_id
        if dataset not in (None, "") and sequence not in (None, ""):
            record["dataset_sequences"].add((str(dataset), str(sequence)))
        record["reasons"].add(reason)
    manifest_gap_records = []
    for record in sorted(
        manifest_gap_map.values(),
        key=lambda item: (
            item.get("run_id") or "",
            tuple(sorted(item.get("dataset_sequences") or [])),
        ),
    ):
        dataset_sequences = sorted(record.get("dataset_sequences") or [])
        manifest_gap_records.append(
            {
                "run_id": record.get("run_id"),
                "dataset_sequences": [
                    {"dataset": ds, "sequence": seq} for ds, seq in dataset_sequences
                ],
                "dataset_sequence_count": len(dataset_sequences),
                "reasons": sorted(record.get("reasons") or []),
                "reason_count": len(record.get("reasons") or []),
            }
        )
    manifest_gap_digest = hashlib.sha256(
        json.dumps(
            manifest_gap_records,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest_gap_reason_counts = []
    manifest_gap_reasons_present = sorted(
        reason
        for reason in filter_rejections.keys()
        if reason in MANIFEST_FILTER_REASONS
    )
    for reason in manifest_gap_reasons_present:
        identifiers = filter_rejections.get(reason) or set()
        manifest_gap_reason_counts.append(
            {
                "reason": reason,
                "row_count": filter_rejection_counts.get(reason, 0),
                "identifier_count": len(identifiers),
            }
        )
    filtered_run_ids: set[str] = set()
    for row in filtered_rows:
        run_id_raw = row.get("run_id")
        if run_id_raw in ("", None):
            continue
        filtered_run_ids.add(str(run_id_raw))
    groups: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    run_sequence_pairs: Dict[str, set[Tuple[str, str]]] = defaultdict(set)
    for row in filtered_rows:
        key = (str(row["dataset"]), str(row["sequence"]), str(row["run_id"]))
        groups[key].append(row)

    sequence_summaries = []
    aggregate_methods: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    dataset_methods: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    sequence_methods: Dict[
        str, Dict[str, Dict[str, Dict[str, List[float]]]]
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    manifest_methods: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    run_methods: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    missing_baselines = []
    tail_alerts: List[Dict[str, object]] = []
    tail_alert_thresholds = {
        "fcd_p95_delta": float(args.tail_alert_fcd_threshold),
        "hfte_p95_delta": float(args.tail_alert_hfte_threshold),
        "burst_ratio": float(args.tail_alert_burst_threshold),
        "edge_fcd_p95_delta": float(args.tail_alert_edgefcd_threshold),
        "edge_hfte_p95_delta": float(args.tail_alert_edgehfte_threshold),
        "occl_fcd_p95_delta": float(args.tail_alert_occlfcd_threshold),
        "occl_hfte_p95_delta": float(args.tail_alert_occlhfte_threshold),
    }

    def record_tail_alert(
        *,
        dataset: str,
        sequence: str,
        run_id: str,
        method: str,
        method_label: Optional[str],
        metric: str,
        metric_value: Optional[float],
        threshold: float,
        baseline_value: Optional[float],
        delta_value: Optional[float],
        pct_delta: Optional[float],
        frames: Optional[object],
        frame_pairs: Optional[object],
    ) -> None:
        normalized_run_id = None if run_id in ("", "None") else run_id
        tail_alerts.append(
            {
                "dataset": dataset or None,
                "sequence": sequence or None,
                "run_id": normalized_run_id,
                "method": method,
                "method_label": method_label,
                "metric": metric,
                "metric_value": metric_value,
                "baseline_value": baseline_value,
                "delta_value": delta_value,
                "pct_delta": pct_delta,
                "threshold": threshold,
                "frames": frames,
                "frame_pairs": frame_pairs,
            }
        )

    for (dataset, sequence, run_id), rows in sorted(groups.items()):
        baseline_row = next((r for r in rows if r["method"] == args.baseline_method), None)
        if baseline_row is None:
            missing_baselines.append({"dataset": dataset, "sequence": sequence, "run_id": run_id})
            continue
        entry_methods = []
        for row in rows:
            if row is baseline_row:
                continue
            fcd_delta = None
            hfte_delta = None
            edge_fcd_delta = None
            edge_hfte_delta = None
            pct_fcd = None
            pct_hfte = None
            pct_edge_fcd = None
            pct_edge_hfte = None
            fcd_p95_delta = None
            pct_fcd_p95 = None
            hfte_p95_delta = None
            pct_hfte_p95 = None
            edge_fcd_p95_delta = None
            pct_edge_fcd_p95 = None
            edge_hfte_p95_delta = None
            pct_edge_hfte_p95 = None
            occl_fcd_delta = None
            pct_occl_fcd = None
            occl_hfte_delta = None
            pct_occl_hfte = None
            occl_fcd_p95_delta = None
            pct_occl_fcd_p95 = None
            occl_hfte_p95_delta = None
            pct_occl_hfte_p95 = None
            fcd_burst_delta = None
            pct_fcd_burst = None
            hfte_burst_delta = None
            pct_hfte_burst = None
            edge_fcd_burst_delta = None
            pct_edge_fcd_burst = None
            edge_hfte_burst_delta = None
            pct_edge_hfte_burst = None
            occl_fcd_burst_delta = None
            pct_occl_fcd_burst = None
            occl_hfte_burst_delta = None
            pct_occl_hfte_burst = None
            run_bucket: Optional[Dict[str, List[float]]] = None
            if run_id:
                run_bucket = run_methods[run_id][row["method"]]
            if isinstance(row["FCD_mean"], float) and isinstance(baseline_row["FCD_mean"], float):
                fcd_delta = row["FCD_mean"] - baseline_row["FCD_mean"]
                pct_fcd = pct_change(baseline_row["FCD_mean"], row["FCD_mean"])
            if isinstance(row["HFTE_mean"], float) and isinstance(baseline_row["HFTE_mean"], float):
                hfte_delta = row["HFTE_mean"] - baseline_row["HFTE_mean"]
                pct_hfte = pct_change(baseline_row["HFTE_mean"], row["HFTE_mean"])
            method_edge_fcd_mean = row.get("EdgeFCD_mean")
            baseline_edge_fcd_mean = baseline_row.get("EdgeFCD_mean")
            if isinstance(method_edge_fcd_mean, float) and isinstance(baseline_edge_fcd_mean, float):
                edge_fcd_delta = method_edge_fcd_mean - baseline_edge_fcd_mean
                pct_edge_fcd = pct_change(baseline_edge_fcd_mean, method_edge_fcd_mean)
            method_edge_hfte_mean = row.get("EdgeHFTE_mean")
            baseline_edge_hfte_mean = baseline_row.get("EdgeHFTE_mean")
            if isinstance(method_edge_hfte_mean, float) and isinstance(baseline_edge_hfte_mean, float):
                edge_hfte_delta = method_edge_hfte_mean - baseline_edge_hfte_mean
                pct_edge_hfte = pct_change(baseline_edge_hfte_mean, method_edge_hfte_mean)
            method_occl_fcd_mean = row.get("OcclFCD_mean")
            baseline_occl_fcd_mean = baseline_row.get("OcclFCD_mean")
            if isinstance(method_occl_fcd_mean, float) and isinstance(baseline_occl_fcd_mean, float):
                occl_fcd_delta = method_occl_fcd_mean - baseline_occl_fcd_mean
                pct_occl_fcd = pct_change(baseline_occl_fcd_mean, method_occl_fcd_mean)
            method_occl_hfte_mean = row.get("OcclHFTE_mean")
            baseline_occl_hfte_mean = baseline_row.get("OcclHFTE_mean")
            if isinstance(method_occl_hfte_mean, float) and isinstance(baseline_occl_hfte_mean, float):
                occl_hfte_delta = method_occl_hfte_mean - baseline_occl_hfte_mean
                pct_occl_hfte = pct_change(baseline_occl_hfte_mean, method_occl_hfte_mean)
            method_fcd_p95_raw = row.get("FCD_p95")
            method_fcd_p95 = method_fcd_p95_raw if isinstance(method_fcd_p95_raw, float) else None
            baseline_fcd_p95_raw = baseline_row.get("FCD_p95")
            baseline_fcd_p95 = (
                baseline_fcd_p95_raw if isinstance(baseline_fcd_p95_raw, float) else None
            )
            if method_fcd_p95 is not None and baseline_fcd_p95 is not None:
                fcd_p95_delta = method_fcd_p95 - baseline_fcd_p95
                pct_fcd_p95 = pct_change(baseline_fcd_p95, method_fcd_p95)
            method_hfte_p95_raw = row.get("HFTE_p95")
            method_hfte_p95 = method_hfte_p95_raw if isinstance(method_hfte_p95_raw, float) else None
            baseline_hfte_p95_raw = baseline_row.get("HFTE_p95")
            baseline_hfte_p95 = (
                baseline_hfte_p95_raw if isinstance(baseline_hfte_p95_raw, float) else None
            )
            if method_hfte_p95 is not None and baseline_hfte_p95 is not None:
                hfte_p95_delta = method_hfte_p95 - baseline_hfte_p95
                pct_hfte_p95 = pct_change(baseline_hfte_p95, method_hfte_p95)
            method_edge_fcd_p95_raw = row.get("EdgeFCD_p95")
            method_edge_fcd_p95 = (
                method_edge_fcd_p95_raw if isinstance(method_edge_fcd_p95_raw, float) else None
            )
            baseline_edge_fcd_p95_raw = baseline_row.get("EdgeFCD_p95")
            baseline_edge_fcd_p95 = (
                baseline_edge_fcd_p95_raw if isinstance(baseline_edge_fcd_p95_raw, float) else None
            )
            if method_edge_fcd_p95 is not None and baseline_edge_fcd_p95 is not None:
                edge_fcd_p95_delta = method_edge_fcd_p95 - baseline_edge_fcd_p95
                pct_edge_fcd_p95 = pct_change(baseline_edge_fcd_p95, method_edge_fcd_p95)
            method_edge_hfte_p95_raw = row.get("EdgeHFTE_p95")
            method_edge_hfte_p95 = (
                method_edge_hfte_p95_raw if isinstance(method_edge_hfte_p95_raw, float) else None
            )
            baseline_edge_hfte_p95_raw = baseline_row.get("EdgeHFTE_p95")
            baseline_edge_hfte_p95 = (
                baseline_edge_hfte_p95_raw if isinstance(baseline_edge_hfte_p95_raw, float) else None
            )
            if method_edge_hfte_p95 is not None and baseline_edge_hfte_p95 is not None:
                edge_hfte_p95_delta = method_edge_hfte_p95 - baseline_edge_hfte_p95
                pct_edge_hfte_p95 = pct_change(baseline_edge_hfte_p95, method_edge_hfte_p95)
            method_occl_fcd_p95_raw = row.get("OcclFCD_p95")
            method_occl_fcd_p95 = (
                method_occl_fcd_p95_raw if isinstance(method_occl_fcd_p95_raw, float) else None
            )
            baseline_occl_fcd_p95_raw = baseline_row.get("OcclFCD_p95")
            baseline_occl_fcd_p95 = (
                baseline_occl_fcd_p95_raw if isinstance(baseline_occl_fcd_p95_raw, float) else None
            )
            if method_occl_fcd_p95 is not None and baseline_occl_fcd_p95 is not None:
                occl_fcd_p95_delta = method_occl_fcd_p95 - baseline_occl_fcd_p95
                pct_occl_fcd_p95 = pct_change(baseline_occl_fcd_p95, method_occl_fcd_p95)
            method_occl_hfte_p95_raw = row.get("OcclHFTE_p95")
            method_occl_hfte_p95 = (
                method_occl_hfte_p95_raw if isinstance(method_occl_hfte_p95_raw, float) else None
            )
            baseline_occl_hfte_p95_raw = baseline_row.get("OcclHFTE_p95")
            baseline_occl_hfte_p95 = (
                baseline_occl_hfte_p95_raw if isinstance(baseline_occl_hfte_p95_raw, float) else None
            )
            if method_occl_hfte_p95 is not None and baseline_occl_hfte_p95 is not None:
                occl_hfte_p95_delta = method_occl_hfte_p95 - baseline_occl_hfte_p95
                pct_occl_hfte_p95 = pct_change(baseline_occl_hfte_p95, method_occl_hfte_p95)
            method_fcd_burst_raw = row.get("FCD_burst_ratio")
            method_fcd_burst = method_fcd_burst_raw if isinstance(method_fcd_burst_raw, float) else None
            baseline_fcd_burst_raw = baseline_row.get("FCD_burst_ratio")
            baseline_fcd_burst = (
                baseline_fcd_burst_raw if isinstance(baseline_fcd_burst_raw, float) else None
            )
            if method_fcd_burst is not None and baseline_fcd_burst is not None:
                fcd_burst_delta = method_fcd_burst - baseline_fcd_burst
                pct_fcd_burst = pct_change(baseline_fcd_burst, method_fcd_burst)
            method_hfte_burst_raw = row.get("HFTE_burst_ratio")
            method_hfte_burst = (
                method_hfte_burst_raw if isinstance(method_hfte_burst_raw, float) else None
            )
            baseline_hfte_burst_raw = baseline_row.get("HFTE_burst_ratio")
            baseline_hfte_burst = (
                baseline_hfte_burst_raw if isinstance(baseline_hfte_burst_raw, float) else None
            )
            if method_hfte_burst is not None and baseline_hfte_burst is not None:
                hfte_burst_delta = method_hfte_burst - baseline_hfte_burst
                pct_hfte_burst = pct_change(baseline_hfte_burst, method_hfte_burst)
            method_edge_fcd_burst_raw = row.get("EdgeFCD_burst_ratio")
            method_edge_fcd_burst = (
                method_edge_fcd_burst_raw if isinstance(method_edge_fcd_burst_raw, float) else None
            )
            baseline_edge_fcd_burst_raw = baseline_row.get("EdgeFCD_burst_ratio")
            baseline_edge_fcd_burst = (
                baseline_edge_fcd_burst_raw if isinstance(baseline_edge_fcd_burst_raw, float) else None
            )
            if method_edge_fcd_burst is not None and baseline_edge_fcd_burst is not None:
                edge_fcd_burst_delta = method_edge_fcd_burst - baseline_edge_fcd_burst
                pct_edge_fcd_burst = pct_change(baseline_edge_fcd_burst, method_edge_fcd_burst)
            method_edge_hfte_burst_raw = row.get("EdgeHFTE_burst_ratio")
            method_edge_hfte_burst = (
                method_edge_hfte_burst_raw if isinstance(method_edge_hfte_burst_raw, float) else None
            )
            baseline_edge_hfte_burst_raw = baseline_row.get("EdgeHFTE_burst_ratio")
            baseline_edge_hfte_burst = (
                baseline_edge_hfte_burst_raw if isinstance(baseline_edge_hfte_burst_raw, float) else None
            )
            if method_edge_hfte_burst is not None and baseline_edge_hfte_burst is not None:
                edge_hfte_burst_delta = method_edge_hfte_burst - baseline_edge_hfte_burst
                pct_edge_hfte_burst = pct_change(baseline_edge_hfte_burst, method_edge_hfte_burst)
            method_occl_fcd_burst_raw = row.get("OcclFCD_burst_ratio")
            method_occl_fcd_burst = (
                method_occl_fcd_burst_raw if isinstance(method_occl_fcd_burst_raw, float) else None
            )
            baseline_occl_fcd_burst_raw = baseline_row.get("OcclFCD_burst_ratio")
            baseline_occl_fcd_burst = (
                baseline_occl_fcd_burst_raw if isinstance(baseline_occl_fcd_burst_raw, float) else None
            )
            if method_occl_fcd_burst is not None and baseline_occl_fcd_burst is not None:
                occl_fcd_burst_delta = method_occl_fcd_burst - baseline_occl_fcd_burst
                pct_occl_fcd_burst = pct_change(baseline_occl_fcd_burst, method_occl_fcd_burst)
            method_occl_hfte_burst_raw = row.get("OcclHFTE_burst_ratio")
            method_occl_hfte_burst = (
                method_occl_hfte_burst_raw if isinstance(method_occl_hfte_burst_raw, float) else None
            )
            baseline_occl_hfte_burst_raw = baseline_row.get("OcclHFTE_burst_ratio")
            baseline_occl_hfte_burst = (
                baseline_occl_hfte_burst_raw if isinstance(baseline_occl_hfte_burst_raw, float) else None
            )
            if method_occl_hfte_burst is not None and baseline_occl_hfte_burst is not None:
                occl_hfte_burst_delta = method_occl_hfte_burst - baseline_occl_hfte_burst
                pct_occl_hfte_burst = pct_change(
                    baseline_occl_hfte_burst, method_occl_hfte_burst
                )

            tail_gain_components: List[float] = []
            for pct_value in (
                pct_fcd_p95,
                pct_hfte_p95,
                pct_edge_fcd_p95,
                pct_edge_hfte_p95,
                pct_occl_fcd_p95,
                pct_occl_hfte_p95,
                pct_fcd_burst,
                pct_hfte_burst,
                pct_edge_fcd_burst,
                pct_edge_hfte_burst,
                pct_occl_fcd_burst,
                pct_occl_hfte_burst,
            ):
                if pct_value is not None:
                    tail_gain_components.append(-pct_value)
            tail_gain_pct = safe_mean(tail_gain_components)

            occl_gain_components: List[float] = []
            for pct_value in (
                pct_occl_fcd_p95,
                pct_occl_hfte_p95,
                pct_occl_fcd_burst,
                pct_occl_hfte_burst,
            ):
                if pct_value is not None:
                    occl_gain_components.append(-pct_value)
            occl_gain_pct = safe_mean(occl_gain_components)
            edge_consistency_gain = row.get(EDGE_CONSISTENCY_FIELD)

            if tail_alert_thresholds["fcd_p95_delta"] > 0 and fcd_p95_delta is not None:
                if fcd_p95_delta >= tail_alert_thresholds["fcd_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="FCD_p95",
                        metric_value=method_fcd_p95,
                        threshold=tail_alert_thresholds["fcd_p95_delta"],
                        baseline_value=baseline_fcd_p95,
                        delta_value=fcd_p95_delta,
                        pct_delta=pct_fcd_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if tail_alert_thresholds["hfte_p95_delta"] > 0 and hfte_p95_delta is not None:
                if hfte_p95_delta >= tail_alert_thresholds["hfte_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="HFTE_p95",
                        metric_value=method_hfte_p95,
                        threshold=tail_alert_thresholds["hfte_p95_delta"],
                        baseline_value=baseline_hfte_p95,
                        delta_value=hfte_p95_delta,
                        pct_delta=pct_hfte_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if tail_alert_thresholds["edge_fcd_p95_delta"] > 0 and edge_fcd_p95_delta is not None:
                if edge_fcd_p95_delta >= tail_alert_thresholds["edge_fcd_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="EdgeFCD_p95",
                        metric_value=method_edge_fcd_p95,
                        threshold=tail_alert_thresholds["edge_fcd_p95_delta"],
                        baseline_value=baseline_edge_fcd_p95,
                        delta_value=edge_fcd_p95_delta,
                        pct_delta=pct_edge_fcd_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if (
                tail_alert_thresholds["edge_hfte_p95_delta"] > 0
                and edge_hfte_p95_delta is not None
            ):
                if edge_hfte_p95_delta >= tail_alert_thresholds["edge_hfte_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="EdgeHFTE_p95",
                        metric_value=method_edge_hfte_p95,
                        threshold=tail_alert_thresholds["edge_hfte_p95_delta"],
                        baseline_value=baseline_edge_hfte_p95,
                        delta_value=edge_hfte_p95_delta,
                        pct_delta=pct_edge_hfte_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if tail_alert_thresholds["occl_fcd_p95_delta"] > 0 and occl_fcd_p95_delta is not None:
                if occl_fcd_p95_delta >= tail_alert_thresholds["occl_fcd_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="OcclFCD_p95",
                        metric_value=method_occl_fcd_p95,
                        threshold=tail_alert_thresholds["occl_fcd_p95_delta"],
                        baseline_value=baseline_occl_fcd_p95,
                        delta_value=occl_fcd_p95_delta,
                        pct_delta=pct_occl_fcd_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if (
                tail_alert_thresholds["occl_hfte_p95_delta"] > 0
                and occl_hfte_p95_delta is not None
            ):
                if occl_hfte_p95_delta >= tail_alert_thresholds["occl_hfte_p95_delta"]:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="OcclHFTE_p95",
                        metric_value=method_occl_hfte_p95,
                        threshold=tail_alert_thresholds["occl_hfte_p95_delta"],
                        baseline_value=baseline_occl_hfte_p95,
                        delta_value=occl_hfte_p95_delta,
                        pct_delta=pct_occl_hfte_p95,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
            if tail_alert_thresholds["burst_ratio"] > 0:
                burst_threshold = tail_alert_thresholds["burst_ratio"]
                if method_fcd_burst is not None and method_fcd_burst >= burst_threshold:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="FCD_burst_ratio",
                        metric_value=method_fcd_burst,
                        threshold=burst_threshold,
                        baseline_value=baseline_fcd_burst,
                        delta_value=fcd_burst_delta,
                        pct_delta=pct_fcd_burst,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )
                if method_hfte_burst is not None and method_hfte_burst >= burst_threshold:
                    record_tail_alert(
                        dataset=dataset,
                        sequence=sequence,
                        run_id=run_id,
                        method=row["method"],
                        method_label=row.get("method_label"),
                        metric="HFTE_burst_ratio",
                        metric_value=method_hfte_burst,
                        threshold=burst_threshold,
                        baseline_value=baseline_hfte_burst,
                        delta_value=hfte_burst_delta,
                        pct_delta=pct_hfte_burst,
                        frames=row.get("frames"),
                        frame_pairs=row.get("frame_pairs"),
                    )

            entry_methods.append(
                {
                    "method": row["method"],
                    "method_label": row["method_label"],
                    "FCD_mean": row["FCD_mean"],
                    "FCD_delta": fcd_delta,
                    "FCD_pct_delta": pct_fcd,
                    "FCD_p95": method_fcd_p95,
                    "FCD_p95_delta": fcd_p95_delta,
                    "FCD_p95_pct_delta": pct_fcd_p95,
                    "FCD_burst_ratio": method_fcd_burst,
                    "FCD_burst_ratio_delta": fcd_burst_delta,
                    "FCD_burst_ratio_pct_delta": pct_fcd_burst,
                    "HFTE_mean": row["HFTE_mean"],
                    "HFTE_delta": hfte_delta,
                    "HFTE_pct_delta": pct_hfte,
                    "HFTE_p95": method_hfte_p95,
                    "HFTE_p95_delta": hfte_p95_delta,
                    "HFTE_p95_pct_delta": pct_hfte_p95,
                    "HFTE_burst_ratio": method_hfte_burst,
                    "HFTE_burst_ratio_delta": hfte_burst_delta,
                    "HFTE_burst_ratio_pct_delta": pct_hfte_burst,
                    "EdgeFCD_mean": method_edge_fcd_mean,
                    "EdgeFCD_delta": edge_fcd_delta,
                    "EdgeFCD_pct_delta": pct_edge_fcd,
                    "EdgeFCD_p95": method_edge_fcd_p95,
                    "EdgeFCD_p95_delta": edge_fcd_p95_delta,
                    "EdgeFCD_p95_pct_delta": pct_edge_fcd_p95,
                    "EdgeFCD_burst_ratio": method_edge_fcd_burst,
                    "EdgeFCD_burst_ratio_delta": edge_fcd_burst_delta,
                    "EdgeFCD_burst_ratio_pct_delta": pct_edge_fcd_burst,
                    "EdgeHFTE_mean": method_edge_hfte_mean,
                    "EdgeHFTE_delta": edge_hfte_delta,
                    "EdgeHFTE_pct_delta": pct_edge_hfte,
                    "EdgeHFTE_p95": method_edge_hfte_p95,
                    "EdgeHFTE_p95_delta": edge_hfte_p95_delta,
                    "EdgeHFTE_p95_pct_delta": pct_edge_hfte_p95,
                    "EdgeHFTE_burst_ratio": method_edge_hfte_burst,
                    "EdgeHFTE_burst_ratio_delta": edge_hfte_burst_delta,
                    "EdgeHFTE_burst_ratio_pct_delta": pct_edge_hfte_burst,
                    "OcclFCD_mean": method_occl_fcd_mean,
                    "OcclFCD_delta": occl_fcd_delta,
                    "OcclFCD_pct_delta": pct_occl_fcd,
                    "OcclFCD_p95": method_occl_fcd_p95,
                    "OcclFCD_p95_delta": occl_fcd_p95_delta,
                    "OcclFCD_p95_pct_delta": pct_occl_fcd_p95,
                    "OcclFCD_burst_ratio": method_occl_fcd_burst,
                    "OcclFCD_burst_ratio_delta": occl_fcd_burst_delta,
                    "OcclFCD_burst_ratio_pct_delta": pct_occl_fcd_burst,
                    "OcclHFTE_mean": method_occl_hfte_mean,
                    "OcclHFTE_delta": occl_hfte_delta,
                    "OcclHFTE_pct_delta": pct_occl_hfte,
                    "OcclHFTE_p95": method_occl_hfte_p95,
                    "OcclHFTE_p95_delta": occl_hfte_p95_delta,
                    "OcclHFTE_p95_pct_delta": pct_occl_hfte_p95,
                    "OcclHFTE_burst_ratio": method_occl_hfte_burst,
                    "OcclHFTE_burst_ratio_delta": occl_hfte_burst_delta,
                    "OcclHFTE_burst_ratio_pct_delta": pct_occl_hfte_burst,
                    "tail_gain_pct": tail_gain_pct,
                    "occl_gain_pct": occl_gain_pct,
                    EDGE_CONSISTENCY_FIELD: edge_consistency_gain,
                    "frames": row["frames"],
                    "frame_pairs": row["frame_pairs"],
                }
            )

            sequence_bucket = sequence_methods[dataset][sequence][row["method"]]

            if fcd_delta is not None:
                aggregate_methods[row["method"]]["FCD_delta"].append(fcd_delta)
                dataset_methods[dataset][row["method"]]["FCD_delta"].append(fcd_delta)
                sequence_bucket["FCD_delta"].append(fcd_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_delta"].append(fcd_delta)
                if run_bucket is not None:
                    run_bucket["FCD_delta"].append(fcd_delta)
            if pct_fcd is not None:
                aggregate_methods[row["method"]]["FCD_pct_delta"].append(pct_fcd)
                dataset_methods[dataset][row["method"]]["FCD_pct_delta"].append(pct_fcd)
                sequence_bucket["FCD_pct_delta"].append(pct_fcd)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_pct_delta"].append(pct_fcd)
                if run_bucket is not None:
                    run_bucket["FCD_pct_delta"].append(pct_fcd)
            if hfte_delta is not None:
                aggregate_methods[row["method"]]["HFTE_delta"].append(hfte_delta)
                dataset_methods[dataset][row["method"]]["HFTE_delta"].append(hfte_delta)
                sequence_bucket["HFTE_delta"].append(hfte_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_delta"].append(hfte_delta)
                if run_bucket is not None:
                    run_bucket["HFTE_delta"].append(hfte_delta)
            if pct_hfte is not None:
                aggregate_methods[row["method"]]["HFTE_pct_delta"].append(pct_hfte)
                dataset_methods[dataset][row["method"]]["HFTE_pct_delta"].append(
                    pct_hfte
                )
                sequence_bucket["HFTE_pct_delta"].append(pct_hfte)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_pct_delta"].append(
                        pct_hfte
                    )
                if run_bucket is not None:
                    run_bucket["HFTE_pct_delta"].append(pct_hfte)
            if edge_fcd_delta is not None:
                aggregate_methods[row["method"]]["EdgeFCD_delta"].append(edge_fcd_delta)
                dataset_methods[dataset][row["method"]]["EdgeFCD_delta"].append(edge_fcd_delta)
                sequence_bucket["EdgeFCD_delta"].append(edge_fcd_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_delta"].append(edge_fcd_delta)
                if run_bucket is not None:
                    run_bucket["EdgeFCD_delta"].append(edge_fcd_delta)
            if pct_edge_fcd is not None:
                aggregate_methods[row["method"]]["EdgeFCD_pct_delta"].append(pct_edge_fcd)
                dataset_methods[dataset][row["method"]]["EdgeFCD_pct_delta"].append(pct_edge_fcd)
                sequence_bucket["EdgeFCD_pct_delta"].append(pct_edge_fcd)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_pct_delta"].append(
                        pct_edge_fcd
                    )
                if run_bucket is not None:
                    run_bucket["EdgeFCD_pct_delta"].append(pct_edge_fcd)
            if edge_hfte_delta is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_delta"].append(edge_hfte_delta)
                dataset_methods[dataset][row["method"]]["EdgeHFTE_delta"].append(edge_hfte_delta)
                sequence_bucket["EdgeHFTE_delta"].append(edge_hfte_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_delta"].append(edge_hfte_delta)
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_delta"].append(edge_hfte_delta)
            if pct_edge_hfte is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_pct_delta"].append(pct_edge_hfte)
                dataset_methods[dataset][row["method"]]["EdgeHFTE_pct_delta"].append(pct_edge_hfte)
                sequence_bucket["EdgeHFTE_pct_delta"].append(pct_edge_hfte)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_pct_delta"].append(
                        pct_edge_hfte
                    )
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_pct_delta"].append(pct_edge_hfte)
            if occl_fcd_delta is not None:
                aggregate_methods[row["method"]]["OcclFCD_delta"].append(occl_fcd_delta)
                dataset_methods[dataset][row["method"]]["OcclFCD_delta"].append(occl_fcd_delta)
                sequence_bucket["OcclFCD_delta"].append(occl_fcd_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_delta"].append(occl_fcd_delta)
                if run_bucket is not None:
                    run_bucket["OcclFCD_delta"].append(occl_fcd_delta)
            if pct_occl_fcd is not None:
                aggregate_methods[row["method"]]["OcclFCD_pct_delta"].append(pct_occl_fcd)
                dataset_methods[dataset][row["method"]]["OcclFCD_pct_delta"].append(pct_occl_fcd)
                sequence_bucket["OcclFCD_pct_delta"].append(pct_occl_fcd)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_pct_delta"].append(
                        pct_occl_fcd
                    )
                if run_bucket is not None:
                    run_bucket["OcclFCD_pct_delta"].append(pct_occl_fcd)
            if occl_hfte_delta is not None:
                aggregate_methods[row["method"]]["OcclHFTE_delta"].append(occl_hfte_delta)
                dataset_methods[dataset][row["method"]]["OcclHFTE_delta"].append(occl_hfte_delta)
                sequence_bucket["OcclHFTE_delta"].append(occl_hfte_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_delta"].append(occl_hfte_delta)
                if run_bucket is not None:
                    run_bucket["OcclHFTE_delta"].append(occl_hfte_delta)
            if pct_occl_hfte is not None:
                aggregate_methods[row["method"]]["OcclHFTE_pct_delta"].append(pct_occl_hfte)
                dataset_methods[dataset][row["method"]]["OcclHFTE_pct_delta"].append(pct_occl_hfte)
                sequence_bucket["OcclHFTE_pct_delta"].append(pct_occl_hfte)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_pct_delta"].append(
                        pct_occl_hfte
                    )
                if run_bucket is not None:
                    run_bucket["OcclHFTE_pct_delta"].append(pct_occl_hfte)
            if fcd_p95_delta is not None:
                aggregate_methods[row["method"]]["FCD_p95_delta"].append(fcd_p95_delta)
                dataset_methods[dataset][row["method"]]["FCD_p95_delta"].append(
                    fcd_p95_delta
                )
                sequence_bucket["FCD_p95_delta"].append(fcd_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_p95_delta"].append(
                        fcd_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["FCD_p95_delta"].append(fcd_p95_delta)
            if pct_fcd_p95 is not None:
                aggregate_methods[row["method"]]["FCD_p95_pct_delta"].append(pct_fcd_p95)
                dataset_methods[dataset][row["method"]]["FCD_p95_pct_delta"].append(
                    pct_fcd_p95
                )
                sequence_bucket["FCD_p95_pct_delta"].append(pct_fcd_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_p95_pct_delta"].append(
                        pct_fcd_p95
                    )
                if run_bucket is not None:
                    run_bucket["FCD_p95_pct_delta"].append(pct_fcd_p95)
            if hfte_p95_delta is not None:
                aggregate_methods[row["method"]]["HFTE_p95_delta"].append(hfte_p95_delta)
                dataset_methods[dataset][row["method"]]["HFTE_p95_delta"].append(
                    hfte_p95_delta
                )
                sequence_bucket["HFTE_p95_delta"].append(hfte_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_p95_delta"].append(
                        hfte_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["HFTE_p95_delta"].append(hfte_p95_delta)
            if pct_hfte_p95 is not None:
                aggregate_methods[row["method"]]["HFTE_p95_pct_delta"].append(
                    pct_hfte_p95
                )
                dataset_methods[dataset][row["method"]]["HFTE_p95_pct_delta"].append(
                    pct_hfte_p95
                )
                sequence_bucket["HFTE_p95_pct_delta"].append(pct_hfte_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_p95_pct_delta"].append(
                        pct_hfte_p95
                    )
                if run_bucket is not None:
                    run_bucket["HFTE_p95_pct_delta"].append(pct_hfte_p95)
            if edge_fcd_p95_delta is not None:
                aggregate_methods[row["method"]]["EdgeFCD_p95_delta"].append(edge_fcd_p95_delta)
                dataset_methods[dataset][row["method"]]["EdgeFCD_p95_delta"].append(
                    edge_fcd_p95_delta
                )
                sequence_bucket["EdgeFCD_p95_delta"].append(edge_fcd_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_p95_delta"].append(
                        edge_fcd_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["EdgeFCD_p95_delta"].append(edge_fcd_p95_delta)
            if pct_edge_fcd_p95 is not None:
                aggregate_methods[row["method"]]["EdgeFCD_p95_pct_delta"].append(
                    pct_edge_fcd_p95
                )
                dataset_methods[dataset][row["method"]]["EdgeFCD_p95_pct_delta"].append(
                    pct_edge_fcd_p95
                )
                sequence_bucket["EdgeFCD_p95_pct_delta"].append(pct_edge_fcd_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_p95_pct_delta"].append(
                        pct_edge_fcd_p95
                    )
                if run_bucket is not None:
                    run_bucket["EdgeFCD_p95_pct_delta"].append(pct_edge_fcd_p95)
            if edge_hfte_p95_delta is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_p95_delta"].append(edge_hfte_p95_delta)
                dataset_methods[dataset][row["method"]]["EdgeHFTE_p95_delta"].append(
                    edge_hfte_p95_delta
                )
                sequence_bucket["EdgeHFTE_p95_delta"].append(edge_hfte_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_p95_delta"].append(
                        edge_hfte_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_p95_delta"].append(edge_hfte_p95_delta)
            if pct_edge_hfte_p95 is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_p95_pct_delta"].append(
                    pct_edge_hfte_p95
                )
                dataset_methods[dataset][row["method"]]["EdgeHFTE_p95_pct_delta"].append(
                    pct_edge_hfte_p95
                )
                sequence_bucket["EdgeHFTE_p95_pct_delta"].append(pct_edge_hfte_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_p95_pct_delta"].append(
                        pct_edge_hfte_p95
                    )
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_p95_pct_delta"].append(pct_edge_hfte_p95)
            if occl_fcd_p95_delta is not None:
                aggregate_methods[row["method"]]["OcclFCD_p95_delta"].append(occl_fcd_p95_delta)
                dataset_methods[dataset][row["method"]]["OcclFCD_p95_delta"].append(
                    occl_fcd_p95_delta
                )
                sequence_bucket["OcclFCD_p95_delta"].append(occl_fcd_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_p95_delta"].append(
                        occl_fcd_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["OcclFCD_p95_delta"].append(occl_fcd_p95_delta)
            if pct_occl_fcd_p95 is not None:
                aggregate_methods[row["method"]]["OcclFCD_p95_pct_delta"].append(
                    pct_occl_fcd_p95
                )
                dataset_methods[dataset][row["method"]]["OcclFCD_p95_pct_delta"].append(
                    pct_occl_fcd_p95
                )
                sequence_bucket["OcclFCD_p95_pct_delta"].append(pct_occl_fcd_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_p95_pct_delta"].append(
                        pct_occl_fcd_p95
                    )
                if run_bucket is not None:
                    run_bucket["OcclFCD_p95_pct_delta"].append(pct_occl_fcd_p95)
            if occl_hfte_p95_delta is not None:
                aggregate_methods[row["method"]]["OcclHFTE_p95_delta"].append(occl_hfte_p95_delta)
                dataset_methods[dataset][row["method"]]["OcclHFTE_p95_delta"].append(
                    occl_hfte_p95_delta
                )
                sequence_bucket["OcclHFTE_p95_delta"].append(occl_hfte_p95_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_p95_delta"].append(
                        occl_hfte_p95_delta
                    )
                if run_bucket is not None:
                    run_bucket["OcclHFTE_p95_delta"].append(occl_hfte_p95_delta)
            if pct_occl_hfte_p95 is not None:
                aggregate_methods[row["method"]]["OcclHFTE_p95_pct_delta"].append(
                    pct_occl_hfte_p95
                )
                dataset_methods[dataset][row["method"]]["OcclHFTE_p95_pct_delta"].append(
                    pct_occl_hfte_p95
                )
                sequence_bucket["OcclHFTE_p95_pct_delta"].append(pct_occl_hfte_p95)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_p95_pct_delta"].append(
                        pct_occl_hfte_p95
                    )
                if run_bucket is not None:
                    run_bucket["OcclHFTE_p95_pct_delta"].append(pct_occl_hfte_p95)
            if fcd_burst_delta is not None:
                aggregate_methods[row["method"]]["FCD_burst_ratio_delta"].append(
                    fcd_burst_delta
                )
                dataset_methods[dataset][row["method"]]["FCD_burst_ratio_delta"].append(
                    fcd_burst_delta
                )
                sequence_bucket["FCD_burst_ratio_delta"].append(fcd_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_burst_ratio_delta"].append(
                        fcd_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["FCD_burst_ratio_delta"].append(fcd_burst_delta)
            if pct_fcd_burst is not None:
                aggregate_methods[row["method"]]["FCD_burst_ratio_pct_delta"].append(
                    pct_fcd_burst
                )
                dataset_methods[dataset][row["method"]]["FCD_burst_ratio_pct_delta"].append(
                    pct_fcd_burst
                )
                sequence_bucket["FCD_burst_ratio_pct_delta"].append(pct_fcd_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["FCD_burst_ratio_pct_delta"].append(
                        pct_fcd_burst
                    )
                if run_bucket is not None:
                    run_bucket["FCD_burst_ratio_pct_delta"].append(pct_fcd_burst)
            if hfte_burst_delta is not None:
                aggregate_methods[row["method"]]["HFTE_burst_ratio_delta"].append(
                    hfte_burst_delta
                )
                dataset_methods[dataset][row["method"]]["HFTE_burst_ratio_delta"].append(
                    hfte_burst_delta
                )
                sequence_bucket["HFTE_burst_ratio_delta"].append(hfte_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_burst_ratio_delta"].append(
                        hfte_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["HFTE_burst_ratio_delta"].append(hfte_burst_delta)
            if pct_hfte_burst is not None:
                aggregate_methods[row["method"]]["HFTE_burst_ratio_pct_delta"].append(
                    pct_hfte_burst
                )
                dataset_methods[dataset][row["method"]]["HFTE_burst_ratio_pct_delta"].append(
                    pct_hfte_burst
                )
                sequence_bucket["HFTE_burst_ratio_pct_delta"].append(pct_hfte_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["HFTE_burst_ratio_pct_delta"].append(
                        pct_hfte_burst
                    )
                if run_bucket is not None:
                    run_bucket["HFTE_burst_ratio_pct_delta"].append(pct_hfte_burst)
            if edge_fcd_burst_delta is not None:
                aggregate_methods[row["method"]]["EdgeFCD_burst_ratio_delta"].append(
                    edge_fcd_burst_delta
                )
                dataset_methods[dataset][row["method"]]["EdgeFCD_burst_ratio_delta"].append(
                    edge_fcd_burst_delta
                )
                sequence_bucket["EdgeFCD_burst_ratio_delta"].append(edge_fcd_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_burst_ratio_delta"].append(
                        edge_fcd_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["EdgeFCD_burst_ratio_delta"].append(edge_fcd_burst_delta)
            if pct_edge_fcd_burst is not None:
                aggregate_methods[row["method"]]["EdgeFCD_burst_ratio_pct_delta"].append(
                    pct_edge_fcd_burst
                )
                dataset_methods[dataset][row["method"]]["EdgeFCD_burst_ratio_pct_delta"].append(
                    pct_edge_fcd_burst
                )
                sequence_bucket["EdgeFCD_burst_ratio_pct_delta"].append(pct_edge_fcd_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeFCD_burst_ratio_pct_delta"].append(
                        pct_edge_fcd_burst
                    )
                if run_bucket is not None:
                    run_bucket["EdgeFCD_burst_ratio_pct_delta"].append(pct_edge_fcd_burst)
            if edge_hfte_burst_delta is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_burst_ratio_delta"].append(
                    edge_hfte_burst_delta
                )
                dataset_methods[dataset][row["method"]]["EdgeHFTE_burst_ratio_delta"].append(
                    edge_hfte_burst_delta
                )
                sequence_bucket["EdgeHFTE_burst_ratio_delta"].append(edge_hfte_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_burst_ratio_delta"].append(
                        edge_hfte_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_burst_ratio_delta"].append(edge_hfte_burst_delta)
            if pct_edge_hfte_burst is not None:
                aggregate_methods[row["method"]]["EdgeHFTE_burst_ratio_pct_delta"].append(
                    pct_edge_hfte_burst
                )
                dataset_methods[dataset][row["method"]]["EdgeHFTE_burst_ratio_pct_delta"].append(
                    pct_edge_hfte_burst
                )
                sequence_bucket["EdgeHFTE_burst_ratio_pct_delta"].append(pct_edge_hfte_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["EdgeHFTE_burst_ratio_pct_delta"].append(
                        pct_edge_hfte_burst
                    )
                if run_bucket is not None:
                    run_bucket["EdgeHFTE_burst_ratio_pct_delta"].append(pct_edge_hfte_burst)
            if occl_fcd_burst_delta is not None:
                aggregate_methods[row["method"]]["OcclFCD_burst_ratio_delta"].append(
                    occl_fcd_burst_delta
                )
                dataset_methods[dataset][row["method"]]["OcclFCD_burst_ratio_delta"].append(
                    occl_fcd_burst_delta
                )
                sequence_bucket["OcclFCD_burst_ratio_delta"].append(occl_fcd_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_burst_ratio_delta"].append(
                        occl_fcd_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["OcclFCD_burst_ratio_delta"].append(occl_fcd_burst_delta)
            if pct_occl_fcd_burst is not None:
                aggregate_methods[row["method"]]["OcclFCD_burst_ratio_pct_delta"].append(
                    pct_occl_fcd_burst
                )
                dataset_methods[dataset][row["method"]]["OcclFCD_burst_ratio_pct_delta"].append(
                    pct_occl_fcd_burst
                )
                sequence_bucket["OcclFCD_burst_ratio_pct_delta"].append(pct_occl_fcd_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclFCD_burst_ratio_pct_delta"].append(
                        pct_occl_fcd_burst
                    )
                if run_bucket is not None:
                    run_bucket["OcclFCD_burst_ratio_pct_delta"].append(pct_occl_fcd_burst)
            if occl_hfte_burst_delta is not None:
                aggregate_methods[row["method"]]["OcclHFTE_burst_ratio_delta"].append(
                    occl_hfte_burst_delta
                )
                dataset_methods[dataset][row["method"]]["OcclHFTE_burst_ratio_delta"].append(
                    occl_hfte_burst_delta
                )
                sequence_bucket["OcclHFTE_burst_ratio_delta"].append(occl_hfte_burst_delta)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_burst_ratio_delta"].append(
                        occl_hfte_burst_delta
                    )
                if run_bucket is not None:
                    run_bucket["OcclHFTE_burst_ratio_delta"].append(occl_hfte_burst_delta)
            if pct_occl_hfte_burst is not None:
                aggregate_methods[row["method"]]["OcclHFTE_burst_ratio_pct_delta"].append(
                    pct_occl_hfte_burst
                )
                dataset_methods[dataset][row["method"]]["OcclHFTE_burst_ratio_pct_delta"].append(
                    pct_occl_hfte_burst
                )
                sequence_bucket["OcclHFTE_burst_ratio_pct_delta"].append(pct_occl_hfte_burst)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["OcclHFTE_burst_ratio_pct_delta"].append(
                        pct_occl_hfte_burst
                    )
                if run_bucket is not None:
                    run_bucket["OcclHFTE_burst_ratio_pct_delta"].append(pct_occl_hfte_burst)
            if tail_gain_pct is not None:
                aggregate_methods[row["method"]]["tail_gain_pct"].append(tail_gain_pct)
                dataset_methods[dataset][row["method"]]["tail_gain_pct"].append(tail_gain_pct)
                sequence_bucket["tail_gain_pct"].append(tail_gain_pct)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["tail_gain_pct"].append(
                        tail_gain_pct
                    )
                if run_bucket is not None:
                    run_bucket["tail_gain_pct"].append(tail_gain_pct)
            if occl_gain_pct is not None:
                aggregate_methods[row["method"]]["occl_gain_pct"].append(occl_gain_pct)
                dataset_methods[dataset][row["method"]]["occl_gain_pct"].append(
                    occl_gain_pct
                )
                sequence_bucket["occl_gain_pct"].append(occl_gain_pct)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]]["occl_gain_pct"].append(
                        occl_gain_pct
                    )
                if run_bucket is not None:
                    run_bucket["occl_gain_pct"].append(occl_gain_pct)
            if isinstance(edge_consistency_gain, float):
                aggregate_methods[row["method"]][EDGE_CONSISTENCY_FIELD].append(
                    edge_consistency_gain
                )
                dataset_methods[dataset][row["method"]][EDGE_CONSISTENCY_FIELD].append(
                    edge_consistency_gain
                )
                sequence_bucket[EDGE_CONSISTENCY_FIELD].append(edge_consistency_gain)
                if run_id in subset_manifest_runs:
                    manifest_methods[run_id][row["method"]][EDGE_CONSISTENCY_FIELD].append(
                        edge_consistency_gain
                    )
                if run_bucket is not None:
                    run_bucket[EDGE_CONSISTENCY_FIELD].append(edge_consistency_gain)

        sequence_summaries.append(
            {
                "dataset": dataset,
                "sequence": sequence,
                "run_id": run_id,
                "baseline_method": args.baseline_method,
                "baseline": {
                    "method": baseline_row["method"],
                    "method_label": baseline_row["method_label"],
                    "FCD_mean": baseline_row["FCD_mean"],
                    "FCD_p95": baseline_row.get("FCD_p95"),
                    "FCD_burst_ratio": baseline_row.get("FCD_burst_ratio"),
                    "HFTE_mean": baseline_row["HFTE_mean"],
                    "HFTE_p95": baseline_row.get("HFTE_p95"),
                    "HFTE_burst_ratio": baseline_row.get("HFTE_burst_ratio"),
                    "EdgeFCD_mean": baseline_row.get("EdgeFCD_mean"),
                    "EdgeFCD_p95": baseline_row.get("EdgeFCD_p95"),
                    "EdgeFCD_burst_ratio": baseline_row.get("EdgeFCD_burst_ratio"),
                    "EdgeHFTE_mean": baseline_row.get("EdgeHFTE_mean"),
                    "EdgeHFTE_p95": baseline_row.get("EdgeHFTE_p95"),
                    "EdgeHFTE_burst_ratio": baseline_row.get("EdgeHFTE_burst_ratio"),
                    "OcclFCD_mean": baseline_row.get("OcclFCD_mean"),
                    "OcclFCD_p95": baseline_row.get("OcclFCD_p95"),
                    "OcclFCD_burst_ratio": baseline_row.get("OcclFCD_burst_ratio"),
                    "OcclHFTE_mean": baseline_row.get("OcclHFTE_mean"),
                    "OcclHFTE_p95": baseline_row.get("OcclHFTE_p95"),
                    "OcclHFTE_burst_ratio": baseline_row.get("OcclHFTE_burst_ratio"),
                    EDGE_CONSISTENCY_FIELD: baseline_row.get(EDGE_CONSISTENCY_FIELD),
                    "frames": baseline_row["frames"],
                    "frame_pairs": baseline_row["frame_pairs"],
                },
                "methods": entry_methods,
            }
        )
        manifest_context = subset_manifest_runs.get(run_id)
        if manifest_context:
            sequence_summaries[-1]["subset_manifest"] = dict(manifest_context)
        run_sequence_pairs[run_id].add((dataset, sequence))

    coverage_ledger_entries: List[Dict[str, object]] = []
    for entry in sequence_summaries:
        dataset = entry.get("dataset")
        sequence = entry.get("sequence")
        run_id = entry.get("run_id")
        baseline_info = entry.get("baseline") or {}
        methods = entry.get("methods") or []
        manifest_info = entry.get("subset_manifest") or subset_manifest_runs.get(run_id) or {}
        method_names = sorted(
            {
                str(method.get("method"))
                for method in methods
                if method.get("method") not in (None, "")
            }
        )
        coverage_ledger_entries.append(
            {
                "dataset": dataset,
                "sequence": sequence,
                "run_id": run_id,
                "baseline_method": baseline_info.get("method"),
                "baseline_frames": baseline_info.get("frames"),
                "baseline_frame_pairs": baseline_info.get("frame_pairs"),
                "novel_method_count": len(method_names),
                "novel_methods": method_names,
                "has_manifest_metadata": bool(manifest_info),
                "manifest_uid": manifest_info.get("uid"),
                "manifest_path": manifest_info.get("path"),
                "manifest_hostname": manifest_info.get("hostname"),
                "manifest_tool": manifest_info.get("tool"),
                "manifest_created_at": manifest_info.get("created_at"),
                "manifest_verified": manifest_info.get("verified"),
                "manifest_hash_files": manifest_info.get("hash_files"),
                "manifest_verification_skip_hash": manifest_info.get("verification_skip_hash"),
            }
        )
    coverage_ledger_entries = sorted(
        coverage_ledger_entries,
        key=lambda entry: (
            entry.get("dataset") or "",
            entry.get("sequence") or "",
            entry.get("run_id") or "",
        ),
    )
    coverage_ledger_digest = hashlib.sha256(
        json.dumps(
            coverage_ledger_entries,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    provenance_bundle_components = {
        "analyzer_sha256": ANALYZER_SOURCE_SHA256,
        "coverage_ledger_sha256": coverage_ledger_digest,
        "manifest_gap_sha256": manifest_gap_digest,
        "filtered_row_sha256": filtered_row_digest,
        "total_row_count": len(all_rows),
        "filtered_row_count": len(filtered_rows),
    }
    provenance_bundle_sha256 = hashlib.sha256(
        json.dumps(
            provenance_bundle_components,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    def summarize_stats(stats: Dict[str, List[float]]) -> Dict[str, Optional[float]]:
        count_sources = [
            len(stats.get("FCD_delta", [])),
            len(stats.get("HFTE_delta", [])),
            len(stats.get("EdgeFCD_delta", [])),
            len(stats.get("EdgeHFTE_delta", [])),
            len(stats.get("OcclFCD_delta", [])),
            len(stats.get("OcclHFTE_delta", [])),
            len(stats.get("FCD_pct_delta", [])),
            len(stats.get("HFTE_pct_delta", [])),
            len(stats.get("EdgeFCD_pct_delta", [])),
            len(stats.get("EdgeHFTE_pct_delta", [])),
            len(stats.get("OcclFCD_pct_delta", [])),
            len(stats.get("OcclHFTE_pct_delta", [])),
            len(stats.get("FCD_p95_delta", [])),
            len(stats.get("FCD_p95_pct_delta", [])),
            len(stats.get("HFTE_p95_delta", [])),
            len(stats.get("HFTE_p95_pct_delta", [])),
            len(stats.get("EdgeFCD_p95_delta", [])),
            len(stats.get("EdgeFCD_p95_pct_delta", [])),
            len(stats.get("EdgeHFTE_p95_delta", [])),
            len(stats.get("EdgeHFTE_p95_pct_delta", [])),
            len(stats.get("OcclFCD_p95_delta", [])),
            len(stats.get("OcclFCD_p95_pct_delta", [])),
            len(stats.get("OcclHFTE_p95_delta", [])),
            len(stats.get("OcclHFTE_p95_pct_delta", [])),
            len(stats.get("FCD_burst_ratio_delta", [])),
            len(stats.get("FCD_burst_ratio_pct_delta", [])),
            len(stats.get("HFTE_burst_ratio_delta", [])),
            len(stats.get("HFTE_burst_ratio_pct_delta", [])),
            len(stats.get("EdgeFCD_burst_ratio_delta", [])),
            len(stats.get("EdgeFCD_burst_ratio_pct_delta", [])),
            len(stats.get("EdgeHFTE_burst_ratio_delta", [])),
            len(stats.get("EdgeHFTE_burst_ratio_pct_delta", [])),
            len(stats.get("OcclFCD_burst_ratio_delta", [])),
            len(stats.get("OcclFCD_burst_ratio_pct_delta", [])),
            len(stats.get("OcclHFTE_burst_ratio_delta", [])),
            len(stats.get("OcclHFTE_burst_ratio_pct_delta", [])),
            len(stats.get("tail_gain_pct", [])),
            len(stats.get("occl_gain_pct", [])),
            len(stats.get(EDGE_CONSISTENCY_FIELD, [])),
        ]
        return {
            "count": max(count_sources) if count_sources else 0,
            "FCD_delta_mean": safe_mean(stats.get("FCD_delta", [])),
            "FCD_pct_delta_mean": safe_mean(stats.get("FCD_pct_delta", [])),
            "HFTE_delta_mean": safe_mean(stats.get("HFTE_delta", [])),
            "HFTE_pct_delta_mean": safe_mean(stats.get("HFTE_pct_delta", [])),
            "EdgeFCD_delta_mean": safe_mean(stats.get("EdgeFCD_delta", [])),
            "EdgeFCD_pct_delta_mean": safe_mean(stats.get("EdgeFCD_pct_delta", [])),
            "EdgeHFTE_delta_mean": safe_mean(stats.get("EdgeHFTE_delta", [])),
            "EdgeHFTE_pct_delta_mean": safe_mean(stats.get("EdgeHFTE_pct_delta", [])),
            "OcclFCD_delta_mean": safe_mean(stats.get("OcclFCD_delta", [])),
            "OcclFCD_pct_delta_mean": safe_mean(stats.get("OcclFCD_pct_delta", [])),
            "OcclHFTE_delta_mean": safe_mean(stats.get("OcclHFTE_delta", [])),
            "OcclHFTE_pct_delta_mean": safe_mean(stats.get("OcclHFTE_pct_delta", [])),
            "FCD_p95_delta_mean": safe_mean(stats.get("FCD_p95_delta", [])),
            "FCD_p95_pct_delta_mean": safe_mean(stats.get("FCD_p95_pct_delta", [])),
            "HFTE_p95_delta_mean": safe_mean(stats.get("HFTE_p95_delta", [])),
            "HFTE_p95_pct_delta_mean": safe_mean(stats.get("HFTE_p95_pct_delta", [])),
            "EdgeFCD_p95_delta_mean": safe_mean(stats.get("EdgeFCD_p95_delta", [])),
            "EdgeFCD_p95_pct_delta_mean": safe_mean(
                stats.get("EdgeFCD_p95_pct_delta", [])
            ),
            "EdgeHFTE_p95_delta_mean": safe_mean(stats.get("EdgeHFTE_p95_delta", [])),
            "EdgeHFTE_p95_pct_delta_mean": safe_mean(
                stats.get("EdgeHFTE_p95_pct_delta", [])
            ),
            "OcclFCD_p95_delta_mean": safe_mean(stats.get("OcclFCD_p95_delta", [])),
            "OcclFCD_p95_pct_delta_mean": safe_mean(
                stats.get("OcclFCD_p95_pct_delta", [])
            ),
            "OcclHFTE_p95_delta_mean": safe_mean(stats.get("OcclHFTE_p95_delta", [])),
            "OcclHFTE_p95_pct_delta_mean": safe_mean(
                stats.get("OcclHFTE_p95_pct_delta", [])
            ),
            "FCD_burst_ratio_delta_mean": safe_mean(
                stats.get("FCD_burst_ratio_delta", [])
            ),
            "FCD_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("FCD_burst_ratio_pct_delta", [])
            ),
            "HFTE_burst_ratio_delta_mean": safe_mean(
                stats.get("HFTE_burst_ratio_delta", [])
            ),
            "HFTE_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("HFTE_burst_ratio_pct_delta", [])
            ),
            "EdgeFCD_burst_ratio_delta_mean": safe_mean(
                stats.get("EdgeFCD_burst_ratio_delta", [])
            ),
            "EdgeFCD_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("EdgeFCD_burst_ratio_pct_delta", [])
            ),
            "EdgeHFTE_burst_ratio_delta_mean": safe_mean(
                stats.get("EdgeHFTE_burst_ratio_delta", [])
            ),
            "EdgeHFTE_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("EdgeHFTE_burst_ratio_pct_delta", [])
            ),
            "OcclFCD_burst_ratio_delta_mean": safe_mean(
                stats.get("OcclFCD_burst_ratio_delta", [])
            ),
            "OcclFCD_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("OcclFCD_burst_ratio_pct_delta", [])
            ),
            "OcclHFTE_burst_ratio_delta_mean": safe_mean(
                stats.get("OcclHFTE_burst_ratio_delta", [])
            ),
            "OcclHFTE_burst_ratio_pct_delta_mean": safe_mean(
                stats.get("OcclHFTE_burst_ratio_pct_delta", [])
            ),
            "tail_gain_pct_mean": safe_mean(stats.get("tail_gain_pct", [])),
            "occl_gain_pct_mean": safe_mean(stats.get("occl_gain_pct", [])),
            EDGE_CONSISTENCY_FIELD + "_mean": safe_mean(
                stats.get(EDGE_CONSISTENCY_FIELD, [])
            ),
        }

    aggregate_summary = {
        method: summarize_stats(stats) for method, stats in aggregate_methods.items()
    }

    dataset_aggregates = {
        dataset: {method: summarize_stats(stats) for method, stats in methods.items()}
        for dataset, methods in dataset_methods.items()
    }
    sequence_aggregates = {
        dataset: {
            sequence: {
                method: summarize_stats(stats) for method, stats in methods.items()
            }
            for sequence, methods in sequences.items()
        }
        for dataset, sequences in sequence_methods.items()
    }
    manifest_aggregates = {
        run_id: {
            "manifest": subset_manifest_runs.get(run_id, {}),
            "methods": {
                method: summarize_stats(stats) for method, stats in methods.items()
            },
        }
        for run_id, methods in manifest_methods.items()
    }
    run_method_aggregates = {
        run_id: {
            "manifest": subset_manifest_runs.get(run_id, {}),
            "methods": {
                method: summarize_stats(stats) for method, stats in methods.items()
            },
        }
        for run_id, methods in run_methods.items()
    }

    subset_manifest_runs_filtered = {
        run_id: manifest
        for run_id, manifest in subset_manifest_runs.items()
        if run_id in filtered_run_ids
    }
    sequence_overlap_tracker: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    for run_id, manifest in subset_manifest_runs_filtered.items():
        for dataset, sequence in sorted(run_sequence_pairs.get(run_id, set())):
            sequence_overlap_tracker[(dataset, sequence)].add(run_id)
    manifest_sequence_overlaps = [
        {
            "dataset": dataset,
            "sequence": sequence,
            "run_ids": sorted(run_ids),
        }
        for (dataset, sequence), run_ids in sequence_overlap_tracker.items()
        if len(run_ids) > 1
    ]
    manifest_sequence_overlaps.sort(key=lambda item: (item["dataset"], item["sequence"]))
    if args.require_unique_manifest_sequences and manifest_sequence_overlaps:
        overlap_desc = "; ".join(
            f"{entry['dataset']}/{entry['sequence']} -> {', '.join(entry['run_ids'])}"
            for entry in manifest_sequence_overlaps
        )
        raise ValueError(
            "Detected overlapping dataset/sequence pairs across filtered manifests: "
            + overlap_desc
        )
    manifest_provenance: List[Dict[str, object]] = []
    for run_id, manifest in sorted(subset_manifest_runs_filtered.items()):
        sequences = [
            {"dataset": ds, "sequence": seq}
            for ds, seq in sorted(run_sequence_pairs.get(run_id, set()))
        ]
        manifest_methods = manifest_aggregates.get(run_id, {}).get("methods", {})
        manifest_provenance.append(
            {
                "run_id": run_id,
                "manifest": dict(manifest),
                "sequences": sequences,
                "methods": manifest_methods,
            }
        )
    method_provenance_map: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for entry in sequence_summaries:
        dataset = entry.get("dataset")
        sequence = entry.get("sequence")
        run_id = entry.get("run_id")
        baseline_info = entry.get("baseline") or {}
        manifest_info = entry.get("subset_manifest") or subset_manifest_runs.get(run_id) or {}
        for method_entry in entry.get("methods") or []:
            method_name = method_entry.get("method")
            if not method_name:
                continue
            method_provenance_map[method_name].append(
                {
                    "dataset": dataset,
                    "sequence": sequence,
                    "run_id": run_id,
                    "manifest": dict(manifest_info) if manifest_info else {},
                    "method": method_entry.get("method"),
                    "method_label": method_entry.get("method_label"),
                    "FCD_mean": method_entry.get("FCD_mean"),
                    "FCD_delta": method_entry.get("FCD_delta"),
                    "FCD_pct_delta": method_entry.get("FCD_pct_delta"),
                    "FCD_p95": method_entry.get("FCD_p95"),
                    "FCD_p95_delta": method_entry.get("FCD_p95_delta"),
                    "FCD_p95_pct_delta": method_entry.get("FCD_p95_pct_delta"),
                    "FCD_burst_ratio": method_entry.get("FCD_burst_ratio"),
                    "FCD_burst_ratio_delta": method_entry.get("FCD_burst_ratio_delta"),
                    "FCD_burst_ratio_pct_delta": method_entry.get("FCD_burst_ratio_pct_delta"),
                    "HFTE_mean": method_entry.get("HFTE_mean"),
                    "HFTE_delta": method_entry.get("HFTE_delta"),
                    "HFTE_pct_delta": method_entry.get("HFTE_pct_delta"),
                    "HFTE_p95": method_entry.get("HFTE_p95"),
                    "HFTE_p95_delta": method_entry.get("HFTE_p95_delta"),
                    "HFTE_p95_pct_delta": method_entry.get("HFTE_p95_pct_delta"),
                    "HFTE_burst_ratio": method_entry.get("HFTE_burst_ratio"),
                    "HFTE_burst_ratio_delta": method_entry.get("HFTE_burst_ratio_delta"),
                    "HFTE_burst_ratio_pct_delta": method_entry.get(
                        "HFTE_burst_ratio_pct_delta"
                    ),
                    "EdgeFCD_mean": method_entry.get("EdgeFCD_mean"),
                    "EdgeFCD_delta": method_entry.get("EdgeFCD_delta"),
                    "EdgeFCD_pct_delta": method_entry.get("EdgeFCD_pct_delta"),
                    "EdgeFCD_p95": method_entry.get("EdgeFCD_p95"),
                    "EdgeFCD_p95_delta": method_entry.get("EdgeFCD_p95_delta"),
                    "EdgeFCD_p95_pct_delta": method_entry.get("EdgeFCD_p95_pct_delta"),
                    "EdgeFCD_burst_ratio": method_entry.get("EdgeFCD_burst_ratio"),
                    "EdgeFCD_burst_ratio_delta": method_entry.get(
                        "EdgeFCD_burst_ratio_delta"
                    ),
                    "EdgeFCD_burst_ratio_pct_delta": method_entry.get(
                        "EdgeFCD_burst_ratio_pct_delta"
                    ),
                    "EdgeHFTE_mean": method_entry.get("EdgeHFTE_mean"),
                    "EdgeHFTE_delta": method_entry.get("EdgeHFTE_delta"),
                    "EdgeHFTE_pct_delta": method_entry.get("EdgeHFTE_pct_delta"),
                    "EdgeHFTE_p95": method_entry.get("EdgeHFTE_p95"),
                    "EdgeHFTE_p95_delta": method_entry.get("EdgeHFTE_p95_delta"),
                    "EdgeHFTE_p95_pct_delta": method_entry.get("EdgeHFTE_p95_pct_delta"),
                    "EdgeHFTE_burst_ratio": method_entry.get("EdgeHFTE_burst_ratio"),
                    "EdgeHFTE_burst_ratio_delta": method_entry.get(
                        "EdgeHFTE_burst_ratio_delta"
                    ),
                    "EdgeHFTE_burst_ratio_pct_delta": method_entry.get(
                        "EdgeHFTE_burst_ratio_pct_delta"
                    ),
                    "OcclFCD_mean": method_entry.get("OcclFCD_mean"),
                    "OcclFCD_delta": method_entry.get("OcclFCD_delta"),
                    "OcclFCD_pct_delta": method_entry.get("OcclFCD_pct_delta"),
                    "OcclFCD_p95": method_entry.get("OcclFCD_p95"),
                    "OcclFCD_p95_delta": method_entry.get("OcclFCD_p95_delta"),
                    "OcclFCD_p95_pct_delta": method_entry.get("OcclFCD_p95_pct_delta"),
                    "OcclFCD_burst_ratio": method_entry.get("OcclFCD_burst_ratio"),
                    "OcclFCD_burst_ratio_delta": method_entry.get(
                        "OcclFCD_burst_ratio_delta"
                    ),
                    "OcclFCD_burst_ratio_pct_delta": method_entry.get(
                        "OcclFCD_burst_ratio_pct_delta"
                    ),
                    "OcclHFTE_mean": method_entry.get("OcclHFTE_mean"),
                    "OcclHFTE_delta": method_entry.get("OcclHFTE_delta"),
                    "OcclHFTE_pct_delta": method_entry.get("OcclHFTE_pct_delta"),
                    "OcclHFTE_p95": method_entry.get("OcclHFTE_p95"),
                    "OcclHFTE_p95_delta": method_entry.get("OcclHFTE_p95_delta"),
                    "OcclHFTE_p95_pct_delta": method_entry.get("OcclHFTE_p95_pct_delta"),
                    "OcclHFTE_burst_ratio": method_entry.get("OcclHFTE_burst_ratio"),
                    "OcclHFTE_burst_ratio_delta": method_entry.get(
                        "OcclHFTE_burst_ratio_delta"
                    ),
                    "OcclHFTE_burst_ratio_pct_delta": method_entry.get(
                        "OcclHFTE_burst_ratio_pct_delta"
                    ),
                    "tail_gain_pct": method_entry.get("tail_gain_pct"),
                    "occl_gain_pct": method_entry.get("occl_gain_pct"),
                    EDGE_CONSISTENCY_FIELD: method_entry.get(EDGE_CONSISTENCY_FIELD),
                    "frames": method_entry.get("frames"),
                    "frame_pairs": method_entry.get("frame_pairs"),
                    "baseline_method": baseline_info.get("method"),
                    "baseline_method_label": baseline_info.get("method_label"),
                    "baseline_FCD_mean": baseline_info.get("FCD_mean"),
                    "baseline_FCD_p95": baseline_info.get("FCD_p95"),
                    "baseline_FCD_burst_ratio": baseline_info.get("FCD_burst_ratio"),
                    "baseline_HFTE_mean": baseline_info.get("HFTE_mean"),
                    "baseline_HFTE_p95": baseline_info.get("HFTE_p95"),
                    "baseline_HFTE_burst_ratio": baseline_info.get("HFTE_burst_ratio"),
                    "baseline_EdgeFCD_mean": baseline_info.get("EdgeFCD_mean"),
                    "baseline_EdgeFCD_p95": baseline_info.get("EdgeFCD_p95"),
                    "baseline_EdgeFCD_burst_ratio": baseline_info.get(
                        "EdgeFCD_burst_ratio"
                    ),
                    "baseline_EdgeHFTE_mean": baseline_info.get("EdgeHFTE_mean"),
                    "baseline_EdgeHFTE_p95": baseline_info.get("EdgeHFTE_p95"),
                    "baseline_EdgeHFTE_burst_ratio": baseline_info.get(
                        "EdgeHFTE_burst_ratio"
                    ),
                    "baseline_OcclFCD_mean": baseline_info.get("OcclFCD_mean"),
                    "baseline_OcclFCD_p95": baseline_info.get("OcclFCD_p95"),
                    "baseline_OcclFCD_burst_ratio": baseline_info.get(
                        "OcclFCD_burst_ratio"
                    ),
                    "baseline_OcclHFTE_mean": baseline_info.get("OcclHFTE_mean"),
                    "baseline_OcclHFTE_p95": baseline_info.get("OcclHFTE_p95"),
                    "baseline_OcclHFTE_burst_ratio": baseline_info.get(
                        "OcclHFTE_burst_ratio"
                    ),
                    f"baseline_{EDGE_CONSISTENCY_FIELD}": baseline_info.get(
                        EDGE_CONSISTENCY_FIELD
                    ),
                    "baseline_frames": baseline_info.get("frames"),
                    "baseline_frame_pairs": baseline_info.get("frame_pairs"),
                }
            )
    method_provenance = [
        {"method": method, "records": records}
        for method, records in sorted(method_provenance_map.items())
    ]
    filtered_runs_missing_manifest = sorted(
        run_id for run_id in filtered_run_ids if run_id not in subset_manifest_runs
    )
    filtered_unverified_runs = sorted(
        run_id for run_id in filtered_run_ids if run_id in unverified_manifest_runs
    )
    filtered_hashless_runs = sorted(
        run_id for run_id in filtered_run_ids if run_id in hashless_manifest_runs
    )

    def _sorted_rejections(code: str) -> List[str]:
        return sorted(filter_rejections.get(code, set()))

    filtered_runs_missing_created_at = _sorted_rejections("manifest_created_at_missing")
    filtered_runs_before_created_window = _sorted_rejections("manifest_created_before_window")
    filtered_runs_after_created_window = _sorted_rejections("manifest_created_after_window")
    filtered_runs_missing_manifest_requirement = _sorted_rejections("missing_manifest")
    filtered_runs_unverified_manifest = _sorted_rejections("unverified_manifest")
    filtered_runs_missing_manifest_hash = _sorted_rejections("manifest_missing_hash")
    filtered_runs_manifest_meta_include = _sorted_rejections("include_manifest_meta")
    filtered_runs_manifest_meta_exclude = _sorted_rejections("exclude_manifest_meta")
    filtered_runs_manifest_uid_include = _sorted_rejections("manifest_uid_include")
    filtered_runs_manifest_uid_exclude = _sorted_rejections("manifest_uid_exclude")
    filtered_runs_manifest_path_include = _sorted_rejections("manifest_path_include")
    filtered_runs_manifest_path_exclude = _sorted_rejections("manifest_path_exclude")
    filtered_runs_manifest_path_pat_include = _sorted_rejections("manifest_path_pat_include")
    filtered_runs_manifest_path_pat_exclude = _sorted_rejections("manifest_path_pat_exclude")
    filtered_runs_method_include = _sorted_rejections("method_include")
    filtered_runs_method_exclude = _sorted_rejections("method_exclude")
    filtered_runs_method_pattern_include = _sorted_rejections("method_pattern_include")
    filtered_runs_method_pattern_exclude = _sorted_rejections("method_pattern_exclude")
    filtered_runs_run_id_include = _sorted_rejections("run_id_include")
    filtered_runs_run_id_exclude = _sorted_rejections("run_id_exclude")
    filtered_runs_run_id_pattern_include = _sorted_rejections("run_id_pattern_include")
    filtered_runs_run_id_pattern_exclude = _sorted_rejections("run_id_pattern_exclude")
    filtered_row_reason_counts = sorted(
        [
            {
                "reason": reason,
                "row_count": count,
                "identifier_count": len(filter_rejections.get(reason, set())),
            }
            for reason, count in filter_rejection_counts.items()
        ],
        key=lambda entry: entry["row_count"],
        reverse=True,
    )
    manifest_coverage_records = []
    for run_id in sorted(filtered_run_ids):
        manifest = subset_manifest_runs.get(run_id)
        dataset_sequence_pairs = sorted(run_sequence_pairs.get(run_id, set()))
        manifest_coverage_records.append(
            {
                "run_id": run_id,
                "dataset_sequence_count": len(dataset_sequence_pairs),
                "dataset_sequences": [
                    {"dataset": dataset, "sequence": sequence}
                    for dataset, sequence in dataset_sequence_pairs
                ],
                "has_manifest": run_id not in filtered_runs_missing_manifest,
                "missing_manifest": run_id in filtered_runs_missing_manifest,
                "has_verified_manifest": run_id not in filtered_unverified_runs,
                "missing_verified_manifest": run_id in filtered_unverified_runs,
                "has_manifest_hash": run_id not in filtered_hashless_runs,
                "missing_manifest_hash": run_id in filtered_hashless_runs,
                "manifest": manifest,
            }
        )

    tail_alert_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_method": args.baseline_method,
        "thresholds": tail_alert_thresholds,
        "alert_count": len(tail_alerts),
        "alerts": tail_alerts,
    }

    summary = {
        "inputs": [str(p) for p in inputs],
        "input_fingerprints": input_fingerprints,
        "input_fingerprint_map": input_fingerprint_map,
        "analyzer_source_path": str(ANALYZER_SOURCE_PATH),
        "analyzer_sha256": ANALYZER_SOURCE_SHA256,
        "baseline_method": args.baseline_method,
        "sequence_summaries": sequence_summaries,
        "coverage_ledger": coverage_ledger_entries,
        "coverage_ledger_sha256": coverage_ledger_digest,
        "provenance_bundle_components": provenance_bundle_components,
        "provenance_bundle_sha256": provenance_bundle_sha256,
        "method_aggregates": aggregate_summary,
        "dataset_method_aggregates": dataset_aggregates,
        "sequence_method_aggregates": sequence_aggregates,
        "manifest_method_aggregates": manifest_aggregates,
        "run_method_aggregates": run_method_aggregates,
        "manifest_provenance": manifest_provenance,
        "method_provenance": method_provenance,
        "missing_baseline_groups": missing_baselines,
        "filtered_row_count": len(filtered_rows),
        "total_row_count": len(all_rows),
        "filtered_row_sha256": filtered_row_digest,
        "tail_alert_thresholds": tail_alert_thresholds,
        "tail_alert_report": tail_alert_report,
        "tail_alert_count": len(tail_alerts),
        "subset_manifest_runs": subset_manifest_runs,
        "subset_manifest_runs_filtered": subset_manifest_runs_filtered,
        "runs_missing_subset_manifest": runs_missing_manifest,
        "filtered_runs_missing_subset_manifest": filtered_runs_missing_manifest,
        "unverified_subset_manifest_runs": sorted(unverified_manifest_runs),
        "filtered_unverified_subset_manifest_runs": filtered_unverified_runs,
        "subset_manifest_runs_missing_hash_check": sorted(hashless_manifest_runs),
        "filtered_subset_manifest_runs_missing_hash_check": filtered_hashless_runs,
        "filtered_runs_missing_manifest_created_at": filtered_runs_missing_created_at,
        "filtered_runs_before_manifest_created_window": filtered_runs_before_created_window,
        "filtered_runs_after_manifest_created_window": filtered_runs_after_created_window,
        "filtered_runs_missing_manifest_requirement": filtered_runs_missing_manifest_requirement,
        "filtered_runs_unverified_manifest_requirement": filtered_runs_unverified_manifest,
        "filtered_runs_missing_manifest_hash_requirement": filtered_runs_missing_manifest_hash,
        "filtered_runs_manifest_meta_include": filtered_runs_manifest_meta_include,
        "filtered_runs_manifest_meta_exclude": filtered_runs_manifest_meta_exclude,
        "filtered_runs_manifest_uid_include": filtered_runs_manifest_uid_include,
        "filtered_runs_manifest_uid_exclude": filtered_runs_manifest_uid_exclude,
        "filtered_runs_manifest_path_include": filtered_runs_manifest_path_include,
        "filtered_runs_manifest_path_exclude": filtered_runs_manifest_path_exclude,
        "filtered_runs_manifest_path_pattern_include": filtered_runs_manifest_path_pat_include,
        "filtered_runs_manifest_path_pattern_exclude": filtered_runs_manifest_path_pat_exclude,
        "filtered_runs_method_include": filtered_runs_method_include,
        "filtered_runs_method_exclude": filtered_runs_method_exclude,
        "filtered_runs_method_pattern_include": filtered_runs_method_pattern_include,
        "filtered_runs_method_pattern_exclude": filtered_runs_method_pattern_exclude,
        "filtered_runs_run_id_include": filtered_runs_run_id_include,
        "filtered_runs_run_id_exclude": filtered_runs_run_id_exclude,
        "filtered_runs_run_id_pattern_include": filtered_runs_run_id_pattern_include,
        "filtered_runs_run_id_pattern_exclude": filtered_runs_run_id_pattern_exclude,
        "manifest_sequence_overlaps": manifest_sequence_overlaps,
        "filtered_row_rejections": filtered_row_audit,
        "filtered_row_reason_counts": filtered_row_reason_counts,
        "manifest_gap_records": manifest_gap_records,
        "manifest_gap_reason_counts": manifest_gap_reason_counts,
        "manifest_gap_sha256": manifest_gap_digest,
        "manifest_coverage_records": manifest_coverage_records,
    }
    summary["summary_sha256"] = _compute_summary_sha256(summary)
    return summary


def write_input_digests_csv(summary: Dict[str, object], path: Path) -> None:
    fingerprints = summary.get("input_fingerprints") or []
    fieldnames = ["path", "resolved_path", "name", "size_bytes", "modified_at", "sha256"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in fingerprints:
            row = {field: entry.get(field) for field in fieldnames}
            writer.writerow(row)


def write_manifest_report_csv(summary: Dict[str, object], path: Path) -> None:
    manifest_aggs = summary.get("manifest_method_aggregates") or {}
    rows: List[Dict[str, object]] = []
    manifest_fields: set[str] = set()
    for run_id, data in manifest_aggs.items():
        manifest_info = data.get("manifest") or {}
        flat_manifest = _flatten_manifest_info(manifest_info)
        manifest_fields.update(flat_manifest.keys())
        methods = data.get("methods") or {}
        for method, stats in methods.items():
            row: Dict[str, object] = {
                "run_id": run_id,
                "method": method,
                "samples": stats.get("count"),
                "FCD_delta_mean": stats.get("FCD_delta_mean"),
                "FCD_pct_delta_mean": stats.get("FCD_pct_delta_mean"),
                "HFTE_delta_mean": stats.get("HFTE_delta_mean"),
                "HFTE_pct_delta_mean": stats.get("HFTE_pct_delta_mean"),
                "EdgeFCD_delta_mean": stats.get("EdgeFCD_delta_mean"),
                "EdgeFCD_pct_delta_mean": stats.get("EdgeFCD_pct_delta_mean"),
                "EdgeHFTE_delta_mean": stats.get("EdgeHFTE_delta_mean"),
                "EdgeHFTE_pct_delta_mean": stats.get("EdgeHFTE_pct_delta_mean"),
                "OcclFCD_delta_mean": stats.get("OcclFCD_delta_mean"),
                "OcclFCD_pct_delta_mean": stats.get("OcclFCD_pct_delta_mean"),
                "OcclHFTE_delta_mean": stats.get("OcclHFTE_delta_mean"),
                "OcclHFTE_pct_delta_mean": stats.get("OcclHFTE_pct_delta_mean"),
                "FCD_p95_delta_mean": stats.get("FCD_p95_delta_mean"),
                "FCD_p95_pct_delta_mean": stats.get("FCD_p95_pct_delta_mean"),
                "HFTE_p95_delta_mean": stats.get("HFTE_p95_delta_mean"),
                "HFTE_p95_pct_delta_mean": stats.get("HFTE_p95_pct_delta_mean"),
                "EdgeFCD_p95_delta_mean": stats.get("EdgeFCD_p95_delta_mean"),
                "EdgeFCD_p95_pct_delta_mean": stats.get("EdgeFCD_p95_pct_delta_mean"),
                "EdgeHFTE_p95_delta_mean": stats.get("EdgeHFTE_p95_delta_mean"),
                "EdgeHFTE_p95_pct_delta_mean": stats.get("EdgeHFTE_p95_pct_delta_mean"),
                "OcclFCD_p95_delta_mean": stats.get("OcclFCD_p95_delta_mean"),
                "OcclFCD_p95_pct_delta_mean": stats.get("OcclFCD_p95_pct_delta_mean"),
                "OcclHFTE_p95_delta_mean": stats.get("OcclHFTE_p95_delta_mean"),
                "OcclHFTE_p95_pct_delta_mean": stats.get("OcclHFTE_p95_pct_delta_mean"),
                "FCD_burst_ratio_delta_mean": stats.get("FCD_burst_ratio_delta_mean"),
                "FCD_burst_ratio_pct_delta_mean": stats.get(
                    "FCD_burst_ratio_pct_delta_mean"
                ),
                "HFTE_burst_ratio_delta_mean": stats.get("HFTE_burst_ratio_delta_mean"),
                "HFTE_burst_ratio_pct_delta_mean": stats.get(
                    "HFTE_burst_ratio_pct_delta_mean"
                ),
                "EdgeFCD_burst_ratio_delta_mean": stats.get(
                    "EdgeFCD_burst_ratio_delta_mean"
                ),
                "EdgeFCD_burst_ratio_pct_delta_mean": stats.get(
                    "EdgeFCD_burst_ratio_pct_delta_mean"
                ),
                "EdgeHFTE_burst_ratio_delta_mean": stats.get(
                    "EdgeHFTE_burst_ratio_delta_mean"
                ),
                "EdgeHFTE_burst_ratio_pct_delta_mean": stats.get(
                    "EdgeHFTE_burst_ratio_pct_delta_mean"
                ),
                "OcclFCD_burst_ratio_delta_mean": stats.get(
                    "OcclFCD_burst_ratio_delta_mean"
                ),
                "OcclFCD_burst_ratio_pct_delta_mean": stats.get(
                    "OcclFCD_burst_ratio_pct_delta_mean"
                ),
                "OcclHFTE_burst_ratio_delta_mean": stats.get(
                    "OcclHFTE_burst_ratio_delta_mean"
                ),
                "OcclHFTE_burst_ratio_pct_delta_mean": stats.get(
                    "OcclHFTE_burst_ratio_pct_delta_mean"
                ),
                "tail_gain_pct_mean": stats.get("tail_gain_pct_mean"),
                "occl_gain_pct_mean": stats.get("occl_gain_pct_mean"),
                EDGE_CONSISTENCY_FIELD + "_mean": stats.get(
                    EDGE_CONSISTENCY_FIELD + "_mean"
                ),
            }
            for key, value in flat_manifest.items():
                row[f"manifest.{key}"] = value
            rows.append(row)
    manifest_columns = [f"manifest.{key}" for key in sorted(manifest_fields)]
    fieldnames = [
        "run_id",
        "method",
        "samples",
        "FCD_delta_mean",
        "FCD_pct_delta_mean",
        "HFTE_delta_mean",
        "HFTE_pct_delta_mean",
        "EdgeFCD_delta_mean",
        "EdgeFCD_pct_delta_mean",
        "EdgeHFTE_delta_mean",
        "EdgeHFTE_pct_delta_mean",
        "OcclFCD_delta_mean",
        "OcclFCD_pct_delta_mean",
        "OcclHFTE_delta_mean",
        "OcclHFTE_pct_delta_mean",
        "FCD_p95_delta_mean",
        "FCD_p95_pct_delta_mean",
        "HFTE_p95_delta_mean",
        "HFTE_p95_pct_delta_mean",
        "EdgeFCD_p95_delta_mean",
        "EdgeFCD_p95_pct_delta_mean",
        "EdgeHFTE_p95_delta_mean",
        "EdgeHFTE_p95_pct_delta_mean",
        "OcclFCD_p95_delta_mean",
        "OcclFCD_p95_pct_delta_mean",
        "OcclHFTE_p95_delta_mean",
        "OcclHFTE_p95_pct_delta_mean",
        "FCD_burst_ratio_delta_mean",
        "FCD_burst_ratio_pct_delta_mean",
        "HFTE_burst_ratio_delta_mean",
        "HFTE_burst_ratio_pct_delta_mean",
        "EdgeFCD_burst_ratio_delta_mean",
        "EdgeFCD_burst_ratio_pct_delta_mean",
        "EdgeHFTE_burst_ratio_delta_mean",
        "EdgeHFTE_burst_ratio_pct_delta_mean",
        "OcclFCD_burst_ratio_delta_mean",
        "OcclFCD_burst_ratio_pct_delta_mean",
        "OcclHFTE_burst_ratio_delta_mean",
        "OcclHFTE_burst_ratio_pct_delta_mean",
        "tail_gain_pct_mean",
        "occl_gain_pct_mean",
        EDGE_CONSISTENCY_FIELD + "_mean",
    ] + manifest_columns
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_sequence_provenance_csv(summary: Dict[str, object], path: Path) -> None:
    sequences = summary.get("sequence_summaries") or []
    rows: List[Dict[str, object]] = []
    manifest_fields: set[str] = set()

    for entry in sequences:
        dataset = entry.get("dataset")
        sequence = entry.get("sequence")
        run_id = entry.get("run_id")
        baseline = entry.get("baseline") or {}
        manifest_flat = _flatten_manifest_info(entry.get("subset_manifest") or {})
        manifest_fields.update(manifest_flat.keys())

        def _append_row(method_entry: Dict[str, object], role: str) -> None:
            row: Dict[str, object] = {
                "dataset": dataset,
                "sequence": sequence,
                "run_id": run_id,
                "method": method_entry.get("method"),
                "method_label": method_entry.get("method_label"),
                "method_role": role,
                "FCD_mean": method_entry.get("FCD_mean"),
                "FCD_delta": method_entry.get("FCD_delta"),
                "FCD_pct_delta": method_entry.get("FCD_pct_delta"),
                "FCD_p95": method_entry.get("FCD_p95"),
                "FCD_p95_delta": method_entry.get("FCD_p95_delta"),
                "FCD_p95_pct_delta": method_entry.get("FCD_p95_pct_delta"),
                "FCD_burst_ratio": method_entry.get("FCD_burst_ratio"),
                "FCD_burst_ratio_delta": method_entry.get("FCD_burst_ratio_delta"),
                "FCD_burst_ratio_pct_delta": method_entry.get(
                    "FCD_burst_ratio_pct_delta"
                ),
                "HFTE_mean": method_entry.get("HFTE_mean"),
                "HFTE_delta": method_entry.get("HFTE_delta"),
                "HFTE_pct_delta": method_entry.get("HFTE_pct_delta"),
                "HFTE_p95": method_entry.get("HFTE_p95"),
                "HFTE_p95_delta": method_entry.get("HFTE_p95_delta"),
                "HFTE_p95_pct_delta": method_entry.get("HFTE_p95_pct_delta"),
                "HFTE_burst_ratio": method_entry.get("HFTE_burst_ratio"),
                "HFTE_burst_ratio_delta": method_entry.get("HFTE_burst_ratio_delta"),
                "HFTE_burst_ratio_pct_delta": method_entry.get(
                    "HFTE_burst_ratio_pct_delta"
                ),
                "EdgeFCD_mean": method_entry.get("EdgeFCD_mean"),
                "EdgeFCD_delta": method_entry.get("EdgeFCD_delta"),
                "EdgeFCD_pct_delta": method_entry.get("EdgeFCD_pct_delta"),
                "EdgeFCD_p95": method_entry.get("EdgeFCD_p95"),
                "EdgeFCD_p95_delta": method_entry.get("EdgeFCD_p95_delta"),
                "EdgeFCD_p95_pct_delta": method_entry.get("EdgeFCD_p95_pct_delta"),
                "EdgeFCD_burst_ratio": method_entry.get("EdgeFCD_burst_ratio"),
                "EdgeFCD_burst_ratio_delta": method_entry.get("EdgeFCD_burst_ratio_delta"),
                "EdgeFCD_burst_ratio_pct_delta": method_entry.get(
                    "EdgeFCD_burst_ratio_pct_delta"
                ),
                "EdgeHFTE_mean": method_entry.get("EdgeHFTE_mean"),
                "EdgeHFTE_delta": method_entry.get("EdgeHFTE_delta"),
                "EdgeHFTE_pct_delta": method_entry.get("EdgeHFTE_pct_delta"),
                "EdgeHFTE_p95": method_entry.get("EdgeHFTE_p95"),
                "EdgeHFTE_p95_delta": method_entry.get("EdgeHFTE_p95_delta"),
                "EdgeHFTE_p95_pct_delta": method_entry.get("EdgeHFTE_p95_pct_delta"),
                "EdgeHFTE_burst_ratio": method_entry.get("EdgeHFTE_burst_ratio"),
                "EdgeHFTE_burst_ratio_delta": method_entry.get("EdgeHFTE_burst_ratio_delta"),
                "EdgeHFTE_burst_ratio_pct_delta": method_entry.get(
                    "EdgeHFTE_burst_ratio_pct_delta"
                ),
                "OcclFCD_mean": method_entry.get("OcclFCD_mean"),
                "OcclFCD_delta": method_entry.get("OcclFCD_delta"),
                "OcclFCD_pct_delta": method_entry.get("OcclFCD_pct_delta"),
                "OcclFCD_p95": method_entry.get("OcclFCD_p95"),
                "OcclFCD_p95_delta": method_entry.get("OcclFCD_p95_delta"),
                "OcclFCD_p95_pct_delta": method_entry.get("OcclFCD_p95_pct_delta"),
                "OcclFCD_burst_ratio": method_entry.get("OcclFCD_burst_ratio"),
                "OcclFCD_burst_ratio_delta": method_entry.get("OcclFCD_burst_ratio_delta"),
                "OcclFCD_burst_ratio_pct_delta": method_entry.get(
                    "OcclFCD_burst_ratio_pct_delta"
                ),
                "OcclHFTE_mean": method_entry.get("OcclHFTE_mean"),
                "OcclHFTE_delta": method_entry.get("OcclHFTE_delta"),
                "OcclHFTE_pct_delta": method_entry.get("OcclHFTE_pct_delta"),
                "OcclHFTE_p95": method_entry.get("OcclHFTE_p95"),
                "OcclHFTE_p95_delta": method_entry.get("OcclHFTE_p95_delta"),
                "OcclHFTE_p95_pct_delta": method_entry.get("OcclHFTE_p95_pct_delta"),
                "OcclHFTE_burst_ratio": method_entry.get("OcclHFTE_burst_ratio"),
                "OcclHFTE_burst_ratio_delta": method_entry.get("OcclHFTE_burst_ratio_delta"),
                "OcclHFTE_burst_ratio_pct_delta": method_entry.get(
                    "OcclHFTE_burst_ratio_pct_delta"
                ),
                "tail_gain_pct": method_entry.get("tail_gain_pct"),
                "occl_gain_pct": method_entry.get("occl_gain_pct"),
                EDGE_CONSISTENCY_FIELD: method_entry.get(EDGE_CONSISTENCY_FIELD),
                "frames": method_entry.get("frames"),
                "frame_pairs": method_entry.get("frame_pairs"),
                "baseline_method": baseline.get("method"),
                "baseline_method_label": baseline.get("method_label"),
                "baseline_FCD_mean": baseline.get("FCD_mean"),
                "baseline_FCD_p95": baseline.get("FCD_p95"),
                "baseline_FCD_burst_ratio": baseline.get("FCD_burst_ratio"),
                "baseline_HFTE_mean": baseline.get("HFTE_mean"),
                "baseline_HFTE_p95": baseline.get("HFTE_p95"),
                "baseline_HFTE_burst_ratio": baseline.get("HFTE_burst_ratio"),
                "baseline_EdgeFCD_mean": baseline.get("EdgeFCD_mean"),
                "baseline_EdgeFCD_p95": baseline.get("EdgeFCD_p95"),
                "baseline_EdgeFCD_burst_ratio": baseline.get("EdgeFCD_burst_ratio"),
                "baseline_EdgeHFTE_mean": baseline.get("EdgeHFTE_mean"),
                "baseline_EdgeHFTE_p95": baseline.get("EdgeHFTE_p95"),
                "baseline_EdgeHFTE_burst_ratio": baseline.get("EdgeHFTE_burst_ratio"),
                "baseline_OcclFCD_mean": baseline.get("OcclFCD_mean"),
                "baseline_OcclFCD_p95": baseline.get("OcclFCD_p95"),
                "baseline_OcclFCD_burst_ratio": baseline.get("OcclFCD_burst_ratio"),
                "baseline_OcclHFTE_mean": baseline.get("OcclHFTE_mean"),
                "baseline_OcclHFTE_p95": baseline.get("OcclHFTE_p95"),
                "baseline_OcclHFTE_burst_ratio": baseline.get("OcclHFTE_burst_ratio"),
                f"baseline_{EDGE_CONSISTENCY_FIELD}": baseline.get(
                    EDGE_CONSISTENCY_FIELD
                ),
                "baseline_frames": baseline.get("frames"),
                "baseline_frame_pairs": baseline.get("frame_pairs"),
            }
            for key, value in manifest_flat.items():
                row[f"manifest.{key}"] = value
            rows.append(row)

        if baseline:
            _append_row(baseline, "baseline")
        for method_entry in entry.get("methods") or []:
            _append_row(method_entry, "candidate")

    manifest_columns = [f"manifest.{key}" for key in sorted(manifest_fields)]
    fieldnames = [
        "dataset",
        "sequence",
        "run_id",
        "method",
        "method_label",
        "method_role",
        "FCD_mean",
        "FCD_delta",
        "FCD_pct_delta",
        "FCD_p95",
        "FCD_p95_delta",
        "FCD_p95_pct_delta",
        "FCD_burst_ratio",
        "FCD_burst_ratio_delta",
        "FCD_burst_ratio_pct_delta",
        "HFTE_mean",
        "HFTE_delta",
        "HFTE_pct_delta",
        "HFTE_p95",
        "HFTE_p95_delta",
        "HFTE_p95_pct_delta",
        "HFTE_burst_ratio",
        "HFTE_burst_ratio_delta",
        "HFTE_burst_ratio_pct_delta",
        "EdgeFCD_mean",
        "EdgeFCD_delta",
        "EdgeFCD_pct_delta",
        "EdgeFCD_p95",
        "EdgeFCD_p95_delta",
        "EdgeFCD_p95_pct_delta",
        "EdgeFCD_burst_ratio",
        "EdgeFCD_burst_ratio_delta",
        "EdgeFCD_burst_ratio_pct_delta",
        "EdgeHFTE_mean",
        "EdgeHFTE_delta",
        "EdgeHFTE_pct_delta",
        "EdgeHFTE_p95",
        "EdgeHFTE_p95_delta",
        "EdgeHFTE_p95_pct_delta",
        "EdgeHFTE_burst_ratio",
        "EdgeHFTE_burst_ratio_delta",
        "EdgeHFTE_burst_ratio_pct_delta",
        "OcclFCD_mean",
        "OcclFCD_delta",
        "OcclFCD_pct_delta",
        "OcclFCD_p95",
        "OcclFCD_p95_delta",
        "OcclFCD_p95_pct_delta",
        "OcclFCD_burst_ratio",
        "OcclFCD_burst_ratio_delta",
        "OcclFCD_burst_ratio_pct_delta",
        "OcclHFTE_mean",
        "OcclHFTE_delta",
        "OcclHFTE_pct_delta",
        "OcclHFTE_p95",
        "OcclHFTE_p95_delta",
        "OcclHFTE_p95_pct_delta",
        "OcclHFTE_burst_ratio",
        "OcclHFTE_burst_ratio_delta",
        "OcclHFTE_burst_ratio_pct_delta",
        "tail_gain_pct",
        "occl_gain_pct",
        EDGE_CONSISTENCY_FIELD,
        "frames",
        "frame_pairs",
        "baseline_method",
        "baseline_method_label",
        "baseline_FCD_mean",
        "baseline_FCD_p95",
        "baseline_FCD_burst_ratio",
        "baseline_HFTE_mean",
        "baseline_HFTE_p95",
        "baseline_HFTE_burst_ratio",
        "baseline_EdgeFCD_mean",
        "baseline_EdgeFCD_p95",
        "baseline_EdgeFCD_burst_ratio",
        "baseline_EdgeHFTE_mean",
        "baseline_EdgeHFTE_p95",
        "baseline_EdgeHFTE_burst_ratio",
        "baseline_OcclFCD_mean",
        "baseline_OcclFCD_p95",
        "baseline_OcclFCD_burst_ratio",
        "baseline_OcclHFTE_mean",
        "baseline_OcclHFTE_p95",
        "baseline_OcclHFTE_burst_ratio",
        f"baseline_{EDGE_CONSISTENCY_FIELD}",
        "baseline_frames",
        "baseline_frame_pairs",
    ] + manifest_columns

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_aggregate_summary_csv(summary: Dict[str, object], path: Path) -> None:
    aggregates = summary.get("method_aggregates") or {}
    fieldnames = [
        "method",
        "count",
        "FCD_delta_mean",
        "FCD_pct_delta_mean",
        "EdgeFCD_delta_mean",
        "EdgeFCD_pct_delta_mean",
        "EdgeHFTE_delta_mean",
        "EdgeHFTE_pct_delta_mean",
        "OcclFCD_delta_mean",
        "OcclFCD_pct_delta_mean",
        "OcclHFTE_delta_mean",
        "OcclHFTE_pct_delta_mean",
        "FCD_p95_delta_mean",
        "FCD_p95_pct_delta_mean",
        "FCD_burst_ratio_delta_mean",
        "FCD_burst_ratio_pct_delta_mean",
        "HFTE_delta_mean",
        "HFTE_pct_delta_mean",
        "HFTE_p95_delta_mean",
        "HFTE_p95_pct_delta_mean",
        "EdgeFCD_p95_delta_mean",
        "EdgeFCD_p95_pct_delta_mean",
        "EdgeHFTE_p95_delta_mean",
        "EdgeHFTE_p95_pct_delta_mean",
        "OcclFCD_p95_delta_mean",
        "OcclFCD_p95_pct_delta_mean",
        "OcclHFTE_p95_delta_mean",
        "OcclHFTE_p95_pct_delta_mean",
        "HFTE_burst_ratio_delta_mean",
        "HFTE_burst_ratio_pct_delta_mean",
        "EdgeFCD_burst_ratio_delta_mean",
        "EdgeFCD_burst_ratio_pct_delta_mean",
        "EdgeHFTE_burst_ratio_delta_mean",
        "EdgeHFTE_burst_ratio_pct_delta_mean",
        "OcclFCD_burst_ratio_delta_mean",
        "OcclFCD_burst_ratio_pct_delta_mean",
        "OcclHFTE_burst_ratio_delta_mean",
        "OcclHFTE_burst_ratio_pct_delta_mean",
        "tail_gain_pct_mean",
        "occl_gain_pct_mean",
        EDGE_CONSISTENCY_FIELD + "_mean",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for method, stats in sorted(aggregates.items()):
            writer.writerow(
                {
                    "method": method,
                    "count": stats.get("count"),
                    "FCD_delta_mean": stats.get("FCD_delta_mean"),
                    "FCD_pct_delta_mean": stats.get("FCD_pct_delta_mean"),
                    "EdgeFCD_delta_mean": stats.get("EdgeFCD_delta_mean"),
                    "EdgeFCD_pct_delta_mean": stats.get("EdgeFCD_pct_delta_mean"),
                    "EdgeHFTE_delta_mean": stats.get("EdgeHFTE_delta_mean"),
                    "EdgeHFTE_pct_delta_mean": stats.get("EdgeHFTE_pct_delta_mean"),
                    "OcclFCD_delta_mean": stats.get("OcclFCD_delta_mean"),
                    "OcclFCD_pct_delta_mean": stats.get("OcclFCD_pct_delta_mean"),
                    "OcclHFTE_delta_mean": stats.get("OcclHFTE_delta_mean"),
                    "OcclHFTE_pct_delta_mean": stats.get("OcclHFTE_pct_delta_mean"),
                    "FCD_p95_delta_mean": stats.get("FCD_p95_delta_mean"),
                    "FCD_p95_pct_delta_mean": stats.get("FCD_p95_pct_delta_mean"),
                    "FCD_burst_ratio_delta_mean": stats.get("FCD_burst_ratio_delta_mean"),
                    "FCD_burst_ratio_pct_delta_mean": stats.get(
                        "FCD_burst_ratio_pct_delta_mean"
                    ),
                    "HFTE_delta_mean": stats.get("HFTE_delta_mean"),
                    "HFTE_pct_delta_mean": stats.get("HFTE_pct_delta_mean"),
                    "HFTE_p95_delta_mean": stats.get("HFTE_p95_delta_mean"),
                    "HFTE_p95_pct_delta_mean": stats.get("HFTE_p95_pct_delta_mean"),
                    "HFTE_burst_ratio_delta_mean": stats.get("HFTE_burst_ratio_delta_mean"),
                    "HFTE_burst_ratio_pct_delta_mean": stats.get(
                        "HFTE_burst_ratio_pct_delta_mean"
                    ),
                    "EdgeFCD_p95_delta_mean": stats.get("EdgeFCD_p95_delta_mean"),
                    "EdgeFCD_p95_pct_delta_mean": stats.get(
                        "EdgeFCD_p95_pct_delta_mean"
                    ),
                    "EdgeHFTE_p95_delta_mean": stats.get("EdgeHFTE_p95_delta_mean"),
                    "EdgeHFTE_p95_pct_delta_mean": stats.get(
                        "EdgeHFTE_p95_pct_delta_mean"
                    ),
                    "OcclFCD_p95_delta_mean": stats.get("OcclFCD_p95_delta_mean"),
                    "OcclFCD_p95_pct_delta_mean": stats.get(
                        "OcclFCD_p95_pct_delta_mean"
                    ),
                    "OcclHFTE_p95_delta_mean": stats.get("OcclHFTE_p95_delta_mean"),
                    "OcclHFTE_p95_pct_delta_mean": stats.get(
                        "OcclHFTE_p95_pct_delta_mean"
                    ),
                    "EdgeFCD_burst_ratio_delta_mean": stats.get(
                        "EdgeFCD_burst_ratio_delta_mean"
                    ),
                    "EdgeFCD_burst_ratio_pct_delta_mean": stats.get(
                        "EdgeFCD_burst_ratio_pct_delta_mean"
                    ),
                    "EdgeHFTE_burst_ratio_delta_mean": stats.get(
                        "EdgeHFTE_burst_ratio_delta_mean"
                    ),
                    "EdgeHFTE_burst_ratio_pct_delta_mean": stats.get(
                        "EdgeHFTE_burst_ratio_pct_delta_mean"
                    ),
                    "OcclFCD_burst_ratio_delta_mean": stats.get(
                        "OcclFCD_burst_ratio_delta_mean"
                    ),
                    "OcclFCD_burst_ratio_pct_delta_mean": stats.get(
                        "OcclFCD_burst_ratio_pct_delta_mean"
                    ),
                    "OcclHFTE_burst_ratio_delta_mean": stats.get(
                        "OcclHFTE_burst_ratio_delta_mean"
                    ),
                    "OcclHFTE_burst_ratio_pct_delta_mean": stats.get(
                        "OcclHFTE_burst_ratio_pct_delta_mean"
                    ),
                    "tail_gain_pct_mean": stats.get("tail_gain_pct_mean"),
                    "occl_gain_pct_mean": stats.get("occl_gain_pct_mean"),
                    EDGE_CONSISTENCY_FIELD + "_mean": stats.get(
                        EDGE_CONSISTENCY_FIELD + "_mean"
                    ),
                }
            )


def write_dataset_summary_csv(summary: Dict[str, object], path: Path) -> None:
    dataset_aggs = summary.get("dataset_method_aggregates") or {}
    fieldnames = [
        "dataset",
        "method",
        "count",
        "FCD_delta_mean",
        "FCD_pct_delta_mean",
        "EdgeFCD_delta_mean",
        "EdgeFCD_pct_delta_mean",
        "EdgeHFTE_delta_mean",
        "EdgeHFTE_pct_delta_mean",
        "OcclFCD_delta_mean",
        "OcclFCD_pct_delta_mean",
        "OcclHFTE_delta_mean",
        "OcclHFTE_pct_delta_mean",
        "FCD_p95_delta_mean",
        "FCD_p95_pct_delta_mean",
        "FCD_burst_ratio_delta_mean",
        "FCD_burst_ratio_pct_delta_mean",
        "HFTE_delta_mean",
        "HFTE_pct_delta_mean",
        "HFTE_p95_delta_mean",
        "HFTE_p95_pct_delta_mean",
        "EdgeFCD_p95_delta_mean",
        "EdgeFCD_p95_pct_delta_mean",
        "EdgeHFTE_p95_delta_mean",
        "EdgeHFTE_p95_pct_delta_mean",
        "OcclFCD_p95_delta_mean",
        "OcclFCD_p95_pct_delta_mean",
        "OcclHFTE_p95_delta_mean",
        "OcclHFTE_p95_pct_delta_mean",
        "HFTE_burst_ratio_delta_mean",
        "HFTE_burst_ratio_pct_delta_mean",
        "EdgeFCD_burst_ratio_delta_mean",
        "EdgeFCD_burst_ratio_pct_delta_mean",
        "EdgeHFTE_burst_ratio_delta_mean",
        "EdgeHFTE_burst_ratio_pct_delta_mean",
        "OcclFCD_burst_ratio_delta_mean",
        "OcclFCD_burst_ratio_pct_delta_mean",
        "OcclHFTE_burst_ratio_delta_mean",
        "OcclHFTE_burst_ratio_pct_delta_mean",
        "tail_gain_pct_mean",
        "occl_gain_pct_mean",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, methods in sorted(dataset_aggs.items()):
            for method, stats in sorted(methods.items()):
                row = {
                    "dataset": dataset,
                    "method": method,
                    "count": stats.get("count"),
                    "FCD_delta_mean": stats.get("FCD_delta_mean"),
                    "FCD_pct_delta_mean": stats.get("FCD_pct_delta_mean"),
                    "EdgeFCD_delta_mean": stats.get("EdgeFCD_delta_mean"),
                    "EdgeFCD_pct_delta_mean": stats.get("EdgeFCD_pct_delta_mean"),
                    "EdgeHFTE_delta_mean": stats.get("EdgeHFTE_delta_mean"),
                    "EdgeHFTE_pct_delta_mean": stats.get("EdgeHFTE_pct_delta_mean"),
                    "OcclFCD_delta_mean": stats.get("OcclFCD_delta_mean"),
                    "OcclFCD_pct_delta_mean": stats.get("OcclFCD_pct_delta_mean"),
                    "OcclHFTE_delta_mean": stats.get("OcclHFTE_delta_mean"),
                    "OcclHFTE_pct_delta_mean": stats.get("OcclHFTE_pct_delta_mean"),
                    "FCD_p95_delta_mean": stats.get("FCD_p95_delta_mean"),
                    "FCD_p95_pct_delta_mean": stats.get("FCD_p95_pct_delta_mean"),
                    "FCD_burst_ratio_delta_mean": stats.get("FCD_burst_ratio_delta_mean"),
                    "FCD_burst_ratio_pct_delta_mean": stats.get(
                        "FCD_burst_ratio_pct_delta_mean"
                    ),
                    "HFTE_delta_mean": stats.get("HFTE_delta_mean"),
                    "HFTE_pct_delta_mean": stats.get("HFTE_pct_delta_mean"),
                    "HFTE_p95_delta_mean": stats.get("HFTE_p95_delta_mean"),
                    "HFTE_p95_pct_delta_mean": stats.get("HFTE_p95_pct_delta_mean"),
                    "HFTE_burst_ratio_delta_mean": stats.get("HFTE_burst_ratio_delta_mean"),
                    "HFTE_burst_ratio_pct_delta_mean": stats.get(
                        "HFTE_burst_ratio_pct_delta_mean"
                    ),
                    "EdgeFCD_p95_delta_mean": stats.get("EdgeFCD_p95_delta_mean"),
                    "EdgeFCD_p95_pct_delta_mean": stats.get(
                        "EdgeFCD_p95_pct_delta_mean"
                    ),
                    "EdgeHFTE_p95_delta_mean": stats.get("EdgeHFTE_p95_delta_mean"),
                    "EdgeHFTE_p95_pct_delta_mean": stats.get(
                        "EdgeHFTE_p95_pct_delta_mean"
                    ),
                    "OcclFCD_p95_delta_mean": stats.get("OcclFCD_p95_delta_mean"),
                    "OcclFCD_p95_pct_delta_mean": stats.get(
                        "OcclFCD_p95_pct_delta_mean"
                    ),
                    "OcclHFTE_p95_delta_mean": stats.get("OcclHFTE_p95_delta_mean"),
                    "OcclHFTE_p95_pct_delta_mean": stats.get(
                        "OcclHFTE_p95_pct_delta_mean"
                    ),
                    "EdgeFCD_burst_ratio_delta_mean": stats.get(
                        "EdgeFCD_burst_ratio_delta_mean"
                    ),
                    "EdgeFCD_burst_ratio_pct_delta_mean": stats.get(
                        "EdgeFCD_burst_ratio_pct_delta_mean"
                    ),
                    "EdgeHFTE_burst_ratio_delta_mean": stats.get(
                        "EdgeHFTE_burst_ratio_delta_mean"
                    ),
                    "EdgeHFTE_burst_ratio_pct_delta_mean": stats.get(
                        "EdgeHFTE_burst_ratio_pct_delta_mean"
                    ),
                    "OcclFCD_burst_ratio_delta_mean": stats.get(
                        "OcclFCD_burst_ratio_delta_mean"
                    ),
                    "OcclFCD_burst_ratio_pct_delta_mean": stats.get(
                        "OcclFCD_burst_ratio_pct_delta_mean"
                    ),
                    "OcclHFTE_burst_ratio_delta_mean": stats.get(
                        "OcclHFTE_burst_ratio_delta_mean"
                    ),
                    "OcclHFTE_burst_ratio_pct_delta_mean": stats.get(
                        "OcclHFTE_burst_ratio_pct_delta_mean"
                    ),
                    "tail_gain_pct_mean": stats.get("tail_gain_pct_mean"),
                    "occl_gain_pct_mean": stats.get("occl_gain_pct_mean"),
                }
                writer.writerow(row)


def write_sequence_summary_csv(summary: Dict[str, object], path: Path) -> None:
    sequence_aggs = summary.get("sequence_method_aggregates") or {}
    fieldnames = [
        "dataset",
        "sequence",
        "method",
        "count",
        "FCD_delta_mean",
        "FCD_pct_delta_mean",
        "FCD_p95_delta_mean",
        "FCD_p95_pct_delta_mean",
        "FCD_burst_ratio_delta_mean",
        "FCD_burst_ratio_pct_delta_mean",
        "OcclFCD_delta_mean",
        "OcclFCD_pct_delta_mean",
        "OcclFCD_p95_delta_mean",
        "OcclFCD_p95_pct_delta_mean",
        "OcclFCD_burst_ratio_delta_mean",
        "OcclFCD_burst_ratio_pct_delta_mean",
        "HFTE_delta_mean",
        "HFTE_pct_delta_mean",
        "HFTE_p95_delta_mean",
        "HFTE_p95_pct_delta_mean",
        "HFTE_burst_ratio_delta_mean",
        "HFTE_burst_ratio_pct_delta_mean",
        "OcclHFTE_delta_mean",
        "OcclHFTE_pct_delta_mean",
        "OcclHFTE_p95_delta_mean",
        "OcclHFTE_p95_pct_delta_mean",
        "OcclHFTE_burst_ratio_delta_mean",
        "OcclHFTE_burst_ratio_pct_delta_mean",
        "tail_gain_pct_mean",
        "occl_gain_pct_mean",
        EDGE_CONSISTENCY_FIELD + "_mean",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, sequences in sorted(sequence_aggs.items()):
            for sequence, methods in sorted(sequences.items()):
                for method, stats in sorted(methods.items()):
                    writer.writerow(
                        {
                            "dataset": dataset,
                            "sequence": sequence,
                            "method": method,
                            "count": stats.get("count"),
                            "FCD_delta_mean": stats.get("FCD_delta_mean"),
                            "FCD_pct_delta_mean": stats.get("FCD_pct_delta_mean"),
                            "FCD_p95_delta_mean": stats.get("FCD_p95_delta_mean"),
                            "FCD_p95_pct_delta_mean": stats.get("FCD_p95_pct_delta_mean"),
                            "FCD_burst_ratio_delta_mean": stats.get(
                                "FCD_burst_ratio_delta_mean"
                            ),
                            "FCD_burst_ratio_pct_delta_mean": stats.get(
                                "FCD_burst_ratio_pct_delta_mean"
                            ),
                            "OcclFCD_delta_mean": stats.get("OcclFCD_delta_mean"),
                            "OcclFCD_pct_delta_mean": stats.get("OcclFCD_pct_delta_mean"),
                            "OcclFCD_p95_delta_mean": stats.get("OcclFCD_p95_delta_mean"),
                            "OcclFCD_p95_pct_delta_mean": stats.get(
                                "OcclFCD_p95_pct_delta_mean"
                            ),
                            "OcclFCD_burst_ratio_delta_mean": stats.get(
                                "OcclFCD_burst_ratio_delta_mean"
                            ),
                            "OcclFCD_burst_ratio_pct_delta_mean": stats.get(
                                "OcclFCD_burst_ratio_pct_delta_mean"
                            ),
                            "HFTE_delta_mean": stats.get("HFTE_delta_mean"),
                            "HFTE_pct_delta_mean": stats.get("HFTE_pct_delta_mean"),
                            "HFTE_p95_delta_mean": stats.get("HFTE_p95_delta_mean"),
                            "HFTE_p95_pct_delta_mean": stats.get(
                                "HFTE_p95_pct_delta_mean"
                            ),
                            "HFTE_burst_ratio_delta_mean": stats.get(
                                "HFTE_burst_ratio_delta_mean"
                            ),
                            "HFTE_burst_ratio_pct_delta_mean": stats.get(
                                "HFTE_burst_ratio_pct_delta_mean"
                            ),
                            "OcclHFTE_delta_mean": stats.get("OcclHFTE_delta_mean"),
                            "OcclHFTE_pct_delta_mean": stats.get(
                                "OcclHFTE_pct_delta_mean"
                            ),
                            "OcclHFTE_p95_delta_mean": stats.get("OcclHFTE_p95_delta_mean"),
                            "OcclHFTE_p95_pct_delta_mean": stats.get(
                                "OcclHFTE_p95_pct_delta_mean"
                            ),
                            "OcclHFTE_burst_ratio_delta_mean": stats.get(
                                "OcclHFTE_burst_ratio_delta_mean"
                            ),
                    "OcclHFTE_burst_ratio_pct_delta_mean": stats.get(
                        "OcclHFTE_burst_ratio_pct_delta_mean"
                    ),
                    "tail_gain_pct_mean": stats.get("tail_gain_pct_mean"),
                    "occl_gain_pct_mean": stats.get("occl_gain_pct_mean"),
                    EDGE_CONSISTENCY_FIELD + "_mean": stats.get(
                        EDGE_CONSISTENCY_FIELD + "_mean"
                    ),
                }
            )


def write_run_summary_csv(summary: Dict[str, object], path: Path) -> None:
    run_aggs = summary.get("run_method_aggregates") or {}
    fieldnames = [
        "run_id",
        "has_manifest_metadata",
        "manifest_uid",
        "manifest_path",
        "manifest_hostname",
        "manifest_tool",
        "manifest_created_at",
        "method",
        "count",
        "FCD_delta_mean",
        "FCD_pct_delta_mean",
        "FCD_p95_delta_mean",
        "FCD_p95_pct_delta_mean",
        "FCD_burst_ratio_delta_mean",
        "FCD_burst_ratio_pct_delta_mean",
        "HFTE_delta_mean",
        "HFTE_pct_delta_mean",
        "HFTE_p95_delta_mean",
        "HFTE_p95_pct_delta_mean",
        "HFTE_burst_ratio_delta_mean",
        "HFTE_burst_ratio_pct_delta_mean",
        "tail_gain_pct_mean",
        "occl_gain_pct_mean",
        EDGE_CONSISTENCY_FIELD + "_mean",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for run_id, data in sorted(run_aggs.items()):
            manifest_info = data.get("manifest") or {}
            methods = data.get("methods") or {}
            for method, stats in sorted(methods.items()):
                writer.writerow(
                    {
                        "run_id": run_id,
                        "has_manifest_metadata": bool(manifest_info),
                        "manifest_uid": manifest_info.get("uid"),
                        "manifest_path": manifest_info.get("path"),
                        "manifest_hostname": manifest_info.get("hostname"),
                        "manifest_tool": manifest_info.get("tool"),
                        "manifest_created_at": manifest_info.get("created_at"),
                        "method": method,
                        "count": stats.get("count"),
                        "FCD_delta_mean": stats.get("FCD_delta_mean"),
                        "FCD_pct_delta_mean": stats.get("FCD_pct_delta_mean"),
                        "FCD_p95_delta_mean": stats.get("FCD_p95_delta_mean"),
                        "FCD_p95_pct_delta_mean": stats.get("FCD_p95_pct_delta_mean"),
                        "FCD_burst_ratio_delta_mean": stats.get(
                            "FCD_burst_ratio_delta_mean"
                        ),
                        "FCD_burst_ratio_pct_delta_mean": stats.get(
                            "FCD_burst_ratio_pct_delta_mean"
                        ),
                        "HFTE_delta_mean": stats.get("HFTE_delta_mean"),
                        "HFTE_pct_delta_mean": stats.get("HFTE_pct_delta_mean"),
                        "HFTE_p95_delta_mean": stats.get("HFTE_p95_delta_mean"),
                        "HFTE_p95_pct_delta_mean": stats.get("HFTE_p95_pct_delta_mean"),
                        "HFTE_burst_ratio_delta_mean": stats.get(
                            "HFTE_burst_ratio_delta_mean"
                        ),
                        "HFTE_burst_ratio_pct_delta_mean": stats.get(
                            "HFTE_burst_ratio_pct_delta_mean"
                        ),
                        "tail_gain_pct_mean": stats.get("tail_gain_pct_mean"),
                        "occl_gain_pct_mean": stats.get("occl_gain_pct_mean"),
                        EDGE_CONSISTENCY_FIELD + "_mean": stats.get(
                            EDGE_CONSISTENCY_FIELD + "_mean"
                        ),
                    }
                )


def write_coverage_ledger_csv(summary: Dict[str, object], path: Path) -> None:
    coverage_entries = summary.get("coverage_ledger") or []
    fieldnames = [
        "dataset",
        "sequence",
        "run_id",
        "baseline_method",
        "baseline_frames",
        "baseline_frame_pairs",
        "novel_method_count",
        "novel_methods",
        "has_manifest_metadata",
        "manifest_uid",
        "manifest_path",
        "manifest_hostname",
        "manifest_tool",
        "manifest_created_at",
        "manifest_verified",
        "manifest_hash_files",
        "manifest_verification_skip_hash",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in coverage_entries:
            writer.writerow(
                {
                    "dataset": entry.get("dataset"),
                    "sequence": entry.get("sequence"),
                    "run_id": entry.get("run_id"),
                    "baseline_method": entry.get("baseline_method"),
                    "baseline_frames": entry.get("baseline_frames"),
                    "baseline_frame_pairs": entry.get("baseline_frame_pairs"),
                    "novel_method_count": entry.get("novel_method_count"),
                    "novel_methods": ";".join(entry.get("novel_methods") or []),
                    "has_manifest_metadata": entry.get("has_manifest_metadata"),
                    "manifest_uid": entry.get("manifest_uid"),
                    "manifest_path": entry.get("manifest_path"),
                    "manifest_hostname": entry.get("manifest_hostname"),
                    "manifest_tool": entry.get("manifest_tool"),
                    "manifest_created_at": entry.get("manifest_created_at"),
                    "manifest_verified": entry.get("manifest_verified"),
                    "manifest_hash_files": entry.get("manifest_hash_files"),
                    "manifest_verification_skip_hash": entry.get(
                        "manifest_verification_skip_hash"
                    ),
                }
            )


def write_missing_baselines_csv(summary: Dict[str, object], path: Path) -> None:
    missing_groups = summary.get("missing_baseline_groups") or []
    baseline_method = summary.get("baseline_method")
    fieldnames = ["dataset", "sequence", "run_id", "baseline_method"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in missing_groups:
            writer.writerow(
                {
                    "dataset": entry.get("dataset"),
                    "sequence": entry.get("sequence"),
                    "run_id": entry.get("run_id"),
                    "baseline_method": baseline_method,
                }
            )


def write_method_provenance_csv(summary: Dict[str, object], path: Path) -> None:
    method_entries = summary.get("method_provenance") or []
    rows: List[Dict[str, object]] = []
    manifest_fields: set[str] = set()

    for entry in method_entries:
        method_name = entry.get("method")
        for record in entry.get("records") or []:
            manifest_flat = _flatten_manifest_info(record.get("manifest") or {})
            manifest_fields.update(manifest_flat.keys())
            row: Dict[str, object] = {
                "method": method_name or record.get("method"),
                "method_label": record.get("method_label"),
                "dataset": record.get("dataset"),
                "sequence": record.get("sequence"),
                "run_id": record.get("run_id"),
                "FCD_mean": record.get("FCD_mean"),
                "FCD_delta": record.get("FCD_delta"),
                "FCD_pct_delta": record.get("FCD_pct_delta"),
                "FCD_p95": record.get("FCD_p95"),
                "FCD_p95_delta": record.get("FCD_p95_delta"),
                "FCD_p95_pct_delta": record.get("FCD_p95_pct_delta"),
                "FCD_burst_ratio": record.get("FCD_burst_ratio"),
                "FCD_burst_ratio_delta": record.get("FCD_burst_ratio_delta"),
                "FCD_burst_ratio_pct_delta": record.get("FCD_burst_ratio_pct_delta"),
                "HFTE_mean": record.get("HFTE_mean"),
                "HFTE_delta": record.get("HFTE_delta"),
                "HFTE_pct_delta": record.get("HFTE_pct_delta"),
                "HFTE_p95": record.get("HFTE_p95"),
                "HFTE_p95_delta": record.get("HFTE_p95_delta"),
                "HFTE_p95_pct_delta": record.get("HFTE_p95_pct_delta"),
                "HFTE_burst_ratio": record.get("HFTE_burst_ratio"),
                "HFTE_burst_ratio_delta": record.get("HFTE_burst_ratio_delta"),
                "HFTE_burst_ratio_pct_delta": record.get("HFTE_burst_ratio_pct_delta"),
                "EdgeFCD_mean": record.get("EdgeFCD_mean"),
                "EdgeFCD_delta": record.get("EdgeFCD_delta"),
                "EdgeFCD_pct_delta": record.get("EdgeFCD_pct_delta"),
                "EdgeFCD_p95": record.get("EdgeFCD_p95"),
                "EdgeFCD_p95_delta": record.get("EdgeFCD_p95_delta"),
                "EdgeFCD_p95_pct_delta": record.get("EdgeFCD_p95_pct_delta"),
                "EdgeFCD_burst_ratio": record.get("EdgeFCD_burst_ratio"),
                "EdgeFCD_burst_ratio_delta": record.get("EdgeFCD_burst_ratio_delta"),
                "EdgeFCD_burst_ratio_pct_delta": record.get(
                    "EdgeFCD_burst_ratio_pct_delta"
                ),
                "EdgeHFTE_mean": record.get("EdgeHFTE_mean"),
                "EdgeHFTE_delta": record.get("EdgeHFTE_delta"),
                "EdgeHFTE_pct_delta": record.get("EdgeHFTE_pct_delta"),
                "EdgeHFTE_p95": record.get("EdgeHFTE_p95"),
                "EdgeHFTE_p95_delta": record.get("EdgeHFTE_p95_delta"),
                "EdgeHFTE_p95_pct_delta": record.get("EdgeHFTE_p95_pct_delta"),
                "EdgeHFTE_burst_ratio": record.get("EdgeHFTE_burst_ratio"),
                "EdgeHFTE_burst_ratio_delta": record.get("EdgeHFTE_burst_ratio_delta"),
                "EdgeHFTE_burst_ratio_pct_delta": record.get(
                    "EdgeHFTE_burst_ratio_pct_delta"
                ),
                "OcclFCD_mean": record.get("OcclFCD_mean"),
                "OcclFCD_delta": record.get("OcclFCD_delta"),
                "OcclFCD_pct_delta": record.get("OcclFCD_pct_delta"),
                "OcclFCD_p95": record.get("OcclFCD_p95"),
                "OcclFCD_p95_delta": record.get("OcclFCD_p95_delta"),
                "OcclFCD_p95_pct_delta": record.get("OcclFCD_p95_pct_delta"),
                "OcclFCD_burst_ratio": record.get("OcclFCD_burst_ratio"),
                "OcclFCD_burst_ratio_delta": record.get("OcclFCD_burst_ratio_delta"),
                "OcclFCD_burst_ratio_pct_delta": record.get(
                    "OcclFCD_burst_ratio_pct_delta"
                ),
                "OcclHFTE_mean": record.get("OcclHFTE_mean"),
                "OcclHFTE_delta": record.get("OcclHFTE_delta"),
                "OcclHFTE_pct_delta": record.get("OcclHFTE_pct_delta"),
                "OcclHFTE_p95": record.get("OcclHFTE_p95"),
                "OcclHFTE_p95_delta": record.get("OcclHFTE_p95_delta"),
                "OcclHFTE_p95_pct_delta": record.get("OcclHFTE_p95_pct_delta"),
                "OcclHFTE_burst_ratio": record.get("OcclHFTE_burst_ratio"),
                "OcclHFTE_burst_ratio_delta": record.get("OcclHFTE_burst_ratio_delta"),
                "OcclHFTE_burst_ratio_pct_delta": record.get(
                    "OcclHFTE_burst_ratio_pct_delta"
                ),
                "tail_gain_pct": record.get("tail_gain_pct"),
                "occl_gain_pct": record.get("occl_gain_pct"),
                EDGE_CONSISTENCY_FIELD: record.get(EDGE_CONSISTENCY_FIELD),
                "frames": record.get("frames"),
                "frame_pairs": record.get("frame_pairs"),
                "baseline_method": record.get("baseline_method"),
                "baseline_method_label": record.get("baseline_method_label"),
                "baseline_FCD_mean": record.get("baseline_FCD_mean"),
                "baseline_FCD_p95": record.get("baseline_FCD_p95"),
                "baseline_FCD_burst_ratio": record.get("baseline_FCD_burst_ratio"),
                "baseline_HFTE_mean": record.get("baseline_HFTE_mean"),
                "baseline_HFTE_p95": record.get("baseline_HFTE_p95"),
                "baseline_HFTE_burst_ratio": record.get("baseline_HFTE_burst_ratio"),
                "baseline_EdgeFCD_mean": record.get("baseline_EdgeFCD_mean"),
                "baseline_EdgeFCD_p95": record.get("baseline_EdgeFCD_p95"),
                "baseline_EdgeFCD_burst_ratio": record.get("baseline_EdgeFCD_burst_ratio"),
                "baseline_EdgeHFTE_mean": record.get("baseline_EdgeHFTE_mean"),
                "baseline_EdgeHFTE_p95": record.get("baseline_EdgeHFTE_p95"),
                "baseline_EdgeHFTE_burst_ratio": record.get(
                    "baseline_EdgeHFTE_burst_ratio"
                ),
                "baseline_OcclFCD_mean": record.get("baseline_OcclFCD_mean"),
                "baseline_OcclFCD_p95": record.get("baseline_OcclFCD_p95"),
                "baseline_OcclFCD_burst_ratio": record.get(
                    "baseline_OcclFCD_burst_ratio"
                ),
                "baseline_OcclHFTE_mean": record.get("baseline_OcclHFTE_mean"),
                "baseline_OcclHFTE_p95": record.get("baseline_OcclHFTE_p95"),
                "baseline_OcclHFTE_burst_ratio": record.get(
                    "baseline_OcclHFTE_burst_ratio"
                ),
                f"baseline_{EDGE_CONSISTENCY_FIELD}": record.get(
                    f"baseline_{EDGE_CONSISTENCY_FIELD}"
                ),
                "baseline_frames": record.get("baseline_frames"),
                "baseline_frame_pairs": record.get("baseline_frame_pairs"),
            }
            for key, value in manifest_flat.items():
                row[f"manifest.{key}"] = value
            rows.append(row)

    manifest_columns = [f"manifest.{key}" for key in sorted(manifest_fields)]
    fieldnames = [
        "method",
        "method_label",
        "dataset",
        "sequence",
        "run_id",
        "FCD_mean",
        "FCD_delta",
        "FCD_pct_delta",
        "FCD_p95",
        "FCD_p95_delta",
        "FCD_p95_pct_delta",
        "FCD_burst_ratio",
        "FCD_burst_ratio_delta",
        "FCD_burst_ratio_pct_delta",
        "HFTE_mean",
        "HFTE_delta",
        "HFTE_pct_delta",
        "HFTE_p95",
        "HFTE_p95_delta",
        "HFTE_p95_pct_delta",
        "HFTE_burst_ratio",
        "HFTE_burst_ratio_delta",
        "HFTE_burst_ratio_pct_delta",
        "EdgeFCD_mean",
        "EdgeFCD_delta",
        "EdgeFCD_pct_delta",
        "EdgeFCD_p95",
        "EdgeFCD_p95_delta",
        "EdgeFCD_p95_pct_delta",
        "EdgeFCD_burst_ratio",
        "EdgeFCD_burst_ratio_delta",
        "EdgeFCD_burst_ratio_pct_delta",
        "EdgeHFTE_mean",
        "EdgeHFTE_delta",
        "EdgeHFTE_pct_delta",
        "EdgeHFTE_p95",
        "EdgeHFTE_p95_delta",
        "EdgeHFTE_p95_pct_delta",
        "EdgeHFTE_burst_ratio",
        "EdgeHFTE_burst_ratio_delta",
        "EdgeHFTE_burst_ratio_pct_delta",
        "OcclFCD_mean",
        "OcclFCD_delta",
        "OcclFCD_pct_delta",
        "OcclFCD_p95",
        "OcclFCD_p95_delta",
        "OcclFCD_p95_pct_delta",
        "OcclFCD_burst_ratio",
        "OcclFCD_burst_ratio_delta",
        "OcclFCD_burst_ratio_pct_delta",
        "OcclHFTE_mean",
        "OcclHFTE_delta",
        "OcclHFTE_pct_delta",
        "OcclHFTE_p95",
        "OcclHFTE_p95_delta",
        "OcclHFTE_p95_pct_delta",
        "OcclHFTE_burst_ratio",
        "OcclHFTE_burst_ratio_delta",
        "OcclHFTE_burst_ratio_pct_delta",
        "tail_gain_pct",
        "occl_gain_pct",
        EDGE_CONSISTENCY_FIELD,
        "frames",
        "frame_pairs",
        "baseline_method",
        "baseline_method_label",
        "baseline_FCD_mean",
        "baseline_FCD_p95",
        "baseline_FCD_burst_ratio",
        "baseline_HFTE_mean",
        "baseline_HFTE_p95",
        "baseline_HFTE_burst_ratio",
        "baseline_EdgeFCD_mean",
        "baseline_EdgeFCD_p95",
        "baseline_EdgeFCD_burst_ratio",
        "baseline_EdgeHFTE_mean",
        "baseline_EdgeHFTE_p95",
        "baseline_EdgeHFTE_burst_ratio",
        "baseline_OcclFCD_mean",
        "baseline_OcclFCD_p95",
        "baseline_OcclFCD_burst_ratio",
        "baseline_OcclHFTE_mean",
        "baseline_OcclHFTE_p95",
        "baseline_OcclHFTE_burst_ratio",
        f"baseline_{EDGE_CONSISTENCY_FIELD}",
        "baseline_frames",
        "baseline_frame_pairs",
    ] + manifest_columns

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_manifest_coverage_csv(summary: Dict[str, object], path: Path) -> None:
    records = summary.get("manifest_coverage_records") or []
    rows: List[Dict[str, object]] = []
    manifest_fields: set[str] = set()

    for record in records:
        manifest_flat = _flatten_manifest_info(record.get("manifest") or {})
        manifest_fields.update(manifest_flat.keys())
        dataset_sequences = record.get("dataset_sequences") or []
        dataset_sequence_labels = [
            f"{pair.get('dataset')}::{pair.get('sequence')}" for pair in dataset_sequences
        ]
        row: Dict[str, object] = {
            "run_id": record.get("run_id"),
            "dataset_sequence_count": record.get("dataset_sequence_count"),
            "dataset_sequences": ";".join(dataset_sequence_labels),
            "has_manifest": record.get("has_manifest"),
            "missing_manifest": record.get("missing_manifest"),
            "has_verified_manifest": record.get("has_verified_manifest"),
            "missing_verified_manifest": record.get("missing_verified_manifest"),
            "has_manifest_hash": record.get("has_manifest_hash"),
            "missing_manifest_hash": record.get("missing_manifest_hash"),
        }
        for key, value in manifest_flat.items():
            row[f"manifest.{key}"] = value
        rows.append(row)

    manifest_columns = [f"manifest.{key}" for key in sorted(manifest_fields)]
    fieldnames = [
        "run_id",
        "dataset_sequence_count",
        "dataset_sequences",
        "has_manifest",
        "missing_manifest",
        "has_verified_manifest",
        "missing_verified_manifest",
        "has_manifest_hash",
        "missing_manifest_hash",
    ] + manifest_columns

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_manifest_sequence_overlaps_csv(summary: Dict[str, object], path: Path) -> None:
    overlaps = summary.get("manifest_sequence_overlaps") or []
    fieldnames = [
        "dataset",
        "sequence",
        "overlapping_run_count",
        "run_ids",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in overlaps:
            run_ids = entry.get("run_ids") or []
            writer.writerow(
                {
                    "dataset": entry.get("dataset"),
                    "sequence": entry.get("sequence"),
                    "overlapping_run_count": len(run_ids),
                    "run_ids": ", ".join(run_ids),
                }
            )


def write_manifest_gap_csv(summary: Dict[str, object], path: Path) -> None:
    records = summary.get("manifest_gap_records") or []
    fieldnames = [
        "run_id",
        "dataset_sequence_count",
        "dataset_sequences",
        "reason_count",
        "reasons",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for entry in records:
            dataset_sequences = entry.get("dataset_sequences") or []
            formatted_pairs = "; ".join(
                f"{item.get('dataset')}/{item.get('sequence')}" for item in dataset_sequences
            )
            reasons = ", ".join(entry.get("reasons") or [])
            writer.writerow(
                {
                    "run_id": entry.get("run_id"),
                    "dataset_sequence_count": entry.get("dataset_sequence_count"),
                    "dataset_sequences": formatted_pairs,
                    "reason_count": entry.get("reason_count"),
                    "reasons": reasons,
                }
            )


def write_manifest_gap_reason_counts_csv(summary: Dict[str, object], path: Path) -> None:
    rows = summary.get("manifest_gap_reason_counts") or []
    fieldnames = ["reason", "row_count", "identifier_count"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_filtered_rows_csv(summary: Dict[str, object], path: Path) -> None:
    rows = summary.get("filtered_row_rejections") or []
    fieldnames = [
        "reason",
        "identifier",
        "run_id",
        "dataset",
        "sequence",
        "method",
        "manifest_uid",
        "manifest_path",
        "manifest_hostname",
        "manifest_tool",
        "manifest_created_at",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_filtered_row_reason_counts_csv(summary: Dict[str, object], path: Path) -> None:
    rows = summary.get("filtered_row_reason_counts") or []
    fieldnames = ["reason", "row_count", "identifier_count"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def emit_console_report(
    summary: Dict[str, object],
    show_dataset_report: bool,
    show_manifest_report: bool,
    manifest_report_fields: Sequence[Tuple[str, int]],
    provenance_attestation_digest: Optional[str] = None,
) -> None:
    def _format_preview(items: Sequence[str], limit: int = 5) -> str:
        if not items:
            return ""
        if len(items) <= limit:
            return ", ".join(items)
        return ", ".join(items[:limit]) + f", ... (+{len(items) - limit} more)"

    def _warn_filtered(summary_key: str, message: str) -> None:
        runs = summary.get(summary_key) or []
        if runs:
            print(f"Warning: {message}: " + ", ".join(runs))

    print(
        f"Loaded {summary['filtered_row_count']} rows "
        f"(from {summary['total_row_count']} total) across {len(summary['sequence_summaries'])} sequences."
    )
    manifest_runs_filtered = summary.get("subset_manifest_runs_filtered") or {}
    manifest_runs_all = summary.get("subset_manifest_runs") or {}
    missing_manifest_runs_filtered = summary.get("filtered_runs_missing_subset_manifest") or []
    if manifest_runs_filtered:
        print(
            "Subset manifest coverage (after filters): "
            f"{len(manifest_runs_filtered)} run(s) provided metadata "
            f"({', '.join(sorted(manifest_runs_filtered))})."
        )
    elif manifest_runs_all:
        print(
            "Subset manifest metadata exists for other runs, but none matched the current filters."
        )
    if missing_manifest_runs_filtered:
        print(
            "Warning: Missing subset manifest metadata for filtered run(s): "
            + ", ".join(missing_manifest_runs_filtered)
        )
    unverified_runs_filtered = summary.get("filtered_unverified_subset_manifest_runs") or []
    if unverified_runs_filtered:
        print(
            "Warning: Subset manifest verification status missing for filtered run(s): "
            + ", ".join(unverified_runs_filtered)
        )
    hashless_runs_filtered = summary.get("filtered_subset_manifest_runs_missing_hash_check") or []
    if hashless_runs_filtered:
        print(
            "Warning: Manifest hash data unavailable or verification skipped for filtered run(s): "
            + ", ".join(hashless_runs_filtered)
        )
    filtered_missing_created_at = summary.get("filtered_runs_missing_manifest_created_at") or []
    if filtered_missing_created_at:
        print(
            "Warning: Filtered out run(s) because manifest created_at metadata was missing: "
            + ", ".join(filtered_missing_created_at)
        )
    filtered_before_window = summary.get("filtered_runs_before_manifest_created_window") or []
    if filtered_before_window:
        print(
            "Warning: Filtered out run(s) because manifest created_at timestamp predates the allowed window: "
            + ", ".join(filtered_before_window)
        )
    filtered_after_window = summary.get("filtered_runs_after_manifest_created_window") or []
    if filtered_after_window:
        print(
            "Warning: Filtered out run(s) because manifest created_at timestamp exceeds the allowed window: "
            + ", ".join(filtered_after_window)
        )
    _warn_filtered(
        "filtered_runs_missing_manifest_requirement",
        "Filtered out run(s) because subset manifest metadata was required but missing",
    )
    _warn_filtered(
        "filtered_runs_unverified_manifest_requirement",
        "Filtered out run(s) because manifest verification was required but failed",
    )
    _warn_filtered(
        "filtered_runs_missing_manifest_hash_requirement",
        "Filtered out run(s) because manifest hash coverage was required but unavailable",
    )
    _warn_filtered(
        "filtered_runs_manifest_meta_include",
        "Filtered out run(s) because manifest metadata did not satisfy --include-manifest-meta filters",
    )
    _warn_filtered(
        "filtered_runs_manifest_meta_exclude",
        "Filtered out run(s) because manifest metadata matched --exclude-manifest-meta filters",
    )
    _warn_filtered(
        "filtered_runs_manifest_uid_include",
        "Filtered out run(s) because manifest UID was not allowed by --include-manifest-uid",
    )
    _warn_filtered(
        "filtered_runs_manifest_uid_exclude",
        "Filtered out run(s) because manifest UID matched --exclude-manifest-uid",
    )
    _warn_filtered(
        "filtered_runs_manifest_path_include",
        "Filtered out run(s) because manifest path was not allowed by --include-manifest-path",
    )
    _warn_filtered(
        "filtered_runs_manifest_path_exclude",
        "Filtered out run(s) because manifest path matched --exclude-manifest-path",
    )
    _warn_filtered(
        "filtered_runs_manifest_path_pattern_include",
        "Filtered out run(s) because manifest path did not match --include-manifest-path-pattern",
    )
    _warn_filtered(
        "filtered_runs_manifest_path_pattern_exclude",
        "Filtered out run(s) because manifest path matched --exclude-manifest-path-pattern",
    )
    _warn_filtered(
        "filtered_runs_run_id_include",
        "Filtered out run(s) because run_id was not allowed by --include-run-id",
    )
    _warn_filtered(
        "filtered_runs_run_id_exclude",
        "Filtered out run(s) because run_id matched --exclude-run-id",
    )
    _warn_filtered(
        "filtered_runs_run_id_pattern_include",
        "Filtered out run(s) because run_id did not match --include-run-id-pattern",
    )
    _warn_filtered(
        "filtered_runs_run_id_pattern_exclude",
        "Filtered out run(s) because run_id matched --exclude-run-id-pattern",
    )
    _warn_filtered(
        "filtered_runs_method_include",
        "Filtered out run(s) because method name was not allowed by --include-method",
    )
    _warn_filtered(
        "filtered_runs_method_exclude",
        "Filtered out run(s) because method name matched --exclude-method",
    )
    _warn_filtered(
        "filtered_runs_method_pattern_include",
        "Filtered out run(s) because method name did not match --include-method-pattern",
    )
    _warn_filtered(
        "filtered_runs_method_pattern_exclude",
        "Filtered out run(s) because method name matched --exclude-method-pattern",
    )
    reason_counts = summary.get("filtered_row_reason_counts") or []
    if reason_counts:
        print("\nFiltered-row breakdown:")
        for entry in reason_counts:
            reason = entry.get("reason")
            row_count = entry.get("row_count")
            identifier_count = entry.get("identifier_count")
            print(
                f"  {reason}: {row_count} row(s) filtered "
                f"across {identifier_count} unique identifier(s)"
            )
        filtered_digest = summary.get("filtered_row_sha256")
        if filtered_digest:
            print(f"  Filtered-row SHA256: {filtered_digest}")
    overlaps = summary.get("manifest_sequence_overlaps") or []
    if overlaps:
        print(
            "Warning: Detected dataset/sequence pairs contributed by multiple filtered manifests:"
        )
        for entry in overlaps:
            run_list = ", ".join(entry.get("run_ids", []))
            print(f"  - {entry['dataset']}/{entry['sequence']}: {run_list}")
    if summary["missing_baseline_groups"]:
        print("Warning: missing baseline rows for:")
        for missing in summary["missing_baseline_groups"]:
            print(
                f"  - {missing['dataset']} / {missing['sequence']} (run {missing['run_id']})"
            )
    manifest_gap_records = summary.get("manifest_gap_records") or []
    if manifest_gap_records:
        print(
            f"\nManifest requirement gaps detected for {len(manifest_gap_records)} identifier(s). "
            "Use --manifest-gap-json/--manifest-gap-csv for full details."
        )
        manifest_gap_reason_counts = summary.get("manifest_gap_reason_counts") or []
        if manifest_gap_reason_counts:
            print("Manifest gap reason breakdown:")
            for entry in manifest_gap_reason_counts:
                reason = entry.get("reason") or "unspecified"
                row_count = entry.get("row_count") or 0
                identifier_count = entry.get("identifier_count") or 0
                print(
                    f"  {reason}: {row_count} row(s) filtered "
                    f"across {identifier_count} identifier(s)"
                )
        manifest_digest = summary.get("manifest_gap_sha256")
        if manifest_digest:
            print(f"  Manifest gap SHA256: {manifest_digest}")
    analyzer_digest = summary.get("analyzer_sha256")
    if analyzer_digest:
        analyzer_path = summary.get("analyzer_source_path") or str(ANALYZER_SOURCE_PATH)
        print("\nAnalyzer fingerprint:")
        print(f"  Path: {analyzer_path}")
        print(f"  SHA256: {analyzer_digest}")
    coverage_ledger = summary.get("coverage_ledger") or []
    attestation_digest_printed = False
    if coverage_ledger:
        surviving_runs = sorted(
            {
                str(entry.get("run_id"))
                for entry in coverage_ledger
                if entry.get("run_id") not in (None, "")
            }
        )
        surviving_pairs = sorted(
            {
                f"{entry.get('dataset') or '<unspecified>'}/{entry.get('sequence') or '<unspecified>'}"
                for entry in coverage_ledger
            }
        )
        surviving_methods = sorted(
            {
                str(method)
                for entry in coverage_ledger
                for method in entry.get("novel_methods") or []
                if method not in (None, "")
            }
        )
        print("\nCoverage ledger summary:")
        print(
            f"  {len(coverage_ledger)} dataset/sequence/run combination(s) survived "
            f"across {len(surviving_pairs)} sequences and {len(surviving_runs)} run(s)."
        )
        if surviving_methods:
            print(
                "  Surviving novel methods: "
                + _format_preview(surviving_methods, limit=10)
            )
        manifest_gaps = [
            f"{entry.get('dataset') or '<unspecified>'}/{entry.get('sequence') or '<unspecified>'} (run {entry.get('run_id')})"
            for entry in coverage_ledger
            if not entry.get("has_manifest_metadata")
        ]
        if manifest_gaps:
            print(
                "  Missing manifest metadata for: "
                + _format_preview(manifest_gaps, limit=5)
            )
        digest = summary.get("coverage_ledger_sha256")
        if digest:
            print(f"  Coverage ledger SHA256: {digest}")
        provenance_digest = summary.get("provenance_bundle_sha256")
        if provenance_digest:
            print(f"  Provenance bundle SHA256: {provenance_digest}")
        if provenance_attestation_digest:
            print(f"  Provenance attestation SHA256: {provenance_attestation_digest}")
            attestation_digest_printed = True
    if provenance_attestation_digest and not attestation_digest_printed:
        print(f"\nProvenance attestation SHA256: {provenance_attestation_digest}")

    aggregates = summary["method_aggregates"]
    if not aggregates:
        print("No comparable methods found (check baseline/filter options).")
        return

    print("\nAverage delta vs baseline (lower is better):")
    header = (
        f"{'Method':<15} "
        f"{'ΔFCD':>12} {'ΔFCD%':>12} "
        f"{'ΔHFTE':>12} {'ΔHFTE%':>12} "
        f"{'ΔEdgeFCD':>12} {'ΔEdgeFCD%':>12} "
        f"{'ΔEdgeHFTE':>12} {'ΔEdgeHFTE%':>12} "
        f"{'ΔOcclFCD':>12} {'ΔOcclFCD%':>12} "
        f"{'ΔOcclHFTE':>12} {'ΔOcclHFTE%':>12} "
        f"{'ΔFCD95':>12} {'ΔFCD95%':>12} "
        f"{'ΔHFTE95':>12} {'ΔHFTE95%':>12} "
        f"{'ΔEdgeFCD95':>12} {'ΔEdgeFCD95%':>12} "
        f"{'ΔEdgeHFTE95':>12} {'ΔEdgeHFTE95%':>12} "
        f"{'ΔOcclFCD95':>12} {'ΔOcclFCD95%':>12} "
        f"{'ΔOcclHFTE95':>12} {'ΔOcclHFTE95%':>12} "
        f"{'ΔBurstFCD':>12} {'ΔBurstHFTE':>12} "
        f"{'ΔEdgeBurstFCD':>12} {'ΔEdgeBurstHFTE':>12} "
        f"{'ΔOcclBurstFCD':>12} {'ΔOcclBurstHFTE':>12} "
        f"{'TailGain%':>12} "
        f"{'OcclGain%':>12} "
        f"{'EdgeCons%':>12} "
        f"{'Samples':>8}"
    )
    print(header)
    print("-" * len(header))
    for method, stats in sorted(aggregates.items()):
        print(
            f"{method:<15}"
            f"{stats['FCD_delta_mean'] if stats['FCD_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['FCD_pct_delta_mean']):>12}"
            f"{stats['HFTE_delta_mean'] if stats['HFTE_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['HFTE_pct_delta_mean']):>12}"
            f"{stats['EdgeFCD_delta_mean'] if stats['EdgeFCD_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['EdgeFCD_pct_delta_mean']):>12}"
            f"{stats['EdgeHFTE_delta_mean'] if stats['EdgeHFTE_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['EdgeHFTE_pct_delta_mean']):>12}"
            f"{stats['OcclFCD_delta_mean'] if stats['OcclFCD_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['OcclFCD_pct_delta_mean']):>12}"
            f"{stats['OcclHFTE_delta_mean'] if stats['OcclHFTE_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['OcclHFTE_pct_delta_mean']):>12}"
            f"{stats['FCD_p95_delta_mean'] if stats['FCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['FCD_p95_pct_delta_mean']):>12}"
            f"{stats['HFTE_p95_delta_mean'] if stats['HFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['HFTE_p95_pct_delta_mean']):>12}"
            f"{stats['EdgeFCD_p95_delta_mean'] if stats['EdgeFCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['EdgeFCD_p95_pct_delta_mean']):>12}"
            f"{stats['EdgeHFTE_p95_delta_mean'] if stats['EdgeHFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['EdgeHFTE_p95_pct_delta_mean']):>12}"
            f"{stats['OcclFCD_p95_delta_mean'] if stats['OcclFCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['OcclFCD_p95_pct_delta_mean']):>12}"
            f"{stats['OcclHFTE_p95_delta_mean'] if stats['OcclHFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['OcclHFTE_p95_pct_delta_mean']):>12}"
            f"{stats['FCD_burst_ratio_delta_mean'] if stats['FCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{stats['HFTE_burst_ratio_delta_mean'] if stats['HFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{stats['EdgeFCD_burst_ratio_delta_mean'] if stats['EdgeFCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{stats['EdgeHFTE_burst_ratio_delta_mean'] if stats['EdgeHFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{stats['OcclFCD_burst_ratio_delta_mean'] if stats['OcclFCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{stats['OcclHFTE_burst_ratio_delta_mean'] if stats['OcclHFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
            f"{format_pct(stats['tail_gain_pct_mean']):>12}"
            f"{format_pct(stats.get('occl_gain_pct_mean')):>12}"
            f"{format_pct(stats.get(EDGE_CONSISTENCY_FIELD + '_mean')):>12}"
            f"{stats['count']:>8}"
        )

    if show_dataset_report:
        dataset_aggs = summary.get("dataset_method_aggregates") or {}
        if not dataset_aggs:
            print("\nNo dataset aggregates available (check filters/baseline).")
        else:
            dataset_col_width = 32
            method_col_width = 18
            print("\nPer-dataset average delta vs baseline:")
            header = (
                f"{'Dataset':<{dataset_col_width}} {'Method':<{method_col_width}} "
                f"{'ΔFCD':>12} {'ΔFCD%':>12} "
                f"{'ΔHFTE':>12} {'ΔHFTE%':>12} "
                f"{'ΔEdgeFCD':>12} {'ΔEdgeFCD%':>12} "
                f"{'ΔEdgeHFTE':>12} {'ΔEdgeHFTE%':>12} "
                f"{'ΔOcclFCD':>12} {'ΔOcclFCD%':>12} "
                f"{'ΔOcclHFTE':>12} {'ΔOcclHFTE%':>12} "
                f"{'ΔFCD95':>12} {'ΔFCD95%':>12} "
                f"{'ΔHFTE95':>12} {'ΔHFTE95%':>12} "
                f"{'ΔEdgeFCD95':>12} {'ΔEdgeFCD95%':>12} "
                f"{'ΔEdgeHFTE95':>12} {'ΔEdgeHFTE95%':>12} "
                f"{'ΔOcclFCD95':>12} {'ΔOcclFCD95%':>12} "
                f"{'ΔOcclHFTE95':>12} {'ΔOcclHFTE95%':>12} "
                f"{'ΔBurstFCD':>12} {'ΔBurstHFTE':>12} "
                f"{'ΔEdgeBurstFCD':>12} {'ΔEdgeBurstHFTE':>12} "
                f"{'ΔOcclBurstFCD':>12} {'ΔOcclBurstHFTE':>12} "
                f"{'TailGain%':>12} "
                f"{'OcclGain%':>12} "
                f"{'EdgeCons%':>12} "
                f"{'Samples':>8}"
            )
            print(header)
            print("-" * len(header))
            for dataset, methods in sorted(dataset_aggs.items()):
                for method, stats in sorted(methods.items()):
                    dataset_display = truncate_middle(str(dataset), dataset_col_width)
                    method_display = truncate_middle(str(method), method_col_width)
                    print(
                        f"{dataset_display:<{dataset_col_width}} "
                        f"{method_display:<{method_col_width}} "
                        f"{stats['FCD_delta_mean'] if stats['FCD_delta_mean'] is not None else float('nan'):>12.6f}"
                        f"{format_pct(stats['FCD_pct_delta_mean']):>12}"
                        f"{stats['HFTE_delta_mean'] if stats['HFTE_delta_mean'] is not None else float('nan'):>12.6f}"
                        f"{format_pct(stats['HFTE_pct_delta_mean']):>12}"
                    f"{stats['EdgeFCD_delta_mean'] if stats['EdgeFCD_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['EdgeFCD_pct_delta_mean']):>12}"
                    f"{stats['EdgeHFTE_delta_mean'] if stats['EdgeHFTE_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['EdgeHFTE_pct_delta_mean']):>12}"
                    f"{stats['OcclFCD_delta_mean'] if stats['OcclFCD_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['OcclFCD_pct_delta_mean']):>12}"
                    f"{stats['OcclHFTE_delta_mean'] if stats['OcclHFTE_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['OcclHFTE_pct_delta_mean']):>12}"
                    f"{stats['FCD_p95_delta_mean'] if stats['FCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['FCD_p95_pct_delta_mean']):>12}"
                    f"{stats['HFTE_p95_delta_mean'] if stats['HFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['HFTE_p95_pct_delta_mean']):>12}"
                    f"{stats['EdgeFCD_p95_delta_mean'] if stats['EdgeFCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['EdgeFCD_p95_pct_delta_mean']):>12}"
                    f"{stats['EdgeHFTE_p95_delta_mean'] if stats['EdgeHFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['EdgeHFTE_p95_pct_delta_mean']):>12}"
                    f"{stats['OcclFCD_p95_delta_mean'] if stats['OcclFCD_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['OcclFCD_p95_pct_delta_mean']):>12}"
                    f"{stats['OcclHFTE_p95_delta_mean'] if stats['OcclHFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['OcclHFTE_p95_pct_delta_mean']):>12}"
                    f"{stats['FCD_burst_ratio_delta_mean'] if stats['FCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{stats['HFTE_burst_ratio_delta_mean'] if stats['HFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{stats['EdgeFCD_burst_ratio_delta_mean'] if stats['EdgeFCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{stats['EdgeHFTE_burst_ratio_delta_mean'] if stats['EdgeHFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{stats['OcclFCD_burst_ratio_delta_mean'] if stats['OcclFCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{stats['OcclHFTE_burst_ratio_delta_mean'] if stats['OcclHFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}"
                    f"{format_pct(stats['tail_gain_pct_mean']):>12}"
                    f"{format_pct(stats.get('occl_gain_pct_mean')):>12}"
                    f"{format_pct(stats.get(EDGE_CONSISTENCY_FIELD + '_mean')):>12}"
                    f"{stats['count']:>8}"
                )
    if show_manifest_report:
        manifest_aggs = summary.get("manifest_method_aggregates") or {}
        if not manifest_aggs:
            print("\nNo manifest aggregates available (ensure CSV rows carry manifest metadata).")
        else:
            run_col_width = 16
            manifest_col_width = 40
            method_col_width = 18
            print("\nPer-manifest average delta vs baseline:")
            header_parts = [
                f"{'Run':<{run_col_width}}",
                f"{'Manifest':<{manifest_col_width}}",
            ]
            for field, width in manifest_report_fields:
                header_parts.append(f"{field:<{width}}")
            header_parts.extend(
                [
                    f"{'Method':<{method_col_width}}",
                    f"{'ΔFCD':>12}",
                    f"{'ΔFCD%':>12}",
                    f"{'ΔHFTE':>12}",
                    f"{'ΔHFTE%':>12}",
                    f"{'ΔEdgeFCD':>12}",
                    f"{'ΔEdgeFCD%':>12}",
                    f"{'ΔEdgeHFTE':>12}",
                    f"{'ΔEdgeHFTE%':>12}",
                    f"{'ΔFCD95':>12}",
                    f"{'ΔFCD95%':>12}",
                    f"{'ΔHFTE95':>12}",
                    f"{'ΔHFTE95%':>12}",
                    f"{'ΔEdgeFCD95':>12}",
                    f"{'ΔEdgeFCD95%':>12}",
                    f"{'ΔEdgeHFTE95':>12}",
                    f"{'ΔEdgeHFTE95%':>12}",
                    f"{'ΔBurstFCD':>12}",
                    f"{'ΔBurstHFTE':>12}",
                    f"{'ΔEdgeBurstFCD':>12}",
                    f"{'ΔEdgeBurstHFTE':>12}",
                    f"{'TailGain%':>12}",
                    f"{'OcclGain%':>12}",
                    f"{'EdgeCons%':>12}",
                    f"{'Samples':>8}",
                ]
            )
            header = " ".join(header_parts)
            print(header)
            print("-" * len(header))
            for run_id, data in sorted(manifest_aggs.items()):
                manifest_info = data.get("manifest") or {}
                manifest_path = truncate_middle(
                    str(manifest_info.get("path", "n/a")), manifest_col_width
                )
                for method, stats in sorted((data.get("methods") or {}).items()):
                    method_display = truncate_middle(str(method), method_col_width)
                    row_parts = [
                        f"{truncate_middle(str(run_id), run_col_width):<{run_col_width}}",
                        f"{manifest_path:<{manifest_col_width}}",
                    ]
                    for field, width in manifest_report_fields:
                        value = manifest_info.get(field, "n/a")
                        row_parts.append(
                            f"{truncate_middle(str(value), width):<{width}}"
                        )
                    row_parts.extend(
                        [
                            f"{method_display:<{method_col_width}}",
                            f"{stats['FCD_delta_mean'] if stats['FCD_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['FCD_pct_delta_mean']):>12}",
                            f"{stats['HFTE_delta_mean'] if stats['HFTE_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['HFTE_pct_delta_mean']):>12}",
                            f"{stats['EdgeFCD_delta_mean'] if stats['EdgeFCD_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['EdgeFCD_pct_delta_mean']):>12}",
                            f"{stats['EdgeHFTE_delta_mean'] if stats['EdgeHFTE_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['EdgeHFTE_pct_delta_mean']):>12}",
                            f"{stats['FCD_p95_delta_mean'] if stats['FCD_p95_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['FCD_p95_pct_delta_mean']):>12}",
                            f"{stats['HFTE_p95_delta_mean'] if stats['HFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['HFTE_p95_pct_delta_mean']):>12}",
                            f"{stats['EdgeFCD_p95_delta_mean'] if stats['EdgeFCD_p95_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['EdgeFCD_p95_pct_delta_mean']):>12}",
                            f"{stats['EdgeHFTE_p95_delta_mean'] if stats['EdgeHFTE_p95_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['EdgeHFTE_p95_pct_delta_mean']):>12}",
                            f"{stats['FCD_burst_ratio_delta_mean'] if stats['FCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{stats['HFTE_burst_ratio_delta_mean'] if stats['HFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{stats['EdgeFCD_burst_ratio_delta_mean'] if stats['EdgeFCD_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{stats['EdgeHFTE_burst_ratio_delta_mean'] if stats['EdgeHFTE_burst_ratio_delta_mean'] is not None else float('nan'):>12.6f}",
                            f"{format_pct(stats['tail_gain_pct_mean']):>12}",
                            f"{format_pct(stats.get('occl_gain_pct_mean')):>12}",
                            f"{format_pct(stats.get(EDGE_CONSISTENCY_FIELD + '_mean')):>12}",
                            f"{stats['count']:>8}",
                        ]
                    )
                    print(" ".join(row_parts))


def main() -> None:
    args = parse_args()
    summary = summarize(args)
    sequence_summaries = summary.get("sequence_summaries") or []
    method_aggregates = summary.get("method_aggregates") or {}
    dataset_method_aggregates = summary.get("dataset_method_aggregates") or {}
    missing_baseline_groups = summary.get("missing_baseline_groups") or []
    manifest_gap_records = summary.get("manifest_gap_records") or []
    manifest_gap_reason_counts = summary.get("manifest_gap_reason_counts") or []
    filtered_row_reason_counts = summary.get("filtered_row_reason_counts") or []
    runs_missing_subset_manifest = summary.get("runs_missing_subset_manifest") or []
    unverified_subset_manifest_runs = summary.get("unverified_subset_manifest_runs") or []
    subset_manifest_runs_missing_hash_check = (
        summary.get("subset_manifest_runs_missing_hash_check") or []
    )
    provenance_attestation = _build_provenance_attestation(summary, args)
    provenance_attestation_digest = (
        provenance_attestation.get("provenance_attestation_sha256") or ""
    )
    surviving_run_ids = {
        str(entry.get("run_id"))
        for entry in sequence_summaries
        if entry.get("run_id") not in ("", None)
    }
    surviving_datasets = {
        str(entry.get("dataset"))
        for entry in sequence_summaries
        if entry.get("dataset") not in ("", None)
    }
    surviving_dataset_sequences = {
        (str(entry.get("dataset")), str(entry.get("sequence")))
        for entry in sequence_summaries
        if entry.get("dataset") not in ("", None)
        and entry.get("sequence") not in ("", None)
    }
    surviving_dataset_sequence_runs = {
        (
            str(entry.get("dataset")),
            str(entry.get("sequence")),
            str(entry.get("run_id")),
        )
        for entry in sequence_summaries
        if entry.get("dataset") not in ("", None)
        and entry.get("sequence") not in ("", None)
        and entry.get("run_id") not in ("", None)
    }
    surviving_dataset_sequence_run_methods = {
        (
            str(entry.get("dataset")),
            str(entry.get("sequence")),
            str(entry.get("run_id")),
            str(method.get("method")),
        )
        for entry in sequence_summaries
        if entry.get("dataset") not in ("", None)
        and entry.get("sequence") not in ("", None)
        and entry.get("run_id") not in ("", None)
        for method in (entry.get("methods") or [])
        if method.get("method") not in ("", None)
    }
    surviving_dataset_methods = {
        (str(dataset), str(method))
        for dataset, methods in dataset_method_aggregates.items()
        for method in methods.keys()
    }
    surviving_dataset_sequence_methods = {
        (str(entry.get("dataset")), str(entry.get("sequence")), str(method.get("method")))
        for entry in sequence_summaries
        if entry.get("dataset") not in ("", None)
        and entry.get("sequence") not in ("", None)
        for method in (entry.get("methods") or [])
        if method.get("method") not in ("", None)
    }
    emit_console_report(
        summary,
        args.dataset_report,
        args.manifest_report,
        args.manifest_report_fields,
        provenance_attestation_digest or None,
    )
    if args.summary_json:
        path = Path(args.summary_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2))
        print(f"\nWrote summary to {path}")
    if args.summary_digest:
        summary_digest_path = Path(args.summary_digest)
        summary_digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_value = summary.get("summary_sha256") or ""
        summary_digest_path.write_text(digest_value + "\n")
        print(f"Wrote summary digest to {summary_digest_path}")
    if args.input_digests_json:
        input_digests_path = Path(args.input_digests_json)
        input_digests_path.parent.mkdir(parents=True, exist_ok=True)
        input_digests_path.write_text(
            json.dumps(summary.get("input_fingerprints") or [], indent=2)
        )
        print(f"Wrote input digests JSON to {input_digests_path}")
    if args.input_digests_csv:
        input_digests_csv_path = Path(args.input_digests_csv)
        input_digests_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_input_digests_csv(summary, input_digests_csv_path)
        print(f"Wrote input digests CSV to {input_digests_csv_path}")
    if args.analyzer_digest:
        analyzer_digest_path = Path(args.analyzer_digest)
        analyzer_digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_value = summary.get("analyzer_sha256") or ""
        analyzer_digest_path.write_text(digest_value + "\n")
        print(f"Wrote analyzer digest to {analyzer_digest_path}")
    if args.tail_alerts_json:
        tail_alerts_path = Path(args.tail_alerts_json)
        tail_alerts_path.parent.mkdir(parents=True, exist_ok=True)
        tail_report = summary.get("tail_alert_report") or {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "baseline_method": args.baseline_method,
            "thresholds": {},
            "alert_count": 0,
            "alerts": [],
        }
        tail_alerts_path.write_text(json.dumps(tail_report, indent=2))
        print(f"Wrote tail alerts JSON to {tail_alerts_path}")
    if args.aggregate_summary_json:
        agg_json_path = Path(args.aggregate_summary_json)
        agg_json_path.parent.mkdir(parents=True, exist_ok=True)
        agg_json_path.write_text(json.dumps(summary["method_aggregates"], indent=2))
        print(f"Wrote per-method aggregates to {agg_json_path}")
    if args.aggregate_summary_csv:
        agg_csv_path = Path(args.aggregate_summary_csv)
        agg_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_aggregate_summary_csv(summary, agg_csv_path)
        print(f"Wrote per-method aggregate CSV to {agg_csv_path}")
    if args.dataset_summary_json:
        ds_path = Path(args.dataset_summary_json)
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        ds_path.write_text(json.dumps(summary["dataset_method_aggregates"], indent=2))
        print(f"Wrote per-dataset aggregates to {ds_path}")
    if args.dataset_summary_csv:
        ds_csv_path = Path(args.dataset_summary_csv)
        ds_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_dataset_summary_csv(summary, ds_csv_path)
        print(f"Wrote per-dataset aggregate CSV to {ds_csv_path}")
    if args.sequence_summary_json:
        seq_summary_path = Path(args.sequence_summary_json)
        seq_summary_path.parent.mkdir(parents=True, exist_ok=True)
        seq_summary_path.write_text(
            json.dumps(summary.get("sequence_method_aggregates") or {}, indent=2)
        )
        print(f"Wrote per-sequence aggregates to {seq_summary_path}")
    if args.sequence_summary_csv:
        seq_summary_csv_path = Path(args.sequence_summary_csv)
        seq_summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_sequence_summary_csv(summary, seq_summary_csv_path)
        print(f"Wrote per-sequence aggregate CSV to {seq_summary_csv_path}")
    if args.run_summary_json:
        run_summary_path = Path(args.run_summary_json)
        run_summary_path.parent.mkdir(parents=True, exist_ok=True)
        run_summary_path.write_text(json.dumps(summary.get("run_method_aggregates") or {}, indent=2))
        print(f"Wrote per-run aggregates to {run_summary_path}")
    if args.run_summary_csv:
        run_summary_csv_path = Path(args.run_summary_csv)
        run_summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_run_summary_csv(summary, run_summary_csv_path)
        print(f"Wrote per-run aggregate CSV to {run_summary_csv_path}")
    if args.coverage_ledger_json:
        coverage_ledger_path = Path(args.coverage_ledger_json)
        coverage_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        coverage_ledger_path.write_text(
            json.dumps(summary.get("coverage_ledger") or [], indent=2)
        )
        print(f"Wrote coverage ledger JSON to {coverage_ledger_path}")
    if args.coverage_ledger_csv:
        coverage_ledger_csv_path = Path(args.coverage_ledger_csv)
        coverage_ledger_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_coverage_ledger_csv(summary, coverage_ledger_csv_path)
        print(f"Wrote coverage ledger CSV to {coverage_ledger_csv_path}")
    if args.coverage_ledger_digest:
        coverage_ledger_digest_path = Path(args.coverage_ledger_digest)
        coverage_ledger_digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_value = summary.get("coverage_ledger_sha256") or ""
        coverage_ledger_digest_path.write_text(digest_value + "\n")
        print(f"Wrote coverage ledger digest to {coverage_ledger_digest_path}")
    if args.missing_baselines_json:
        missing_path = Path(args.missing_baselines_json)
        missing_path.parent.mkdir(parents=True, exist_ok=True)
        missing_path.write_text(json.dumps(missing_baseline_groups, indent=2))
        print(f"Wrote missing-baseline groups to {missing_path}")
    if args.missing_baselines_csv:
        missing_csv_path = Path(args.missing_baselines_csv)
        missing_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_missing_baselines_csv(summary, missing_csv_path)
        print(f"Wrote missing-baseline CSV to {missing_csv_path}")
    if args.sequence_provenance_json:
        seq_path = Path(args.sequence_provenance_json)
        seq_path.parent.mkdir(parents=True, exist_ok=True)
        seq_path.write_text(json.dumps(summary.get("sequence_summaries") or [], indent=2))
        print(f"Wrote sequence provenance JSON to {seq_path}")
    if args.sequence_provenance_csv:
        seq_csv_path = Path(args.sequence_provenance_csv)
        seq_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_sequence_provenance_csv(summary, seq_csv_path)
        print(f"Wrote sequence provenance CSV to {seq_csv_path}")
    if args.manifest_summary_json:
        manifest_path = Path(args.manifest_summary_json)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(summary["manifest_method_aggregates"], indent=2))
        print(f"Wrote per-manifest aggregates to {manifest_path}")
    if args.manifest_report_csv:
        manifest_csv_path = Path(args.manifest_report_csv)
        manifest_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_report_csv(summary, manifest_csv_path)
        print(f"Wrote manifest report CSV to {manifest_csv_path}")
    if args.manifest_provenance_json:
        manifest_prov_path = Path(args.manifest_provenance_json)
        manifest_prov_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_prov_path.write_text(
            json.dumps(summary.get("manifest_provenance") or [], indent=2)
        )
        print(f"Wrote manifest provenance JSON to {manifest_prov_path}")
    if args.manifest_coverage_json:
        manifest_cov_path = Path(args.manifest_coverage_json)
        manifest_cov_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_cov_path.write_text(
            json.dumps(summary.get("manifest_coverage_records") or [], indent=2)
        )
        print(f"Wrote manifest coverage JSON to {manifest_cov_path}")
    if args.manifest_coverage_csv:
        manifest_cov_csv_path = Path(args.manifest_coverage_csv)
        manifest_cov_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_coverage_csv(summary, manifest_cov_csv_path)
        print(f"Wrote manifest coverage CSV to {manifest_cov_csv_path}")
    if args.manifest_sequence_overlaps_json:
        overlap_path = Path(args.manifest_sequence_overlaps_json)
        overlap_path.parent.mkdir(parents=True, exist_ok=True)
        overlap_path.write_text(
            json.dumps(summary.get("manifest_sequence_overlaps") or [], indent=2)
        )
        print(f"Wrote manifest sequence overlaps JSON to {overlap_path}")
    if args.manifest_sequence_overlaps_csv:
        overlap_csv_path = Path(args.manifest_sequence_overlaps_csv)
        overlap_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_sequence_overlaps_csv(summary, overlap_csv_path)
        print(f"Wrote manifest sequence overlaps CSV to {overlap_csv_path}")
    if args.manifest_gap_json:
        manifest_gap_path = Path(args.manifest_gap_json)
        manifest_gap_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_gap_path.write_text(json.dumps(summary.get("manifest_gap_records") or [], indent=2))
        print(f"Wrote manifest gap report to {manifest_gap_path}")
    if args.manifest_gap_csv:
        manifest_gap_csv_path = Path(args.manifest_gap_csv)
        manifest_gap_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_gap_csv(summary, manifest_gap_csv_path)
        print(f"Wrote manifest gap CSV to {manifest_gap_csv_path}")
    if args.manifest_gap_reason_counts_json:
        manifest_gap_reason_counts_path = Path(args.manifest_gap_reason_counts_json)
        manifest_gap_reason_counts_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_gap_reason_counts_path.write_text(
            json.dumps(summary.get("manifest_gap_reason_counts") or [], indent=2)
        )
        print(f"Wrote manifest gap reason counts JSON to {manifest_gap_reason_counts_path}")
    if args.manifest_gap_reason_counts_csv:
        manifest_gap_reason_counts_csv_path = Path(args.manifest_gap_reason_counts_csv)
        manifest_gap_reason_counts_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_gap_reason_counts_csv(summary, manifest_gap_reason_counts_csv_path)
        print(f"Wrote manifest gap reason counts CSV to {manifest_gap_reason_counts_csv_path}")
    if args.manifest_gap_digest:
        manifest_gap_digest_path = Path(args.manifest_gap_digest)
        manifest_gap_digest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_gap_digest_value = summary.get("manifest_gap_sha256") or ""
        manifest_gap_digest_path.write_text(manifest_gap_digest_value + "\n")
        print(f"Wrote manifest gap digest to {manifest_gap_digest_path}")
    if args.method_provenance_json:
        method_prov_path = Path(args.method_provenance_json)
        method_prov_path.parent.mkdir(parents=True, exist_ok=True)
        method_prov_path.write_text(
            json.dumps(summary.get("method_provenance") or [], indent=2)
        )
        print(f"Wrote method provenance JSON to {method_prov_path}")
    if args.method_provenance_csv:
        method_prov_csv_path = Path(args.method_provenance_csv)
        method_prov_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_method_provenance_csv(summary, method_prov_csv_path)
        print(f"Wrote method provenance CSV to {method_prov_csv_path}")
    if args.filtered_rows_json:
        filtered_path = Path(args.filtered_rows_json)
        filtered_path.parent.mkdir(parents=True, exist_ok=True)
        filtered_path.write_text(
            json.dumps(summary.get("filtered_row_rejections") or [], indent=2)
        )
        print(f"Wrote filtered-row audit log to {filtered_path}")
    if args.filtered_rows_csv:
        filtered_csv_path = Path(args.filtered_rows_csv)
        filtered_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_filtered_rows_csv(summary, filtered_csv_path)
        print(f"Wrote filtered-row audit CSV to {filtered_csv_path}")
    if args.filtered_row_reason_counts_json:
        counts_path = Path(args.filtered_row_reason_counts_json)
        counts_path.parent.mkdir(parents=True, exist_ok=True)
        counts_path.write_text(
            json.dumps(summary.get("filtered_row_reason_counts") or [], indent=2)
        )
        print(f"Wrote filtered-row reason counts JSON to {counts_path}")
    if args.filtered_row_reason_counts_csv:
        counts_csv_path = Path(args.filtered_row_reason_counts_csv)
        counts_csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_filtered_row_reason_counts_csv(summary, counts_csv_path)
        print(f"Wrote filtered-row reason counts CSV to {counts_csv_path}")
    if args.filtered_rows_digest:
        filtered_digest_path = Path(args.filtered_rows_digest)
        filtered_digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_value = summary.get("filtered_row_sha256") or ""
        filtered_digest_path.write_text(digest_value + "\n")
        print(f"Wrote filtered-row digest to {filtered_digest_path}")
    if args.provenance_digest:
        provenance_digest_path = Path(args.provenance_digest)
        provenance_digest_path.parent.mkdir(parents=True, exist_ok=True)
        digest_value = summary.get("provenance_bundle_sha256") or ""
        provenance_digest_path.write_text(digest_value + "\n")
        print(f"Wrote provenance bundle digest to {provenance_digest_path}")
    if args.provenance_attestation_json:
        attestation_path = Path(args.provenance_attestation_json)
        attestation_path.parent.mkdir(parents=True, exist_ok=True)
        attestation_path.write_text(json.dumps(provenance_attestation, indent=2))
        print(f"Wrote provenance attestation JSON to {attestation_path}")
    if args.provenance_attestation_digest:
        attestation_digest_path = Path(args.provenance_attestation_digest)
        attestation_digest_path.parent.mkdir(parents=True, exist_ok=True)
        attestation_digest_value = provenance_attestation.get("provenance_attestation_sha256") or ""
        attestation_digest_path.write_text(attestation_digest_value + "\n")
        print(f"Wrote provenance attestation digest to {attestation_digest_path}")
    forbidden_reasons = []
    if args.forbid_filtered_reason:
        seen: set[str] = set()
        for reason in args.forbid_filtered_reason:
            if reason in seen:
                continue
            forbidden_reasons.append(reason)
            seen.add(reason)
    if forbidden_reasons:
        counts_by_reason = {
            entry.get("reason"): entry for entry in filtered_row_reason_counts
        }
        violations = []
        for reason in forbidden_reasons:
            row_entry = counts_by_reason.get(reason)
            row_count = int(row_entry.get("row_count") or 0) if row_entry else 0
            identifier_count = int(row_entry.get("identifier_count") or 0) if row_entry else 0
            if row_count > 0:
                violations.append(
                    f"{reason}: {row_count} row(s) across {identifier_count} identifier(s)"
                )
        if violations:
            preview = "; ".join(violations)
            raise SystemExit(
            "--forbid-filtered-reason detected forbidden filter rejections. "
            f"Resolve the listed issues or drop the flag: {preview}"
        )
    forbidden_manifest_gap_reasons: List[str] = []
    if args.forbid_manifest_gap_reason:
        seen: set[str] = set()
        for reason in args.forbid_manifest_gap_reason:
            if reason in seen:
                continue
            forbidden_manifest_gap_reasons.append(reason)
            seen.add(reason)
    if forbidden_manifest_gap_reasons:
        gap_counts_by_reason = {
            entry.get("reason"): entry for entry in manifest_gap_reason_counts
        }
        violations = []
        for reason in forbidden_manifest_gap_reasons:
            row_entry = gap_counts_by_reason.get(reason)
            row_count = int(row_entry.get("row_count") or 0) if row_entry else 0
            identifier_count = int(row_entry.get("identifier_count") or 0) if row_entry else 0
            if row_count > 0:
                violations.append(
                    f"{reason}: {row_count} row(s) across {identifier_count} identifier(s)"
                )
        if violations:
            preview = "; ".join(violations)
            raise SystemExit(
                "--forbid-manifest-gap-reason detected forbidden manifest requirement gaps. "
                f"Resolve the listed issues or drop the flag: {preview}"
            )
    if args.require_no_filtered_rows and filtered_row_reason_counts:
        preview_entries = []
        for entry in filtered_row_reason_counts[:5]:
            reason = entry.get("reason") or "unspecified"
            row_count = entry.get("row_count") or 0
            identifier_count = entry.get("identifier_count") or 0
            preview_entries.append(
                f"{reason}: {row_count} row(s) across {identifier_count} identifier(s)"
            )
        preview = "; ".join(preview_entries)
        remaining = len(filtered_row_reason_counts) - 5
        if remaining > 0:
            preview += f"; … {remaining} more reason(s)"
        raise SystemExit(
            "--require-no-filtered-rows detected filtered rows. "
            f"Resolve the gating issues or drop the flag: {preview}"
        )
    if args.require_manifest_gap_free and manifest_gap_records:
        def _describe_gap(entry: Dict[str, object]) -> str:
            run_id = entry.get("run_id") or "no-run-id"
            dataset_sequences = entry.get("dataset_sequences") or []
            dataset_desc = ", ".join(
                f"{item.get('dataset')}/{item.get('sequence')}" for item in dataset_sequences
            ) or "unspecified dataset/sequence"
            reasons = ", ".join(entry.get("reasons") or []) or "unspecified reason"
            return f"{run_id} [{dataset_desc}] -> {reasons}"

        preview = "; ".join(_describe_gap(entry) for entry in manifest_gap_records[:5])
        remaining = len(manifest_gap_records) - 5
        if remaining > 0:
            preview += f"; … {remaining} more"
        raise SystemExit(
            "--require-manifest-gap-free detected manifest requirement gaps: "
            f"{preview}. Resolve the manifest issues or drop the affected runs."
        )
    if args.require_manifest_gap_digest:
        manifest_gap_digest = (summary.get("manifest_gap_sha256") or "").lower()
        if manifest_gap_digest not in args.require_manifest_gap_digest:
            preview = ", ".join(args.require_manifest_gap_digest[:5])
            remaining = len(args.require_manifest_gap_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-manifest-gap-digest detected a mismatch between the manifest gap report "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{manifest_gap_digest or '<empty-digest>'}. Ensure the manifest gap artifacts match "
                "the archived fingerprints."
            )
    if args.require_filtered_rows_digest:
        filtered_rows_digest = (summary.get("filtered_row_sha256") or "").lower()
        if filtered_rows_digest not in args.require_filtered_rows_digest:
            preview = ", ".join(args.require_filtered_rows_digest[:5])
            remaining = len(args.require_filtered_rows_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-filtered-rows-digest detected a mismatch between the filtered-row audit log "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{filtered_rows_digest or '<empty-digest>'}. Ensure the filtered-row artifacts match "
                "the archived fingerprints."
            )
    if args.require_input_digest_map:
        fingerprint_map: Dict[str, str] = summary.get("input_fingerprint_map") or {}
        for required_path, expected_digest in args.require_input_digest_map.items():
            actual_digest = (fingerprint_map.get(required_path) or "").lower()
            if not actual_digest:
                raise SystemExit(
                    "--require-input-digest expected the analyzer to ingest "
                    f"{required_path}, but it was not present in --input. "
                    "Ensure the CSV path matches the analyzer invocation."
                )
            if actual_digest != expected_digest:
                raise SystemExit(
                    "--require-input-digest detected a mismatch between the expected "
                    f"SHA256 ({expected_digest}) for {required_path} and the analyzer's "
                    f"computed hash ({actual_digest or '<empty-digest>'}). Regenerate the "
                    "digest or inspect the CSV for tampering."
                )
    if args.require_provenance_digest:
        provenance_digest = (summary.get("provenance_bundle_sha256") or "").lower()
        if provenance_digest not in args.require_provenance_digest:
            preview = ", ".join(args.require_provenance_digest[:5])
            remaining = len(args.require_provenance_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-provenance-digest detected a mismatch between the combined provenance bundle "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{provenance_digest or '<empty-digest>'}. Ensure the manifest gap, filtered-row, and "
                "coverage ledger artifacts match the archived fingerprints."
            )
    if args.require_summary_digest:
        summary_digest = (summary.get("summary_sha256") or "").lower()
        if summary_digest not in args.require_summary_digest:
            preview = ", ".join(args.require_summary_digest[:5])
            remaining = len(args.require_summary_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-summary-digest detected a mismatch between the structured summary JSON "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{summary_digest or '<empty-digest>'}. Ensure the summary provenance file matches "
                "the archived fingerprint."
            )
    if args.require_analyzer_digest:
        analyzer_digest = (summary.get("analyzer_sha256") or "").lower()
        if analyzer_digest not in args.require_analyzer_digest:
            preview = ", ".join(args.require_analyzer_digest[:5])
            remaining = len(args.require_analyzer_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-analyzer-digest detected a mismatch between the analyzer script "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{analyzer_digest or '<empty-digest>'}. Ensure the analyzer binary matches "
                "the audited source."
            )
    if args.require_provenance_attestation_digest:
        attestation_digest_value = (provenance_attestation_digest or "").lower()
        if attestation_digest_value not in args.require_provenance_attestation_digest:
            preview = ", ".join(args.require_provenance_attestation_digest[:5])
            remaining = len(args.require_provenance_attestation_digest) - 5
            if remaining > 0:
                preview += f", … {remaining} more"
            raise SystemExit(
                "--require-provenance-attestation-digest detected a mismatch between the attestation JSON "
                f"and the expected SHA256 fingerprint(s). Expected one of [{preview}] but observed "
                f"{attestation_digest_value or '<empty-digest>'}. Ensure the attestation file (which captures "
                "the guard configuration plus digest snapshot) matches the archived fingerprint."
            )
    if args.require_manifest_metadata and runs_missing_subset_manifest:
        preview = ", ".join(runs_missing_subset_manifest[:5])
        remaining = len(runs_missing_subset_manifest) - 5
        if remaining > 0:
            preview += f"; … {remaining} more"
        raise SystemExit(
            "--require-manifest-metadata detected runs without subset manifest metadata. "
            f"Attach manifests or drop the runs: {preview}"
        )
    if args.require_verified_manifests and unverified_subset_manifest_runs:
        preview = ", ".join(unverified_subset_manifest_runs[:5])
        remaining = len(unverified_subset_manifest_runs) - 5
        if remaining > 0:
            preview += f"; … {remaining} more"
        raise SystemExit(
            "--require-verified-manifests detected runs with unverified manifests. "
            f"Verify the manifests or drop the runs: {preview}"
        )
    if args.require_manifest_hash_checks and subset_manifest_runs_missing_hash_check:
        preview = ", ".join(subset_manifest_runs_missing_hash_check[:5])
        remaining = len(subset_manifest_runs_missing_hash_check) - 5
        if remaining > 0:
            preview += f"; … {remaining} more"
        raise SystemExit(
            "--require-manifest-hash-checks detected runs missing manifest hash coverage. "
            f"Provide hash files or verification or drop the runs: {preview}"
        )
    if args.require_baseline_coverage and missing_baseline_groups:
        missing_desc = "; ".join(
            f"{entry['dataset']}/{entry['sequence']} (run {entry['run_id']})"
            for entry in missing_baseline_groups
        )
        raise SystemExit(
            "Baseline coverage was required, but the following dataset/sequence/run groups were missing "
            f"the baseline method: {missing_desc}"
        )
    if args.require_method:
        required_methods: List[str] = []
        seen_methods: set[str] = set()
        for raw in args.require_method:
            method_name = (raw or "").strip()
            if not method_name or method_name in seen_methods:
                continue
            seen_methods.add(method_name)
            required_methods.append(method_name)
        missing_methods = [
            method_name for method_name in required_methods if method_name not in method_aggregates
        ]
        if missing_methods:
            preview = ", ".join(missing_methods[:5])
            remaining = len(missing_methods) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-method detected missing method coverage after filtering. "
                f"Restore the method rows or drop the requirement: {preview}"
            )
    if args.require_run_id:
        required_run_ids: List[str] = []
        seen_run_ids: set[str] = set()
        for raw in args.require_run_id:
            value = (raw or "").strip()
            if not value or value in seen_run_ids:
                continue
            seen_run_ids.add(value)
            required_run_ids.append(value)
        missing_run_ids = [run_id for run_id in required_run_ids if run_id not in surviving_run_ids]
        if missing_run_ids:
            preview = ", ".join(missing_run_ids[:5])
            remaining = len(missing_run_ids) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-run-id detected missing run_id coverage after filtering. "
                f"Ensure the manifests survive gating or drop the requirement: {preview}"
            )
    if args.require_dataset:
        required_datasets: List[str] = []
        seen_datasets: set[str] = set()
        for raw in args.require_dataset:
            value = (raw or "").strip()
            if not value or value in seen_datasets:
                continue
            seen_datasets.add(value)
            required_datasets.append(value)
        missing_datasets = [
            dataset for dataset in required_datasets if dataset not in surviving_datasets
        ]
        if missing_datasets:
            preview = ", ".join(missing_datasets[:5])
            remaining = len(missing_datasets) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset detected missing dataset coverage after filtering. "
                f"Restore the dataset rows or drop the requirement: {preview}"
            )
    if args.require_dataset_method:
        missing_pairs = [
            pair for pair in args.require_dataset_method if pair not in surviving_dataset_methods
        ]
        if missing_pairs:
            preview = ", ".join(f"{dataset}:{method}" for dataset, method in missing_pairs[:5])
            remaining = len(missing_pairs) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset-method detected missing dataset/method coverage after filtering. "
                f"Restore those rows or drop the requirement: {preview}"
            )
    if args.require_dataset_sequence_method:
        missing_triples = [
            triple
            for triple in args.require_dataset_sequence_method
            if triple not in surviving_dataset_sequence_methods
        ]
        if missing_triples:
            preview = ", ".join(
                f"{dataset}/{sequence}:{method}"
                for dataset, sequence, method in missing_triples[:5]
            )
            remaining = len(missing_triples) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset-sequence-method detected missing dataset/sequence/method coverage "
                f"after filtering. Restore those captures or drop the requirement: {preview}"
            )
    if args.require_dataset_sequence:
        missing_pairs = [
            pair for pair in args.require_dataset_sequence if pair not in surviving_dataset_sequences
        ]
        if missing_pairs:
            preview = ", ".join(f"{dataset}/{sequence}" for dataset, sequence in missing_pairs[:5])
            remaining = len(missing_pairs) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset-sequence detected missing dataset/sequence coverage after filtering. "
                f"Restore those captures or drop the requirement: {preview}"
            )
    if args.require_dataset_sequence_run:
        missing_triples = [
            triple
            for triple in args.require_dataset_sequence_run
            if triple not in surviving_dataset_sequence_runs
        ]
        if missing_triples:
            preview = ", ".join(
                f"{dataset}/{sequence}@{run_id}"
                for dataset, sequence, run_id in missing_triples[:5]
            )
            remaining = len(missing_triples) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset-sequence-run detected missing dataset/sequence/run coverage after filtering. "
                f"Restore those manifest shards or drop the requirement: {preview}"
            )
    if args.require_dataset_sequence_run_method:
        missing_quads = [
            quad
            for quad in args.require_dataset_sequence_run_method
            if quad not in surviving_dataset_sequence_run_methods
        ]
        if missing_quads:
            preview = ", ".join(
                f"{dataset}/{sequence}@{run_id}:{method}"
                for dataset, sequence, run_id, method in missing_quads[:5]
            )
            remaining = len(missing_quads) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-dataset-sequence-run-method detected missing dataset/sequence/run/method coverage after filtering. "
                f"Restore those captures or drop the requirement: {preview}"
            )
    if args.require_coverage_ledger_digest:
        actual_digest = (summary.get("coverage_ledger_sha256") or "").lower()
        if actual_digest not in args.require_coverage_ledger_digest:
            preview = ", ".join(args.require_coverage_ledger_digest[:5])
            remaining = len(args.require_coverage_ledger_digest) - 5
            if remaining > 0:
                preview += f"; … {remaining} more"
            raise SystemExit(
                "--require-coverage-ledger-digest detected a mismatch. "
                f"Expected one of [{preview}] but the analyzer computed {actual_digest or 'no digest'}."
            )


if __name__ == "__main__":
    main()
