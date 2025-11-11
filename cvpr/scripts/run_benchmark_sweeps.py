#!/usr/bin/env python3
"""Batch launcher for quick/temporal benchmark sweeps with auto artifact capture.

The script reads a JSON specification describing one or more runs and shells out
through :mod:`cvpr.scripts.sweep_notebook_utils` so every invocation inherits the
`--auto-console-report-output` / `--auto-manifest-output` plumbing (plus a
deterministic ``run_id`` when one is not provided).

Example spec (JSON):

```json
{
  "defaults": {
    "dataset": "datasets/benchmark_minimal",
    "summary_dir": "results/sweeps",
    "summary_suffix": "_summary.json",
    "extra_args": ["--cpu-only"],
    "env": {"CUDA_VISIBLE_DEVICES": ""},
    "tags": ["smoke"]
  },
  "runs": [
    {
      "name": "quick_list",
      "runner": "quick",
      "list_only": true,
      "summary_dir": "results/sweeps/previews",
      "summary_suffix": "_preview.json",
      "extra_args": ["--sequence-patterns", "vid_test_*"],
      "tags": ["preview", "quick"]
    },
    {
      "name": "temporal_subset",
      "runner": "temporal",
      "extra_args": [
        "--sequence-names", "vid_test_10s",
        "--max-frames", "5",
        "--min-frames", "2"
      ],
      "tags": ["temporal"]
    }
  ]
}
```

Usage:

```bash
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --report results/minimal_sweeps_report.json
# Override the dataset (for runs that don't set one explicitly) without editing the spec:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --dataset datasets/benchmark_minimal_v2
# Force the dataset override across every run (even runs that set their own dataset paths):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --dataset datasets/benchmark_alt --force-dataset --dry-run
# Inject env overrides across all runs:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --env CUDA_VISIBLE_DEVICES=0 --env SWEEP_DEBUG=1
# Load env overrides from files (KEY=VALUE per line; repeat flag for multiple files):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --env-file configs/sweep.env --dry-run
# Append additional harness args without editing the spec (repeat per token):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --extra-arg --enable-new-mode --extra-arg 1
# Exclude individual runs by name (or use --only to target a subset):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --exclude-run temporal_subset --dry-run
# Restrict execution to the quick harness only (repeat flag for multi-runner specs):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --runner quick --dry-run
# Match runs by glob name pattern instead of enumerating each one manually:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --name-pattern "temporal_*" --dry-run
# Drop runs via glob exclusions without listing every name explicitly:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --exclude-pattern "quick_*" --dry-run
# Restrict runs to datasets that match a Unix shell glob:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --dataset-pattern "datasets/*minimal" --dry-run
# Skip datasets via glob patterns (helpful for temp overrides or sharded data):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --exclude-dataset-pattern "*/bench_*_staging" --dry-run
# Require datasets to exist on disk before executing (skips missing ones with context):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --require-existing-dataset --dry-run
# Resume a large spec starting from a specific run name:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --start-from temporal_subset
# Execute only the preview/list-only runs when you just need manifest coverage:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --only-list-only --dry-run
# Skip preview-only/list-only runs while executing the rest of the spec:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --skip-list-only --dry-run
# Require runs to include every specified tag (useful for multi-tag suites):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --require-tag smoke --require-tag slow
# Require runs to include tags matching every glob pattern:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --require-tag-pattern "preview_*" --require-tag-pattern "*nightly"
# Match tags via glob patterns (helpful when suites share tag prefixes):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --include-tag-pattern "preview*"
# Exclude runs whose tags match glob patterns (repeat flag for multiple patterns):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --exclude-tag-pattern "temp_*" --dry-run
# Append ad-hoc tags across every run to annotate this sweep invocation:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --append-tag nightly --append-tag ci_sha=deadbeef --dry-run
# List the tags that survive filtering (implies --dry-run):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-tags
# Inspect the surviving runs (names/runners/datasets) without touching the spec:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-runs
# Export the filtered run names to re-use them in other tooling or scripts:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.txt --dry-run
# Emit the filtered names plus runner/dataset/run_id metadata for spreadsheets (format auto-detects from suffix):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.csv --dry-run
# Trim CSV/JSON/JSONL exports down to specific columns (comma-separated or repeat the flag):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.csv --write-selected-columns name,run_id --dry-run
# Use preset column groups (e.g., minimal/plan/ids) to avoid repeating long lists:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.jsonl --write-selected-columns plan --dry-run
# Discover the available columns/presets before exporting:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns
# Focus the column catalog on env-related columns/presets before exporting:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-filter env
# Use glob/regex filters to target specific columns or presets:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-filter "run*" --list-selected-columns-filter-mode glob
# Preview how specific --write-selected-columns inputs would resolve (and capture them in the JSON catalog):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-resolve plan --list-selected-columns-resolve "plan,dataset"
# Emit the column catalog (columns + descriptions/aliases/presets + column_presets + metadata) as JSON for automation:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format json
# Publish a Markdown table version of the catalog for docs/reviews:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format markdown \
    --list-selected-columns-output results/column_catalog.md
# Generate an embeddable HTML catalog (handy for dashboards/Wikis):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format html \
    --list-selected-columns-output results/column_catalog.html
# The HTML renderer now emits a responsive "Jump to" nav, coverage badges, gap links,
# and color-coded missing-value cells so reviewers can skim large catalogs quickly.
# Export the catalog as CSV for spreadsheets:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format csv \
    --list-selected-columns-output results/column_catalog.csv
# Force a catalog delimiter (e.g., semicolons) regardless of suffix inference:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format csv \
    --list-selected-columns-delimiter semicolon
# Record a custom delimiter override in the catalog metadata (even for JSON/text outputs):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format json \
    --list-selected-columns-delimiter tab
# Auto-detect text vs JSON output by pairing --list-selected-columns-format auto with a destination suffix:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.json
# Auto-detect structured JSON when pointing at a .json.gz destination (format inference honors the suffix):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.json.gz
# Auto-detect Markdown output by targeting a .md/.markdown/.mdown/.mkd/.mkdn destination while using format auto-detection:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.md
# Auto-detect HTML output by pointing at a .html/.htm/.xhtml destination while using format auto-detection:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.xhtml
# Auto-detect CSV output from a .csv suffix while using format auto-detection:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.csv
# Auto-detect TSV/pipe-delimited catalogs (tab/pipe delimiters picked from the suffix):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format auto \
    --list-selected-columns-output results/column_catalog.tsv
# Enforce minimum coverage (warn by default) so automation notices when metadata regresses:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-coverage-threshold descriptions=95
# Fail the run when coverage falls below thresholds:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-coverage-threshold descriptions=95 \
    --list-selected-columns-coverage-threshold presets=90 \
    --list-selected-columns-coverage-fail
# Persist the structured catalog to disk for tooling:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --list-selected-columns --list-selected-columns-format json \
    --list-selected-columns-output results/column_catalog.json
# Export TSV output by auto-detecting the format from the .tsv suffix and overriding the delimiter:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.tsv --write-selected-delimiter tab --dry-run
# Capture the filtered run metadata as JSON for scripting (format auto-detects from suffix):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.json --dry-run
# Emit newline-delimited JSON so streaming tools can consume per-run rows:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.jsonl --dry-run
# Structured JSON/JSONL exports include the filtered order plus run_id/extra_args/env metadata per row.
# Stream the structured selection metadata to stdout in JSON form:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names - --write-selected-format json --dry-run
# Stream newline-delimited JSON rows to stdout:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names - --write-selected-format jsonl --dry-run
# Auto-detect gzip compression by targeting a .json.gz/.jsonl.gz/.csv.gz destination:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --write-selected-names results/filtered_runs.json.gz --dry-run
# Limit runs using an external allowlist (one name per line, '#' comments allowed):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --only-file configs/selected_runs.txt --dry-run
# Drop runs listed in an external blocklist file:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --exclude-run-file configs/skip_these.txt --dry-run
# Fail fast when CLI/file filters reference runs that aren't in the spec:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --only quick_list --exclude-run missing_entry --fail-on-missing-filter-names --dry-run
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --only-file configs/selected_runs.txt --fail-on-missing-filter-names --dry-run
# Attach free-form notes to the JSON report for downstream auditing:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --report results/minimal_sweeps_report.json \
    --report-note "owner=vision" --report-note "nightly smoke"
# Limit execution to the first matching run (after filters). Helpful when smoke-testing a large spec:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --max-runs 1 --dry-run
# Guard against overly aggressive filters by requiring at least two runs to survive:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --min-runs 2 --dry-run
# Emit the JSON report to stdout (useful for piping into jq, tee, etc.):
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --report -
# Capture the filtered execution plan without touching the spec file:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --plan-output results/latest_plan.json --dry-run
# Preview selections without executing the harnesses:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --include-tag preview --dry-run
# Randomize run order (deterministically) to distribute load while testing:
python cvpr/scripts/run_benchmark_sweeps.py specs/minimal.json \
    --shuffle-seed 42 --dry-run
```
"""
from __future__ import annotations

import argparse
import csv
import gzip
import html
import io
import json
import os
import random
from collections import Counter
import fnmatch
import hashlib
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Collection, Mapping, MutableMapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sweep_notebook_utils as sweeps


DEFAULT_DATASET = Path("datasets/benchmark_minimal")
DEFAULT_SELECTED_NAME_FIELDS: tuple[str, ...] = (
    "position",
    "name",
    "runner",
    "dataset",
    "summary_output",
    "list_only",
    "run_id",
    "extra_args",
    "env",
    "tags",
)
DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS: dict[str, str] = {
    "position": "1-based order of the run after filtering.",
    "name": "Run name defined in the spec.",
    "runner": "Harness used for the run (quick/temporal).",
    "dataset": "Resolved dataset path or identifier.",
    "summary_output": "Summary artifact path if provided.",
    "list_only": "Flag indicating preview/list_only runs.",
    "run_id": "Deterministic identifier passed to harnesses.",
    "extra_args": "Additional CLI args (serialized as a single string).",
    "env": "Environment overrides emitted as KEY=VALUE pairs.",
    "tags": "Attached tag list for the run.",
}
_SELECTED_NAME_FIELD_ALIASES: dict[str, str] = {
    field: field for field in DEFAULT_SELECTED_NAME_FIELDS
}
_SELECTED_NAME_FIELD_ALIASES.update(
    {
        "run-id": "run_id",
        "summary": "summary_output",
        "summary-output": "summary_output",
        "list-only": "list_only",
        "extra-args": "extra_args",
        "env-vars": "env",
        "environment": "env",
        "tag": "tags",
    }
)
_SELECTED_NAME_COLUMN_PRESETS: dict[str, tuple[str, ...]] = {
    "minimal": ("name",),
    "names": ("name",),
    "ids": ("name", "run_id"),
    "plan": ("position", "name", "runner", "dataset", "run_id"),
    "metadata": DEFAULT_SELECTED_NAME_FIELDS,
}
_SELECTED_NAME_PRESET_DESCRIPTIONS: dict[str, str] = {
    "minimal": "Only the run names (handy for quick allowlists).",
    "names": "Alias of minimal; includes just the run names.",
    "ids": "Run names plus their deterministic run_id values.",
    "plan": "Columns required to recreate the filtered ordering and context.",
    "metadata": "Full metadata payload (default selection when unspecified).",
}


@dataclass(frozen=True)
class SelectedNameColumnSelection:
    """Represents the resolved columns plus any presets used to generate them."""

    columns: tuple[str, ...]
    presets: tuple[str, ...]


@dataclass(frozen=True)
class RunSpec:
    """Single benchmark specification loaded from JSON."""

    name: str
    runner: str  # "quick" or "temporal"
    dataset: Path
    summary_output: Path | None
    list_only: bool
    extra_args: tuple[str, ...]
    run_id: str | None
    env: Mapping[str, str] | None
    tags: tuple[str, ...]


@dataclass(frozen=True)
class ExecutedRun:
    """Metadata captured after executing a run."""

    spec: RunSpec
    command: Sequence[str]
    artifacts: sweeps.SweepArtifacts
    returncode: int


@dataclass(frozen=True)
class ReportEntry:
    """Row persisted in the optional JSON report."""

    spec: RunSpec
    status: str  # "completed", "failed", "skipped_existing", etc.
    started_at: datetime
    completed_at: datetime
    command: Sequence[str] | None = None
    artifacts: sweeps.SweepArtifacts | None = None
    returncode: int | None = None
    error: str | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class SpecDefaults:
    """Optional defaults applied to each run in the spec."""

    dataset: Path | None = None
    runner: str | None = None
    list_only: bool | None = None
    extra_args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    summary_dir: Path | None = None
    summary_suffix: str = "_summary.json"
    tags: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch multiple benchmark sweeps with auto artifact capture.")
    parser.add_argument(
        "spec",
        type=Path,
        help="JSON file describing the runs (see module docstring for the schema).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Override the dataset path for runs that rely on defaults (explicit run-level datasets still win).",
    )
    parser.add_argument(
        "--force-dataset",
        action="store_true",
        help="Apply --dataset across every run, even when the spec already sets a dataset path.",
    )
    parser.add_argument(
        "--require-existing-dataset",
        action="store_true",
        help="Skip runs whose dataset path does not exist on disk before execution.",
    )
    parser.add_argument(
        "--env",
        dest="cli_env",
        action="append",
        metavar="KEY=VALUE",
        help="Set/override environment variables across every run (repeatable).",
    )
    parser.add_argument(
        "--env-file",
        dest="env_files",
        type=Path,
        action="append",
        help="Load KEY=VALUE entries (one per line) from the given file and apply them to every run (repeatable).",
    )
    parser.add_argument(
        "--extra-arg",
        dest="extra_args_override",
        action="append",
        help="Append an additional argument to every harness invocation (repeat once per token).",
    )
    parser.add_argument(
        "--only",
        dest="only",
        action="append",
        help="Restrict execution to the named runs (repeatable). Defaults to all runs.",
    )
    parser.add_argument(
        "--only-file",
        dest="only_files",
        action="append",
        type=Path,
        help="Load allowed run names from a newline-delimited file (repeatable).",
    )
    parser.add_argument(
        "--exclude-run",
        dest="exclude_runs",
        action="append",
        help="Skip runs matching the provided names (repeatable).",
    )
    parser.add_argument(
        "--exclude-run-file",
        dest="exclude_run_files",
        action="append",
        type=Path,
        help="Load run names to skip from a newline-delimited file (repeatable).",
    )
    parser.add_argument(
        "--fail-on-missing-filter-names",
        action="store_true",
        help="Exit with an error if any --only/--exclude-run/--only-file/--exclude-run-file entries do not match the spec.",
    )
    parser.add_argument(
        "--runner",
        dest="allowed_runners",
        choices=("quick", "temporal"),
        action="append",
        help="Restrict execution to runs using the specified harness (repeatable).",
    )
    parser.add_argument(
        "--name-pattern",
        dest="name_patterns",
        action="append",
        help="Filter runs by Unix shell-style glob patterns applied to run names (repeatable).",
    )
    parser.add_argument(
        "--exclude-pattern",
        dest="exclude_name_patterns",
        action="append",
        help="Skip runs whose names match the provided Unix shell-style glob patterns (repeatable).",
    )
    parser.add_argument(
        "--dataset-pattern",
        dest="dataset_patterns",
        action="append",
        help="Filter runs by Unix shell-style glob patterns applied to dataset paths (repeatable).",
    )
    parser.add_argument(
        "--exclude-dataset-pattern",
        dest="exclude_dataset_patterns",
        action="append",
        help="Skip runs whose dataset paths match the provided Unix shell-style glob patterns (repeatable).",
    )
    parser.add_argument(
        "--start-from",
        help="Skip runs until the named entry is reached (matching run executes; previous runs are recorded as skipped).",
    )
    parser.add_argument(
        "--include-tag",
        dest="include_tags",
        action="append",
        help="Restrict execution to runs containing at least one matching tag (repeatable).",
    )
    parser.add_argument(
        "--include-tag-pattern",
        dest="include_tag_patterns",
        action="append",
        help="Restrict execution to runs whose tags match the provided glob pattern(s).",
    )
    parser.add_argument(
        "--exclude-tag",
        dest="exclude_tags",
        action="append",
        help="Skip runs containing any of the provided tags (repeatable).",
    )
    parser.add_argument(
        "--exclude-tag-pattern",
        dest="exclude_tag_patterns",
        action="append",
        help="Skip runs whose tags match the provided glob pattern(s).",
    )
    parser.add_argument(
        "--require-tag",
        dest="require_tags",
        action="append",
        help="Require runs to include all provided tags before execution (repeatable).",
    )
    parser.add_argument(
        "--require-tag-pattern",
        dest="require_tag_patterns",
        action="append",
        help="Require runs to include tags matching each provided glob pattern (repeatable).",
    )
    parser.add_argument(
        "--append-tag",
        dest="append_tags",
        action="append",
        help="Append tags to every run (repeatable). Useful for annotating sweeps without editing the spec.",
    )
    parser.add_argument(
        "--list-tags",
        action="store_true",
        help="Print the unique tags and their counts after filtering instead of executing harnesses (implies --dry-run).",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List the surviving runs (name, runner, dataset, tags) after filtering (implies --dry-run).",
    )
    parser.add_argument(
        "--list-selected-columns",
        action="store_true",
        help="Print available --write-selected-columns values (columns + presets) and exit.",
    )
    parser.add_argument(
        "--list-selected-columns-format",
        choices=("text", "json", "markdown", "html", "csv", "auto"),
        default="text",
        help=(
            "Output format for --list-selected-columns reference (defaults to text; "
            "use 'markdown' for a table view, 'html' for dashboards, 'csv' for spreadsheets, "
            "or 'auto' to infer from --list-selected-columns-output suffix)."
        ),
    )
    parser.add_argument(
        "--list-selected-columns-output",
        dest="list_selected_columns_output",
        help="Write the --list-selected-columns reference to this path (directories are created as needed; use '-' for stdout).",
    )
    parser.add_argument(
        "--list-selected-columns-delimiter",
        dest="list_selected_columns_delimiter",
        help=(
            "Override the catalog delimiter used for CSV exports (accepts single characters or named values "
            "like 'tab', 'pipe', 'semicolon'); the override is also recorded in the catalog metadata even when "
            "another format is selected."
        ),
    )
    parser.add_argument(
        "--list-selected-columns-filter",
        dest="list_selected_columns_filters",
        action="append",
        help="Filter the --list-selected-columns output to matching column/preset names or descriptions (repeatable).",
    )
    parser.add_argument(
        "--list-selected-columns-filter-mode",
        choices=("contains", "glob", "regex"),
        default="contains",
        help="Match behavior for --list-selected-columns-filter (substring contains by default; supports glob/regex).",
    )
    parser.add_argument(
        "--list-selected-columns-resolve",
        dest="list_selected_columns_resolve",
        action="append",
        help=(
            "Preview how --write-selected-columns inputs would resolve while listing the catalog (repeat flag or use commas"
            " to test multiple combinations)."
        ),
    )
    parser.add_argument(
        "--list-selected-columns-coverage-threshold",
        dest="list_selected_columns_coverage_thresholds",
        action="append",
        help=(
            "Require description/preset/alias coverage to meet the provided percentage (format kind=percent; "
            "kind must be descriptions/presets/aliases; repeat flag for multiples)."
        ),
    )
    parser.add_argument(
        "--list-selected-columns-coverage-fail",
        action="store_true",
        help="Treat --list-selected-columns-coverage-threshold shortfalls as errors instead of warnings.",
    )
    parser.add_argument(
        "--write-selected-names",
        type=Path,
        help="Write the filtered run names to this file (defaults to one per line). Use '-' for stdout.",
    )
    parser.add_argument(
        "--write-selected-format",
        choices=("text", "csv", "json", "jsonl", "ndjson", "auto"),
        default=None,
        help="Format for --write-selected-names output. Defaults to 'auto', which infers from the destination suffix (falls back to 'text').",
    )
    parser.add_argument(
        "--write-selected-delimiter",
        type=str,
        help="Delimiter used for CSV exports. Accepts named values like 'tab'/'pipe' or any single character (defaults to ',').",
    )
    parser.add_argument(
        "--write-selected-columns",
        dest="write_selected_columns",
        action="append",
        help=(
            "Restrict CSV/JSON/JSONL exports to specific columns (position,name,runner,dataset,summary_output,list_only,"
            "run_id,extra_args,env,tags) or presets (minimal,names,ids,plan,metadata). Accepts comma-separated lists and"
            " may be repeated. Defaults to all columns."
        ),
    )
    parser.add_argument(
        "--report-note",
        dest="report_notes",
        action="append",
        help="Attach free-form notes to the generated report metadata (repeatable).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path to write a JSON report summarizing commands + artifacts.",
    )
    parser.add_argument(
        "--plan-output",
        type=Path,
        help="Optional path to write the filtered execution plan as JSON (use '-' for stdout).",
    )
    parser.add_argument(
        "--python",
        dest="python_executable",
        default=None,
        help="Python interpreter used to launch the harnesses (defaults to the current interpreter).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first failing harness invocation instead of continuing through the spec.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip runs whose target summary output already exists (useful for resuming large specs).",
    )
    parser.add_argument(
        "--only-list-only",
        action="store_true",
        help="Restrict execution to runs marked list_only in the spec (others are skipped).",
    )
    parser.add_argument(
        "--skip-list-only",
        action="store_true",
        help="Skip runs marked list_only in the spec (useful when preview-only entries shouldn't execute).",
    )
    parser.add_argument(
        "--summary-dir",
        type=Path,
        help="Override the summary directory for runs without an explicit summary_output.",
    )
    parser.add_argument(
        "--summary-suffix",
        help="Override the suffix appended to each auto-generated summary filename (defaults to spec/defaults).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the spec and report metadata without executing the harnesses.",
    )
    parser.add_argument(
        "--min-runs",
        type=int,
        help="Require at least this many runs to survive filtering; exits with an error if unmet.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        help="Maximum number of runs to execute after filtering (0 executes none). Useful for smoke tests.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        help="Randomize run order using the provided seed (omit to preserve the spec order).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    invoked_args = tuple(sys.argv[1:])
    working_dir = Path.cwd()
    list_selected_columns_only = bool(getattr(args, "list_selected_columns", False))
    requested_list_selected_columns_format = getattr(args, "list_selected_columns_format", "text")
    list_selected_columns_format = requested_list_selected_columns_format
    list_selected_columns_filter_mode = getattr(args, "list_selected_columns_filter_mode", "contains")
    list_selected_columns_filters = _normalize_list_selected_column_filters(
        getattr(args, "list_selected_columns_filters", None)
    )
    list_selected_columns_resolve_inputs = tuple(getattr(args, "list_selected_columns_resolve", None) or ())
    list_selected_columns_coverage_thresholds = _parse_selected_column_coverage_thresholds(
        getattr(args, "list_selected_columns_coverage_thresholds", None)
    )
    list_selected_columns_coverage_fail = bool(getattr(args, "list_selected_columns_coverage_fail", False))
    requested_list_selected_columns_delimiter = getattr(args, "list_selected_columns_delimiter", None)
    normalized_list_selected_columns_delimiter = None
    if requested_list_selected_columns_delimiter:
        normalized_list_selected_columns_delimiter = _normalize_selected_names_delimiter(
            requested_list_selected_columns_delimiter
        )
    list_selected_columns_output_target = getattr(args, "list_selected_columns_output", None)
    list_selected_columns_output_path = None
    if list_selected_columns_output_target and list_selected_columns_output_target != "-":
        list_selected_columns_output_path = Path(list_selected_columns_output_target).expanduser()
    if requested_list_selected_columns_format == "auto":
        if list_selected_columns_output_path is not None:
            inferred_reference_format = _infer_list_selected_columns_format(list_selected_columns_output_path)
            list_selected_columns_format = inferred_reference_format
            if inferred_reference_format != "text":
                print(
                    f"[sweeps] Auto-detected --list-selected-columns-format={inferred_reference_format} "
                    f"based on destination '{list_selected_columns_output_target}'",
                    flush=True,
                )
        else:
            list_selected_columns_format = "text"
    if not list_selected_columns_only and requested_list_selected_columns_format != "text":
        raise ValueError("--list-selected-columns-format requires --list-selected-columns.")
    if list_selected_columns_filters and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-filter requires --list-selected-columns.")
    if list_selected_columns_filter_mode != "contains" and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-filter-mode requires --list-selected-columns.")
    if list_selected_columns_resolve_inputs and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-resolve requires --list-selected-columns.")
    if list_selected_columns_output_target and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-output requires --list-selected-columns.")
    if requested_list_selected_columns_delimiter and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-delimiter requires --list-selected-columns.")
    if list_selected_columns_coverage_thresholds and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-coverage-threshold requires --list-selected-columns.")
    if list_selected_columns_coverage_fail and not list_selected_columns_only:
        raise ValueError("--list-selected-columns-coverage-fail requires --list-selected-columns.")
    if list_selected_columns_only:
        _print_selected_column_reference(
            list_selected_columns_format,
            list_selected_columns_filters,
            list_selected_columns_filter_mode,
            list_selected_columns_resolve_inputs,
            list_selected_columns_output_path,
            list_selected_columns_coverage_thresholds,
            list_selected_columns_coverage_fail,
            normalized_list_selected_columns_delimiter,
        )
        return 0
    list_tags_only = bool(getattr(args, "list_tags", False))
    list_runs_only = bool(getattr(args, "list_runs", False))
    write_selected_names_path = args.write_selected_names
    write_selected_names_compressed = False
    if write_selected_names_path is not None:
        write_selected_names_compressed = _selected_names_destination_uses_gzip(write_selected_names_path)
    requested_csv_delimiter = getattr(args, "write_selected_delimiter", None)
    if requested_csv_delimiter and write_selected_names_path is None:
        raise ValueError("--write-selected-delimiter requires --write-selected-names.")
    normalized_csv_delimiter = (
        _normalize_selected_names_delimiter(requested_csv_delimiter) if requested_csv_delimiter else None
    )
    requested_write_selected_format = getattr(args, "write_selected_format", None) or "auto"
    if requested_write_selected_format == "ndjson":
        requested_write_selected_format = "jsonl"
    if write_selected_names_path is None and requested_write_selected_format not in {"auto", "text"}:
        raise ValueError("--write-selected-format requires --write-selected-names.")
    inferred_csv_delimiter = None
    if write_selected_names_path is not None:
        write_selected_names_format = _resolve_selected_names_format(
            write_selected_names_path, requested_write_selected_format
        )
        inferred_csv_delimiter = _infer_csv_delimiter_from_suffix(write_selected_names_path)
        if (
            requested_write_selected_format == "auto"
            and write_selected_names_format != "text"
            and str(write_selected_names_path) != "-"
        ):
            print(
                f"[sweeps] Auto-detected --write-selected-format={write_selected_names_format} "
                f"based on destination '{write_selected_names_path}'",
                flush=True,
            )
    else:
        write_selected_names_format = requested_write_selected_format
    if normalized_csv_delimiter and write_selected_names_format != "csv":
        raise ValueError("--write-selected-delimiter only applies to CSV exports.")
    csv_delimiter = None
    if write_selected_names_path and write_selected_names_format == "csv":
        csv_delimiter = normalized_csv_delimiter or inferred_csv_delimiter or ","
        if normalized_csv_delimiter is None and inferred_csv_delimiter and inferred_csv_delimiter != ",":
            readable = _describe_delimiter(inferred_csv_delimiter)
            print(
                f"[sweeps] Auto-selected '{readable}' delimiter for --write-selected-names={write_selected_names_path}",
                flush=True,
            )
    raw_selected_columns = tuple(args.write_selected_columns or ())
    if raw_selected_columns and write_selected_names_path is None:
        raise ValueError("--write-selected-columns requires --write-selected-names.")
    selected_column_selection = _parse_selected_name_columns(raw_selected_columns)
    if selected_column_selection:
        selected_name_columns = selected_column_selection.columns
        selected_name_column_presets = selected_column_selection.presets
    else:
        selected_name_columns = None
        selected_name_column_presets = ()
    if selected_name_columns and write_selected_names_format == "text":
        raise ValueError("--write-selected-columns only applies to CSV/JSON/JSONL exports.")
    report_column_metadata: Sequence[str] | None = None
    report_column_presets: Sequence[str] | None = None
    if write_selected_names_path:
        if write_selected_names_format == "text":
            report_column_metadata = ("name",)
        else:
            report_column_metadata = tuple(selected_name_columns or DEFAULT_SELECTED_NAME_FIELDS)
            report_column_presets = tuple(selected_name_column_presets) if selected_name_column_presets else None
    fail_on_missing_filter_names = bool(getattr(args, "fail_on_missing_filter_names", False))
    if list_tags_only and not args.dry_run:
        print("[sweeps] --list-tags implies --dry-run; skipping harness execution.", flush=True)
        args.dry_run = True
    if list_runs_only and not args.dry_run:
        print("[sweeps] --list-runs implies --dry-run; skipping harness execution.", flush=True)
        args.dry_run = True
    if args.max_runs is not None and args.max_runs < 0:
        raise ValueError("--max-runs must be >= 0.")
    if args.min_runs is not None and args.min_runs < 0:
        raise ValueError("--min-runs must be >= 0.")
    if args.max_runs is not None and args.min_runs is not None and args.min_runs > args.max_runs:
        raise ValueError("--min-runs cannot exceed --max-runs.")
    env_file_paths = tuple(args.env_files or ())
    file_env_override = _parse_env_files(env_file_paths)
    cli_inline_env = _parse_cli_env(args.cli_env)
    cli_env_override = _merge_env(file_env_override, cli_inline_env)
    append_tags = tuple(str(tag) for tag in (args.append_tags or ()))
    if append_tags:
        tags_desc = ", ".join(append_tags)
        print(f"[sweeps] Appending tags to every run: {tags_desc}", flush=True)
    report_notes = tuple(str(note) for note in (args.report_notes or ()))
    if report_notes:
        notes_desc = "; ".join(report_notes)
        print(f"[sweeps] Attaching report note(s): {notes_desc}", flush=True)
    run_specs = _load_spec(
        args.spec,
        dataset_override=args.dataset,
        force_dataset_override=args.force_dataset,
        summary_dir_override=args.summary_dir,
        summary_suffix_override=args.summary_suffix,
        env_override=cli_env_override,
        extra_args_override=args.extra_args_override,
        cli_tags=append_tags,
    )
    shuffle_seed = args.shuffle_seed
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(run_specs)
        print(f"[sweeps] Shuffled run order with seed {shuffle_seed}", flush=True)
    spec_names = {spec.name for spec in run_specs}
    cli_only_names = tuple(args.only or ())
    only_file_paths = tuple(args.only_files or ())
    exclude_run_file_paths = tuple(args.exclude_run_files or ())
    selected = set(cli_only_names)
    selected_from_files = _load_name_filter_files(only_file_paths)
    if selected_from_files:
        selected.update(selected_from_files)
        sources = ", ".join(str(path) for path in only_file_paths)
        print(
            f"[sweeps] Loaded {len(selected_from_files)} run(s) from --only-file source(s): {sources}",
            flush=True,
        )
    missing_only_cli_names = tuple(sorted(name for name in cli_only_names if name not in spec_names))
    if missing_only_cli_names:
        severity = "ERROR" if fail_on_missing_filter_names else "WARNING"
        message = _describe_missing_filter_names("--only flags", missing_only_cli_names)
        print(f"[sweeps] {severity}: {message}", flush=True)
    missing_only_file_names = tuple(sorted(name for name in selected_from_files if name not in spec_names))
    if missing_only_file_names:
        severity = "ERROR" if fail_on_missing_filter_names else "WARNING"
        message = _describe_missing_filter_names("--only-file sources", missing_only_file_names)
        print(f"[sweeps] {severity}: {message}", flush=True)
    cli_excluded_names = tuple(args.exclude_runs or ())
    excluded_runs = set(cli_excluded_names)
    excluded_from_files = _load_name_filter_files(exclude_run_file_paths)
    if excluded_from_files:
        excluded_runs.update(excluded_from_files)
        sources = ", ".join(str(path) for path in exclude_run_file_paths)
        print(
            f"[sweeps] Loaded {len(excluded_from_files)} run(s) from --exclude-run-file source(s): {sources}",
            flush=True,
        )
    missing_excluded_cli_names = tuple(sorted(name for name in cli_excluded_names if name not in spec_names))
    if missing_excluded_cli_names:
        severity = "ERROR" if fail_on_missing_filter_names else "WARNING"
        message = _describe_missing_filter_names("--exclude-run flags", missing_excluded_cli_names)
        print(f"[sweeps] {severity}: {message}", flush=True)
    missing_excluded_file_names = tuple(sorted(name for name in excluded_from_files if name not in spec_names))
    if missing_excluded_file_names:
        severity = "ERROR" if fail_on_missing_filter_names else "WARNING"
        message = _describe_missing_filter_names("--exclude-run-file sources", missing_excluded_file_names)
        print(f"[sweeps] {severity}: {message}", flush=True)
    missing_filter_names = any(
        (
            missing_only_cli_names,
            missing_only_file_names,
            missing_excluded_cli_names,
            missing_excluded_file_names,
        )
    )
    if fail_on_missing_filter_names and missing_filter_names:
        print("[sweeps] Aborting because --fail-on-missing-filter-names is set.", flush=True)
        return 1
    allowed_runners = set(args.allowed_runners or [])
    name_patterns = tuple(args.name_patterns or ())
    exclude_name_patterns = tuple(args.exclude_name_patterns or ())
    dataset_patterns = tuple(args.dataset_patterns or ())
    exclude_dataset_patterns = tuple(args.exclude_dataset_patterns or ())
    include_tags = set(args.include_tags or [])
    exclude_tags = set(args.exclude_tags or [])
    require_tags = set(args.require_tags or [])
    include_tag_patterns = tuple(args.include_tag_patterns or ())
    exclude_tag_patterns = tuple(args.exclude_tag_patterns or ())
    require_tag_patterns = tuple(args.require_tag_patterns or ())
    start_from_name = args.start_from
    start_target_found = start_from_name is None
    start_reached = start_from_name is None
    report_entries: list[ReportEntry] = []
    executed_count = 0
    max_runs = args.max_runs
    min_runs_required = args.min_runs
    max_runs_notice_emitted = False
    planned_specs: list[RunSpec] = []

    for spec in run_specs:
        if not start_reached:
            if spec.name == start_from_name:
                start_reached = True
                start_target_found = True
            else:
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_before_start",
                    reason=f"waiting for --start-from {start_from_name}",
                )
                continue
        if selected and spec.name not in selected:
            allowed = ", ".join(sorted(selected))
            _record_skip(
                report_entries,
                spec,
                status="skipped_unselected_name",
                reason=f"not selected via --only (allowed: {allowed})",
            )
            continue
        if excluded_runs and spec.name in excluded_runs:
            _record_skip(
                report_entries,
                spec,
                status="skipped_excluded_name",
                reason="matched --exclude-run filter",
            )
            continue
        if name_patterns and not any(fnmatch.fnmatch(spec.name, pattern) for pattern in name_patterns):
            patterns_desc = ", ".join(name_patterns)
            _record_skip(
                report_entries,
                spec,
                status="skipped_name_pattern",
                reason=f"name '{spec.name}' not in --name-pattern filter ({patterns_desc})",
            )
            continue
        if exclude_name_patterns:
            matching_patterns = [pattern for pattern in exclude_name_patterns if fnmatch.fnmatch(spec.name, pattern)]
            if matching_patterns:
                patterns_desc = ", ".join(matching_patterns)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_excluded_pattern",
                    reason=f"name '{spec.name}' matched excluded pattern(s): {patterns_desc}",
                )
                continue
        dataset_str = str(spec.dataset)
        if dataset_patterns and not any(fnmatch.fnmatch(dataset_str, pattern) for pattern in dataset_patterns):
            patterns_desc = ", ".join(dataset_patterns)
            _record_skip(
                report_entries,
                spec,
                status="skipped_dataset_pattern",
                reason=f"dataset '{dataset_str}' not in --dataset-pattern filter ({patterns_desc})",
            )
            continue
        if exclude_dataset_patterns:
            matching_dataset_patterns = [
                pattern for pattern in exclude_dataset_patterns if fnmatch.fnmatch(dataset_str, pattern)
            ]
            if matching_dataset_patterns:
                patterns_desc = ", ".join(matching_dataset_patterns)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_excluded_dataset_pattern",
                    reason=f"dataset '{dataset_str}' matched excluded pattern(s): {patterns_desc}",
                )
                continue
        if args.require_existing_dataset and not spec.dataset.exists():
            _record_skip(
                report_entries,
                spec,
                status="skipped_missing_dataset",
                reason=f"dataset '{dataset_str}' not found on disk (--require-existing-dataset)",
            )
            continue
        if allowed_runners and spec.runner not in allowed_runners:
            allowed = ", ".join(sorted(allowed_runners))
            _record_skip(
                report_entries,
                spec,
                status="skipped_runner_filter",
                reason=f"runner '{spec.runner}' not in --runner filter ({allowed})",
            )
            continue
        spec_tags = set(spec.tags)
        if include_tags and spec_tags.isdisjoint(include_tags):
            missing = ", ".join(sorted(include_tags))
            _record_skip(
                report_entries,
                spec,
                status="skipped_missing_tag",
                reason=f"missing required tag(s): {missing}",
            )
            continue
        if include_tag_patterns:
            matched_include_pattern = False
            for pattern in include_tag_patterns:
                if any(fnmatch.fnmatch(tag, pattern) for tag in spec_tags):
                    matched_include_pattern = True
                    break
            if not matched_include_pattern:
                patterns_desc = ", ".join(include_tag_patterns)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_missing_tag_pattern",
                    reason=f"missing tag(s) matching pattern(s): {patterns_desc}",
                )
                continue
        if require_tags and not require_tags.issubset(spec_tags):
            missing = ", ".join(sorted(require_tags.difference(spec_tags)))
            _record_skip(
                report_entries,
                spec,
                status="skipped_missing_required_tag",
                reason=f"missing --require-tag(s): {missing}",
            )
            continue
        if require_tag_patterns:
            missing_patterns = [
                pattern for pattern in require_tag_patterns if not any(fnmatch.fnmatch(tag, pattern) for tag in spec_tags)
            ]
            if missing_patterns:
                patterns_desc = ", ".join(missing_patterns)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_missing_required_tag_pattern",
                    reason=f"missing --require-tag-pattern match(es): {patterns_desc}",
                )
                continue
        if exclude_tags:
            overlapping = sorted(exclude_tags.intersection(spec_tags))
            if overlapping:
                overlap_str = ", ".join(overlapping)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_excluded_tag",
                    reason=f"matched excluded tag(s): {overlap_str}",
                )
                continue
        if exclude_tag_patterns:
            matching_patterns = [
                pattern for pattern in exclude_tag_patterns if any(fnmatch.fnmatch(tag, pattern) for tag in spec_tags)
            ]
            if matching_patterns:
                patterns_desc = ", ".join(matching_patterns)
                _record_skip(
                    report_entries,
                    spec,
                    status="skipped_excluded_tag_pattern",
                    reason=f"matched excluded tag pattern(s): {patterns_desc}",
                )
                continue
        if args.only_list_only and not spec.list_only:
            _record_skip(
                report_entries,
                spec,
                status="skipped_not_list_only",
                reason="non-list_only run skipped via --only-list-only",
            )
            continue
        if args.skip_list_only and spec.list_only:
            _record_skip(
                report_entries,
                spec,
                status="skipped_list_only",
                reason="list_only run skipped via --skip-list-only",
            )
            continue
        if max_runs is not None and executed_count >= max_runs:
            if not max_runs_notice_emitted:
                print(f"[sweeps] Reached --max-runs limit ({max_runs}); stopping further runs.", flush=True)
                max_runs_notice_emitted = True
            _record_skip(
                report_entries,
                spec,
                status="skipped_after_max_runs",
                reason=f"reached --max-runs limit ({max_runs})",
            )
            continue
        if args.skip_existing and _summary_already_exists(spec):
            skip_reason = f"found existing summary at {spec.summary_output}"
            _record_skip(
                report_entries,
                spec,
                status="skipped_existing",
                reason=skip_reason,
            )
            continue
        if args.dry_run:
            planned_specs.append(spec)
            _record_dry_run(report_entries, spec)
            executed_count += 1
            continue
        planned_specs.append(spec)
        print(f"[sweeps] Running '{spec.name}' via {spec.runner} harness...", flush=True)
        start_time = datetime.now(tz=timezone.utc)
        try:
            result = _execute_spec(spec, args.python_executable)
        except Exception as exc:  # pragma: no cover - subprocess errors bubble here
            end_time = datetime.now(tz=timezone.utc)
            error_msg = str(exc)
            print(f"[sweeps] Run '{spec.name}' failed: {error_msg}", flush=True)
            report_entries.append(
                ReportEntry(
                    spec=spec,
                    status="failed",
                    started_at=start_time,
                    completed_at=end_time,
                    error=error_msg,
                )
            )
            executed_count += 1
            if args.fail_fast:
                raise
            continue
        end_time = datetime.now(tz=timezone.utc)
        report_entries.append(
            ReportEntry(
                spec=spec,
                status="completed",
                started_at=start_time,
                completed_at=end_time,
                command=result.command,
                artifacts=result.artifacts,
                returncode=result.returncode,
            )
        )
        executed_count += 1
        _print_artifacts(result)

    if start_from_name and not start_target_found:
        print(
            f"[sweeps] Warning: --start-from target '{start_from_name}' was never encountered.",
            flush=True,
        )
    min_runs_failed = False
    if min_runs_required is not None and executed_count < min_runs_required:
        min_runs_failed = True
        print(
            f"[sweeps] Error: only {executed_count} run(s) survived filtering but --min-runs requires {min_runs_required}.",
            flush=True,
        )
    summary = _summarize_entries(report_entries)
    if min_runs_required is not None:
        summary["min_runs_required"] = min_runs_required
        summary["min_runs_actual"] = executed_count
        summary["min_runs_satisfied"] = not min_runs_failed
    missing_filter_details: dict[str, list[str]] = {}
    missing_filter_counts: dict[str, int] = {}

    def _capture_missing(label: str, names: Sequence[str]) -> None:
        if names:
            missing_filter_details[label] = list(names)
            missing_filter_counts[label] = len(names)

    _capture_missing("only_flags", missing_only_cli_names)
    _capture_missing("only_files", missing_only_file_names)
    _capture_missing("exclude_flags", missing_excluded_cli_names)
    _capture_missing("exclude_files", missing_excluded_file_names)
    if missing_filter_details:
        summary["missing_filter_names"] = missing_filter_details
        summary["missing_filter_name_counts"] = missing_filter_counts
    report_options = _collect_report_options(
        spec_path=args.spec,
        dataset_override=args.dataset,
        force_dataset_override=args.force_dataset,
        summary_dir_override=args.summary_dir,
        summary_suffix_override=args.summary_suffix,
        cli_env_override=cli_env_override,
        env_files=env_file_paths,
        selected_names=selected,
        only_files=only_file_paths,
        only_file_missing_names=missing_only_file_names,
        only_missing_names=missing_only_cli_names,
        excluded_names=excluded_runs,
        exclude_run_files=exclude_run_file_paths,
        exclude_run_file_missing_names=missing_excluded_file_names,
        exclude_run_missing_names=missing_excluded_cli_names,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
        include_tag_patterns=include_tag_patterns,
        exclude_tag_patterns=exclude_tag_patterns,
        require_tag_patterns=require_tag_patterns,
        require_tags=require_tags,
        append_tags=append_tags,
        allowed_runners=allowed_runners,
        name_patterns=name_patterns,
        exclude_name_patterns=exclude_name_patterns,
        dataset_patterns=dataset_patterns,
        exclude_dataset_patterns=exclude_dataset_patterns,
        skip_existing=args.skip_existing,
        skip_list_only=args.skip_list_only,
        require_existing_dataset=args.require_existing_dataset,
        dry_run=args.dry_run,
        max_runs=max_runs,
        fail_fast=args.fail_fast,
        python_executable=args.python_executable,
        extra_args_override=args.extra_args_override,
        start_from=start_from_name,
        shuffle_seed=shuffle_seed,
        plan_output=args.plan_output,
        report_notes=report_notes,
        only_list_only=args.only_list_only,
        list_tags_only=list_tags_only,
        list_runs_only=list_runs_only,
        write_selected_names=write_selected_names_path,
        write_selected_names_format=write_selected_names_format,
        write_selected_names_compressed=write_selected_names_compressed,
        write_selected_names_delimiter=csv_delimiter,
        write_selected_names_columns=report_column_metadata,
        write_selected_names_column_presets=report_column_presets,
        min_runs=min_runs_required,
        fail_on_missing_filter_names=fail_on_missing_filter_names,
        argv=invoked_args,
        working_dir=working_dir,
    )
    if args.report:
        _write_report(
            args.report,
            args.spec,
            report_entries,
            summary=summary,
            options=report_options,
        )
    if args.plan_output:
        _write_plan(
            args.plan_output,
            planned_specs,
            spec_path=args.spec,
            options=report_options,
        )
    _print_summary(summary)
    if list_tags_only:
        _print_tag_listing(planned_specs)
    if list_runs_only:
        _print_run_listing(planned_specs)
    if write_selected_names_path:
        _write_selected_names(
            write_selected_names_path,
            planned_specs,
            fmt=write_selected_names_format,
            compressed=write_selected_names_compressed,
            csv_delimiter=csv_delimiter or ",",
            columns=selected_name_columns,
        )
    exit_code = _exit_code_from_entries(report_entries)
    if min_runs_failed:
        exit_code = 1
    return exit_code


def _summary_already_exists(spec: RunSpec) -> bool:
    if not spec.summary_output:
        return False
    return spec.summary_output.exists()


def _record_skip(
    report_entries: list[ReportEntry],
    spec: RunSpec,
    *,
    status: str,
    reason: str,
) -> None:
    timestamp = datetime.now(tz=timezone.utc)
    print(f"[sweeps] Skipping '{spec.name}' ({reason})", flush=True)
    report_entries.append(
        ReportEntry(
            spec=spec,
            status=status,
            started_at=timestamp,
            completed_at=timestamp,
            skip_reason=reason,
        )
    )


def _record_dry_run(report_entries: list[ReportEntry], spec: RunSpec) -> None:
    timestamp = datetime.now(tz=timezone.utc)
    summary_desc = str(spec.summary_output) if spec.summary_output else "None"
    print(
        "[sweeps] Dry run '{name}': runner={runner}, dataset={dataset}, summary={summary}".format(
            name=spec.name,
            runner=spec.runner,
            dataset=spec.dataset,
            summary=summary_desc,
        ),
        flush=True,
    )
    report_entries.append(
        ReportEntry(
            spec=spec,
            status="dry_run",
            started_at=timestamp,
            completed_at=timestamp,
            skip_reason="dry run (no harness execution requested)",
        )
    )


def _load_spec(
    path: Path,
    *,
    dataset_override: Path | None = None,
    force_dataset_override: bool = False,
    summary_dir_override: Path | None = None,
    summary_suffix_override: str | None = None,
    env_override: Mapping[str, str] | None = None,
    extra_args_override: Sequence[str] | None = None,
    cli_tags: Sequence[str] | None = None,
) -> list[RunSpec]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Spec JSON must define a non-empty 'runs' list.")
    defaults = _parse_defaults(data.get("defaults"))
    cli_extra_args = tuple(str(arg) for arg in extra_args_override or ())
    cli_tags_tuple = tuple(str(tag) for tag in (cli_tags or ()))
    return [
        _parse_run(
            idx,
            entry,
            defaults,
            dataset_override=dataset_override,
            force_dataset_override=force_dataset_override,
            summary_dir_override=summary_dir_override,
            summary_suffix_override=summary_suffix_override,
            env_override=env_override,
            extra_args_override=cli_extra_args,
            cli_tags=cli_tags_tuple,
        )
        for idx, entry in enumerate(runs)
    ]


def _parse_run(
    idx: int,
    payload: Mapping[str, Any],
    defaults: SpecDefaults,
    *,
    dataset_override: Path | None,
    force_dataset_override: bool,
    summary_dir_override: Path | None,
    summary_suffix_override: str | None,
    env_override: Mapping[str, str] | None,
    extra_args_override: Sequence[str],
    cli_tags: Sequence[str],
) -> RunSpec:
    if "name" not in payload:
        raise ValueError(f"Run #{idx} missing required 'name'.")
    name = str(payload["name"])
    runner = str(payload.get("runner", defaults.runner or "quick")).lower()
    if runner not in {"quick", "temporal"}:
        raise ValueError(f"{name}: runner must be 'quick' or 'temporal' (got {runner!r}).")
    if force_dataset_override and dataset_override:
        dataset = dataset_override
    elif "dataset" in payload:
        dataset = Path(payload["dataset"])
    elif dataset_override:
        dataset = dataset_override
    elif defaults.dataset:
        dataset = defaults.dataset
    else:
        dataset = DEFAULT_DATASET
    run_summary_dir = Path(payload["summary_dir"]) if "summary_dir" in payload else None
    run_summary_suffix = str(payload["summary_suffix"]) if "summary_suffix" in payload else None
    summary_output_raw = payload.get("summary_output")
    if summary_output_raw:
        summary_output = Path(summary_output_raw)
    else:
        effective_summary_dir = summary_dir_override or run_summary_dir or defaults.summary_dir
        if effective_summary_dir:
            effective_suffix = summary_suffix_override or run_summary_suffix or defaults.summary_suffix
            summary_output = effective_summary_dir / f"{name}{effective_suffix}"
        else:
            summary_output = None
    if "list_only" in payload:
        list_only = bool(payload["list_only"])
    elif defaults.list_only is not None:
        list_only = defaults.list_only
    else:
        list_only = False
    default_extra_args = defaults.extra_args or ()
    run_extra_args = tuple(str(arg) for arg in payload.get("extra_args", []))
    cli_extra_args = tuple(str(arg) for arg in extra_args_override or ())
    extra_args = default_extra_args + run_extra_args + cli_extra_args
    run_id = payload.get("run_id")
    env_mapping = _merge_env(defaults.env, _parse_env(payload.get("env")))
    env_mapping = _merge_env(env_mapping, env_override)
    default_tags = defaults.tags or ()
    run_tags = _parse_tags(payload.get("tags"))
    cli_tag_tuple = tuple(str(tag) for tag in cli_tags)
    tag_chunks: list[tuple[str, ...]] = []
    if default_tags:
        tag_chunks.append(default_tags)
    if run_tags:
        tag_chunks.append(run_tags)
    if cli_tag_tuple:
        tag_chunks.append(cli_tag_tuple)
    if tag_chunks:
        merged_tags = tuple(dict.fromkeys(tag for chunk in tag_chunks for tag in chunk))
    else:
        merged_tags = ()
    return RunSpec(
        name=name,
        runner=runner,
        dataset=dataset,
        summary_output=summary_output,
        list_only=list_only,
        extra_args=extra_args,
        run_id=str(run_id) if run_id is not None else None,
        env=env_mapping,
        tags=merged_tags,
    )


def _parse_env(raw_env: Any) -> Mapping[str, str] | None:
    if raw_env is None:
        return None
    if not isinstance(raw_env, Mapping):
        raise ValueError("env must be an object mapping string keys to values.")
    parsed: dict[str, str] = {}
    for key, value in raw_env.items():
        if not isinstance(key, str):
            raise ValueError("env keys must be strings.")
        parsed[key] = str(value)
    return parsed


def _parse_cli_env(raw_cli_env: Sequence[str] | None) -> Mapping[str, str] | None:
    if not raw_cli_env:
        return None
    parsed: dict[str, str] = {}
    for entry in raw_cli_env:
        if "=" not in entry:
            raise ValueError("--env values must use KEY=VALUE syntax.")
        key, value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("--env values must include a non-empty key.")
        parsed[key] = value
    return parsed


def _parse_env_files(paths: Sequence[Path] | None) -> Mapping[str, str] | None:
    if not paths:
        return None
    merged: dict[str, str] = {}
    for env_path in paths:
        with env_path.open("r", encoding="utf-8") as handle:
            for idx, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    raise ValueError(f"{env_path}: line {idx} must use KEY=VALUE syntax.")
                key, value = line.split("=", 1)
                key = key.strip()
                if not key:
                    raise ValueError(f"{env_path}: line {idx} is missing a key before '='.")
                merged[key] = value
    return merged


def _load_name_filter_files(paths: Sequence[Path] | None) -> tuple[str, ...]:
    """Return run names parsed from newline-delimited files."""

    if not paths:
        return ()
    names: list[str] = []
    for file_path in paths:
        with file_path.open("r", encoding="utf-8") as handle:
            for idx, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                names.append(line)
    return tuple(names)


def _describe_missing_filter_names(source_label: str, missing_names: Sequence[str]) -> str:
    preview = ", ".join(missing_names[:5])
    extra = ""
    if len(missing_names) > 5:
        extra = f", ... (+{len(missing_names) - 5} more)"
    return "{count} run(s) from {label} were not found in the spec. First missing: {preview}{extra}".format(
        count=len(missing_names),
        label=source_label,
        preview=preview,
        extra=extra,
    )


def _selected_names_destination_uses_gzip(path: Path) -> bool:
    """Return True when the output path requests gzip compression."""

    return bool(path.suffixes and path.suffixes[-1].lower() == ".gz")


def _resolve_selected_names_format(path: Path, requested_format: str) -> str:
    """Infer the writer format when the user chooses auto-detection."""

    if requested_format != "auto":
        return requested_format
    target = str(path)
    if target == "-":
        return "text"
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    if suffixes:
        last = suffixes[-1]
        if last in {".csv", ".tsv", ".tab", ".psv"}:
            return "csv"
        if last == ".json":
            return "json"
        if last in {".jsonl", ".ndjson"}:
            return "jsonl"
        if last in {".txt", ".text"}:
            return "text"
    return "text"


def _infer_csv_delimiter_from_suffix(path: Path | None) -> str | None:
    """Infer a delimiter for CSV-style exports when the suffix suggests one."""

    if path is None:
        return None
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    if not suffixes:
        return None
    last = suffixes[-1]
    if last in {".tsv", ".tab"}:
        return "\t"
    if last == ".psv":
        return "|"
    return None


def _normalize_selected_names_delimiter(raw_value: str) -> str:
    """Return a CSV delimiter from user input, supporting named shortcuts."""

    normalized = raw_value.strip()
    if not normalized:
        raise ValueError("--write-selected-delimiter cannot be empty.")
    lowered = normalized.lower()
    keyword_map = {
        "tab": "\t",
        "\\t": "\t",
        "pipe": "|",
        "bar": "|",
        "semicolon": ";",
        "semi": ";",
        "comma": ",",
        "space": " ",
    }
    if lowered in keyword_map:
        return keyword_map[lowered]
    if len(normalized) == 1:
        return normalized
    raise ValueError(
        "--write-selected-delimiter must be a single character or a named value such as 'tab', 'pipe', or 'semicolon'."
    )


def _describe_delimiter(delimiter: str) -> str:
    """Provide a human-friendly label for CLI diagnostics."""

    mapping = {
        "\t": "tab",
        "|": "pipe",
        ";": "semicolon",
        " ": "space",
        ",": "comma",
    }
    return mapping.get(delimiter, delimiter)


def _infer_list_selected_columns_format(destination: Path) -> str:
    """Infer --list-selected-columns format from the destination suffix."""

    suffixes = [suffix.lower() for suffix in destination.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    if suffixes:
        last = suffixes[-1]
        if last in {".json", ".jsonl", ".ndjson"}:
            return "json"
        if last in {".md", ".markdown", ".mdown", ".mkd", ".mkdn", ".mkdown"}:
            return "markdown"
        if last in {".html", ".htm", ".xhtml"}:
            return "html"
        if last in {".csv", ".tsv", ".tab", ".psv"}:
            return "csv"
    return "text"


def _normalize_list_selected_column_filters(raw_filters: Sequence[str] | None) -> tuple[str, ...]:
    """Return a normalized tuple of --list-selected-columns-filter values."""

    if not raw_filters:
        return ()
    normalized: list[str] = []
    seen: set[str] = set()
    for chunk in raw_filters:
        if chunk is None:
            continue
        pieces = str(chunk).split(",")
        for piece in pieces:
            candidate = piece.strip()
            if not candidate:
                continue
            lowered = candidate.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            normalized.append(candidate)
    return tuple(normalized)


def _parse_selected_column_coverage_thresholds(raw_thresholds: Sequence[str] | None) -> dict[str, float]:
    """Parse CLI thresholds of the form kind=percent into a normalized mapping."""

    if not raw_thresholds:
        return {}
    normalized: dict[str, float] = {}
    valid_keys = {"descriptions", "presets", "aliases"}
    for raw in raw_thresholds:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(
                "--list-selected-columns-coverage-threshold must look like kind=percent (e.g. descriptions=90)."
            )
        key, value_text = text.split("=", 1)
        key = key.strip().lower()
        if key not in valid_keys:
            raise ValueError(
                "--list-selected-columns-coverage-threshold kind must be one of {valid} (got {value!r}).".format(
                    valid=", ".join(sorted(valid_keys)),
                    value=key,
                )
            )
        try:
            value = float(value_text)
        except ValueError as error:
            raise ValueError(
                "--list-selected-columns-coverage-threshold percent must be numeric (got {value!r}).".format(
                    value=value_text
                )
            ) from error
        if not 0 <= value <= 100:
            raise ValueError(
                "--list-selected-columns-coverage-threshold percent must be between 0 and 100 (got {value}).".format(
                    value=value_text
                )
            )
        normalized[key] = value
    return normalized


def _print_selected_column_reference(
    output_format: str = "text",
    filters: Sequence[str] | None = None,
    filter_mode: str = "contains",
    resolve_inputs: Sequence[str] | None = None,
    output_path: Path | None = None,
    coverage_thresholds: Mapping[str, float] | None = None,
    coverage_fail: bool = False,
    csv_delimiter_override: str | None = None,
) -> None:
    """Display the available --write-selected-columns fields/presets for quick discovery."""

    def emit_lines(lines: Sequence[str]) -> None:
        if output_path is None:
            for line in lines:
                print(line, flush=True)
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(lines)
        if lines:
            content += "\n"
        if output_path.suffixes and output_path.suffixes[-1].lower() == ".gz":
            with gzip.open(output_path, "wt", encoding="utf-8") as handle:
                handle.write(content)
        else:
            output_path.write_text(content, encoding="utf-8")

    destination_label = "-"
    is_compressed_destination = False
    suffixes_without_compression: tuple[str, ...] = ()
    if output_path is not None:
        destination_label = str(output_path)
        suffixes = [suffix.lower() for suffix in output_path.suffixes]
        is_compressed_destination = bool(suffixes and suffixes[-1] == ".gz")
        if is_compressed_destination:
            suffixes_without_compression = tuple(suffixes[:-1])
        else:
            suffixes_without_compression = tuple(suffixes)

    csv_suffix_detected = bool(
        suffixes_without_compression and suffixes_without_compression[-1] == ".csv"
    )
    inferred_catalog_delimiter = _infer_csv_delimiter_from_suffix(output_path)
    csv_metadata_relevant = (
        output_format == "csv" or bool(inferred_catalog_delimiter) or csv_suffix_detected
    )
    catalog_csv_delimiter = None
    delimiter_source = None
    if csv_delimiter_override:
        catalog_csv_delimiter = csv_delimiter_override
        delimiter_source = "cli"
        csv_metadata_relevant = True
    elif inferred_catalog_delimiter:
        catalog_csv_delimiter = inferred_catalog_delimiter
        delimiter_source = "suffix"
    if csv_metadata_relevant:
        if catalog_csv_delimiter is None:
            catalog_csv_delimiter = ","
        delimiter_source = delimiter_source or ("suffix" if inferred_catalog_delimiter else "default")
    delimiter_label = _describe_delimiter(catalog_csv_delimiter) if catalog_csv_delimiter else None

    filters = tuple(value.strip() for value in (filters or ()) if value and value.strip())
    if filter_mode not in {"contains", "glob", "regex"}:
        raise ValueError(f"Unsupported filter mode: {filter_mode}.")
    lowered_filters = tuple(value.lower() for value in filters)
    preview_inputs = tuple(
        str(value).strip()
        for value in (resolve_inputs or ())
        if value is not None and str(value).strip()
    )
    preview_resolved: list[dict[str, Any]] = []
    alias_map: dict[str, list[str]] = {}
    for alias, canonical in _SELECTED_NAME_FIELD_ALIASES.items():
        alias_map.setdefault(canonical, []).append(alias)
    for raw_value in preview_inputs:
        selection = _parse_selected_name_columns([raw_value])
        if selection is None:
            continue
        preview_resolved.append(
            {
                "input": raw_value,
                "columns": list(selection.columns),
                "presets": list(selection.presets),
            }
        )

    if not filters:
        matcher = None
    elif filter_mode == "regex":
        compiled_patterns = []
        for pattern in filters:
            try:
                compiled_patterns.append(re.compile(pattern, re.IGNORECASE))
            except re.error as exc:
                raise ValueError(
                    "--list-selected-columns-filter regex '{value}' is invalid: {error}".format(
                        value=pattern,
                        error=exc,
                    )
                ) from exc

        def matcher(token: str | None) -> bool:
            if not token:
                return False
            return any(compiled.search(token) for compiled in compiled_patterns)

    elif filter_mode == "glob":
        lowered_patterns = tuple(value.lower() for value in filters)

        def matcher(token: str | None) -> bool:
            if not token:
                return False
            lowered = token.lower()
            return any(fnmatch.fnmatchcase(lowered, pattern) for pattern in lowered_patterns)

    else:
        def matcher(token: str | None) -> bool:
            if not token:
                return False
            lowered = token.lower()
            return any(fragment in lowered for fragment in lowered_filters)

    def matches_token(token: str | None) -> bool:
        if matcher is None:
            return True
        return matcher(token)

    def column_matches(field: str) -> bool:
        if matcher is None:
            return True
        description = DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field)
        tokens = [field]
        if description:
            tokens.append(description)
        tokens.extend(alias_map.get(field, ()))
        return any(matches_token(token) for token in tokens)

    matched_columns: set[str] = set()
    if matcher is None:
        matched_columns.update(DEFAULT_SELECTED_NAME_FIELDS)
    else:
        for column in DEFAULT_SELECTED_NAME_FIELDS:
            if column_matches(column):
                matched_columns.add(column)
        for preset_name, preset_columns in _SELECTED_NAME_COLUMN_PRESETS.items():
            if matches_token(preset_name):
                matched_columns.update(preset_columns)
        if not matched_columns:
            filter_preview = ", ".join(filters)
            raise ValueError(
                "--list-selected-columns-filter matched no columns or presets (filters: {value}).".format(
                    value=filter_preview or "<empty>"
                )
            )
    ordered_columns = tuple(field for field in DEFAULT_SELECTED_NAME_FIELDS if field in matched_columns)
    alias_pairs = sorted(
        (alias, canonical)
        for alias, canonical in _SELECTED_NAME_FIELD_ALIASES.items()
        if alias != canonical and canonical in matched_columns
    )
    presets_to_render: dict[str, list[str]] = {}
    preset_details: dict[str, dict[str, Any]] = {}
    for preset, columns in sorted(_SELECTED_NAME_COLUMN_PRESETS.items()):
        include = matches_token(preset) or not lowered_filters or any(col in matched_columns for col in columns)
        if not include:
            continue
        if lowered_filters:
            rendered_columns = [column for column in columns if column in matched_columns]
            if not rendered_columns:
                continue
        else:
            rendered_columns = list(columns)
        presets_to_render[preset] = rendered_columns
        preset_details[preset] = {
            "columns": list(rendered_columns),
            "full_columns": list(columns),
            "description": _SELECTED_NAME_PRESET_DESCRIPTIONS.get(preset, ""),
        }
    ordered_column_set = set(ordered_columns)
    column_presets = {
        field: [
            preset
            for preset, preset_columns in presets_to_render.items()
            if field in preset_columns
        ]
        for field in ordered_columns
    }
    column_alias_lists = {
        field: sorted(alias for alias in alias_map.get(field, ()) if alias != field)
        for field in ordered_columns
    }
    column_details = {
        field: DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field, "")
        for field in ordered_columns
    }
    total_columns = len(ordered_columns)
    column_metadata = {
        field: {
            "description": column_details[field],
            "presets": list(column_presets.get(field, ())),
            "aliases": list(column_alias_lists.get(field, ())),
        }
        for field in ordered_columns
    }
    columns_missing_aliases = [field for field, aliases in column_alias_lists.items() if not aliases]
    columns_missing_descriptions = [field for field, desc in column_details.items() if not desc]
    columns_missing_presets = [field for field, presets in column_presets.items() if not presets]
    has_coverage_gaps = bool(
        columns_missing_aliases or columns_missing_descriptions or columns_missing_presets
    )
    columns_with_aliases = total_columns - len(columns_missing_aliases)
    columns_with_descriptions = total_columns - len(columns_missing_descriptions)
    columns_with_presets = total_columns - len(columns_missing_presets)

    def _coverage_percent(count: int) -> float:
        if total_columns == 0:
            return 0.0
        return round((count / total_columns) * 100, 2)

    coverage_percentages = {
        "descriptions": _coverage_percent(columns_with_descriptions),
        "presets": _coverage_percent(columns_with_presets),
        "aliases": _coverage_percent(columns_with_aliases),
    }
    normalized_thresholds = dict(coverage_thresholds or {})
    threshold_failures: list[tuple[str, float, float]] = []
    threshold_status_entries: list[tuple[str, float, float, str]] = []
    for metric, required in normalized_thresholds.items():
        actual = coverage_percentages.get(metric, 0.0)
        status = "met" if actual >= required else "shortfall"
        threshold_status_entries.append((metric, actual, required, status))
        if status == "shortfall":
            threshold_failures.append((metric, actual, required))
    reference = {
        "columns": list(ordered_columns),
        "column_details": column_details,
        "column_metadata": column_metadata,
        "column_presets": column_presets,
        "column_aliases": {
            field: aliases
            for field, aliases in column_alias_lists.items()
            if aliases
        },
        "aliases": {alias: canonical for alias, canonical in alias_pairs},
        "presets": presets_to_render,
        "preset_details": preset_details,
        "usage": "Combine presets and explicit columns by repeating --write-selected-columns or using comma lists.",
    }
    reference["filters"] = {
        "mode": filter_mode,
        "values": list(filters),
    }
    reference["counts"] = {
        "columns": total_columns,
        "presets": len(presets_to_render),
        "aliases": len(alias_pairs),
        "columns_with_aliases": columns_with_aliases,
        "columns_without_aliases": total_columns - columns_with_aliases,
        "columns_with_descriptions": columns_with_descriptions,
        "columns_without_descriptions": total_columns - columns_with_descriptions,
        "columns_with_presets": columns_with_presets,
        "columns_without_presets": total_columns - columns_with_presets,
        "resolved_inputs": len(preview_resolved),
        "filters_active": matcher is not None,
    }
    reference["coverage_gaps"] = {
        "without_aliases": list(columns_missing_aliases),
        "without_descriptions": list(columns_missing_descriptions),
        "without_presets": list(columns_missing_presets),
    }
    reference["coverage_percentages"] = coverage_percentages
    if normalized_thresholds:
        reference["coverage_thresholds"] = normalized_thresholds
        reference["coverage_threshold_status"] = [
            {
                "metric": metric,
                "actual": actual,
                "required": required,
                "status": status,
            }
            for metric, actual, required, status in threshold_status_entries
        ]
        reference["coverage_threshold_failures"] = [
            {"metric": metric, "actual": actual, "required": required}
            for metric, actual, required in threshold_failures
        ]
    reference["output"] = {
        "format": output_format,
        "destination": destination_label,
        "compressed": is_compressed_destination,
    }
    if catalog_csv_delimiter is not None:
        reference["output"]["delimiter"] = catalog_csv_delimiter
        reference["output"]["delimiter_label"] = delimiter_label
        reference["output"]["delimiter_source"] = delimiter_source or "default"
    reference["generated_at"] = datetime.now(tz=timezone.utc).isoformat()
    reference["resolved_selections"] = [
        {
            "input": detail["input"],
            "columns": detail["columns"],
            "columns_matching_filters": detail["columns"]
            if matcher is None
            else [column for column in detail["columns"] if column in ordered_column_set],
            "presets": detail["presets"],
        }
        for detail in preview_resolved
    ]
    if output_format == "json":
        emit_lines([json.dumps(reference, indent=2, sort_keys=True)])
    elif output_format == "csv":
        csv_buffer = io.StringIO()
        assert catalog_csv_delimiter is not None, "CSV delimiter resolution failed."
        delimiter_hint = delimiter_label or _describe_delimiter(catalog_csv_delimiter)
        delimiter_source_value = delimiter_source or "default"
        writer = csv.writer(csv_buffer, delimiter=catalog_csv_delimiter, lineterminator="\n")
        writer.writerow(["summary", "generated_at", reference["generated_at"]])
        writer.writerow(["summary", "output", destination_label if output_path else "stdout"])
        writer.writerow(["summary", "compressed", str(is_compressed_destination).lower()])
        writer.writerow(["summary", "format", output_format])
        writer.writerow(["summary", "delimiter", delimiter_hint])
        writer.writerow(["summary", "delimiter_source", delimiter_source_value])
        writer.writerow(["summary", "columns", total_columns])
        writer.writerow(["summary", "presets", len(presets_to_render)])
        writer.writerow(["summary", "aliases", len(alias_pairs)])
        writer.writerow(
            ["summary", "coverage_descriptions_percent", f"{coverage_percentages['descriptions']:.2f}"]
        )
        writer.writerow(["summary", "coverage_presets_percent", f"{coverage_percentages['presets']:.2f}"])
        writer.writerow(["summary", "coverage_aliases_percent", f"{coverage_percentages['aliases']:.2f}"])
        if matcher is not None:
            writer.writerow(["summary", "filters", filter_mode, ", ".join(filters)])
        else:
            writer.writerow(["summary", "filters", "none"])
        if preview_resolved:
            writer.writerow(["summary", "resolved_inputs", len(preview_resolved)])
        if normalized_thresholds:
            for metric, actual, required, status in sorted(threshold_status_entries, key=lambda item: item[0]):
                writer.writerow(["summary", "coverage_threshold", metric, f"{required:.2f}"])
                writer.writerow(
                    [
                        "summary",
                        "coverage_threshold_status",
                        metric,
                        f"{actual:.2f}",
                        f"{required:.2f}",
                        status,
                    ]
                )
            for metric, actual, required in threshold_failures:
                writer.writerow(
                    ["summary", "coverage_threshold_failure", metric, f"{actual:.2f}", f"{required:.2f}"]
                )
        writer.writerow([])
        writer.writerow(
            [
                "column",
                "description",
                "presets",
                "aliases",
                "has_description",
                "has_presets",
                "has_aliases",
            ]
        )
        for field in ordered_columns:
            preset_list = column_presets.get(field) or ()
            alias_list = column_alias_lists.get(field) or ()
            writer.writerow(
                [
                    field,
                    DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field, ""),
                    ", ".join(preset_list),
                    ", ".join(alias_list),
                    "yes" if field not in columns_missing_descriptions else "no",
                    "yes" if field not in columns_missing_presets else "no",
                    "yes" if field not in columns_missing_aliases else "no",
                ]
            )
        emit_lines(csv_buffer.getvalue().splitlines())
    elif output_format == "markdown":
        def _markdown_escape(value: str) -> str:
            sanitized = (value or "").replace("\n", " ").strip()
            return sanitized.replace("|", "\\|")

        md_lines: list[str] = []
        md_lines.append("# Selected Column Catalog")
        md_lines.append("")
        md_lines.append(f"- Generated at: {reference['generated_at']}")
        md_lines.append(f"- Output: {destination_label if output_path else 'stdout'}{' (gzip)' if is_compressed_destination else ''}")
        md_lines.append(f"- Format: {output_format}")
        if catalog_csv_delimiter is not None:
            delimiter_hint = delimiter_label or _describe_delimiter(catalog_csv_delimiter)
            source_label = delimiter_source or "default"
            md_lines.append(f"- Delimiter: {delimiter_hint} (source: {source_label})")
        md_lines.append(f"- Columns: {total_columns}")
        md_lines.append(f"- Presets: {len(presets_to_render)}")
        md_lines.append(f"- Aliases: {len(alias_pairs)}")
        if matcher is not None:
            md_lines.append(f"- Filters: {filter_mode} ({', '.join(filters)})")
        else:
            md_lines.append("- Filters: none")
        if preview_resolved:
            md_lines.append(f"- Resolved inputs: {len(preview_resolved)}")
        gap_pairs = [
            ("descriptions", columns_missing_descriptions),
            ("presets", columns_missing_presets),
            ("aliases", columns_missing_aliases),
        ]
        nav_links: list[str] = ["[Coverage](#coverage)", "[Columns](#columns)"]
        if normalized_thresholds:
            nav_links.insert(1, "[Coverage Thresholds](#coverage-thresholds)")
        if has_coverage_gaps:
            nav_links.insert(
                2 if normalized_thresholds else 1,
                "[Coverage Gaps](#coverage-gaps)",
            )
        if alias_pairs:
            nav_links.append("[Aliases](#aliases)")
        if presets_to_render:
            nav_links.append("[Presets](#presets)")
        if preview_resolved:
            nav_links.append("[Resolved Inputs](#resolved-inputs)")
        md_lines.append("")
        if nav_links:
            md_lines.append("**Jump to:** " + " · ".join(nav_links))
            md_lines.append("")
        md_lines.append("## Coverage")
        md_lines.append("")
        md_lines.append(
            f"- Descriptions: {columns_with_descriptions}/{total_columns} "
            f"({coverage_percentages['descriptions']:.1f}%)"
        )
        md_lines.append(
            f"- Presets: {columns_with_presets}/{total_columns} "
            f"({coverage_percentages['presets']:.1f}%)"
        )
        md_lines.append(
            f"- Aliases: {columns_with_aliases}/{total_columns} "
            f"({coverage_percentages['aliases']:.1f}%)"
        )
        if normalized_thresholds:
            status_badges = {"met": "✅", "shortfall": "⚠️"}
            md_lines.append("")
            md_lines.append("### Coverage Thresholds")
            md_lines.append("")
            for metric, actual, required, status in sorted(
                threshold_status_entries, key=lambda item: item[0]
            ):
                badge = status_badges.get(status, "")
                status_hint = f"{badge} {status}".strip()
                md_lines.append(
                    f"- {metric}: {actual:.1f}% (requires >= {required:.1f}%) [{status_hint}]"
                )
        if has_coverage_gaps:
            md_lines.append("")
            md_lines.append("### Coverage Gaps")
            md_lines.append("")
            for label, missing in gap_pairs:
                if not missing:
                    continue
                preview = ", ".join(missing[:10])
                if len(missing) > 10:
                    preview += f", +{len(missing) - 10} more"
                md_lines.append(f"- Columns without {label}: {preview}")
        md_lines.append("")
        md_lines.append("## Columns")
        md_lines.append("")
        md_lines.append("| Column | Description | Presets | Aliases |")
        md_lines.append("| --- | --- | --- | --- |")
        for field in ordered_columns:
            field_label = _markdown_escape(field)
            desc = _markdown_escape(DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field, "") or "—")
            preset_list = column_presets.get(field) or ()
            alias_list = column_alias_lists.get(field) or ()
            preset_text = _markdown_escape(", ".join(preset_list) or "—")
            alias_text = _markdown_escape(", ".join(alias_list) or "—")
            md_lines.append(f"| {field_label} | {desc} | {preset_text} | {alias_text} |")
        if alias_pairs:
            md_lines.append("")
            md_lines.append("## Aliases")
            md_lines.append("")
            md_lines.append("| Alias | Canonical |")
            md_lines.append("| --- | --- |")
            for alias, canonical in alias_pairs:
                md_lines.append(f"| {_markdown_escape(alias)} | {_markdown_escape(canonical)} |")
        if presets_to_render:
            md_lines.append("")
            md_lines.append("## Presets")
            md_lines.append("")
            md_lines.append("| Preset | Columns | Description |")
            md_lines.append("| --- | --- | --- |")
            for preset, columns in presets_to_render.items():
                joined = _markdown_escape(", ".join(columns))
                description = _markdown_escape(_SELECTED_NAME_PRESET_DESCRIPTIONS.get(preset, "") or "—")
                md_lines.append(f"| {_markdown_escape(preset)} | {joined or '—'} | {description} |")
        if preview_resolved:
            md_lines.append("")
            md_lines.append("## Resolved Inputs")
            md_lines.append("")
            md_lines.append("| Input | Columns | Presets |")
            md_lines.append("| --- | --- | --- |")
            for detail in preview_resolved:
                columns = _markdown_escape(", ".join(detail["columns"]) or "<none>")
                presets = _markdown_escape(", ".join(detail["presets"]) or "<none>")
                md_lines.append(f"| {_markdown_escape(detail['input'])} | {columns} | {presets} |")
        emit_lines(md_lines)
    elif output_format == "html":
        def _html_escape(value: str | None) -> str:
            sanitized = (value or "").replace("\n", " ").strip()
            return html.escape(sanitized, quote=True)

        html_lines: list[str] = []
        html_lines.append("<!DOCTYPE html>")
        html_lines.append('<html lang="en">')
        html_lines.append("<head>")
        html_lines.append('  <meta charset="utf-8" />')
        html_lines.append('  <meta name="viewport" content="width=device-width, initial-scale=1" />')
        html_lines.append("  <title>Selected Column Catalog</title>")
        html_lines.append("  <style>")
        html_lines.append(
            "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; "
            "margin: 1.5rem; line-height: 1.5; }"
        )
        html_lines.append(
            "    table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.95rem; }"
        )
        html_lines.append("    th, td { border: 1px solid #ddd; padding: 0.4rem 0.6rem; text-align: left; }")
        html_lines.append("    th { background: #f7f7f7; }")
        html_lines.append("    ul { padding-left: 1.25rem; }")
        html_lines.append("    h1, h2, h3 { margin-top: 2rem; }")
        html_lines.append(
            "    .toc { margin: 1rem 0 2rem; padding: 0.75rem 1rem; background: #f4f6fb; "
            "border-radius: 0.5rem; display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; }"
        )
        html_lines.append("    .toc-title { font-weight: 600; }")
        html_lines.append(
            "    .toc-links { list-style: none; margin: 0; padding: 0; display: flex; "
            "flex-wrap: wrap; gap: 0.5rem 1rem; }"
        )
        html_lines.append("    .toc-links li { margin: 0; }")
        html_lines.append("    .toc-links a { color: #0b57d0; text-decoration: none; }")
        html_lines.append("    .toc-links a:hover { text-decoration: underline; }")
        html_lines.append("    .table-wrapper { overflow-x: auto; margin: 1rem 0; }")
        html_lines.append("    .status-chip { display: inline-block; padding: 0.1rem 0.4rem; border-radius: 0.4rem; "
                          "font-size: 0.85rem; margin-left: 0.4rem; text-transform: uppercase; letter-spacing: 0.03em; }")
        html_lines.append("    .status-met { background: #e6f4ea; color: #0b6a0b; }")
        html_lines.append("    .status-shortfall { background: #fdecea; color: #b61010; }")
        html_lines.append("    .cell-missing { color: #b3261e; font-style: italic; }")
        html_lines.append(
            "    @media (max-width: 640px) { "
            "body { margin: 1rem; } "
            ".toc { flex-direction: column; align-items: flex-start; gap: 0.5rem; } "
            ".toc-links { flex-direction: column; align-items: flex-start; gap: 0.35rem; } "
            ".table-wrapper { margin: 0.75rem 0; } "
            "table { font-size: 0.9rem; } "
            "}"
        )
        html_lines.append(
            "    @media (prefers-color-scheme: dark) { "
            "body { background: #0f1117; color: #e3e9f4; } "
            "table { border-color: #2a3242; } "
            "th, td { border-color: #2a3242; } "
            "th { background: #1d2535; color: #e3e9f4; } "
            ".toc { background: #1b2333; } "
            ".toc-links a { color: #8ab4ff; } "
            ".status-met { background: #123524; color: #6fdb93; } "
            ".status-shortfall { background: #3d1f1f; color: #ffb3a7; } "
            ".cell-missing { color: #ffb4a9; } "
            "}"
        )
        html_lines.append("  </style>")
        html_lines.append("</head>")
        html_lines.append("<body>")
        html_lines.append("<h1 id='catalog-summary'>Selected Column Catalog</h1>")
        nav_entries = [
            ("#coverage", "Coverage"),
            ("#columns", "Columns"),
        ]
        if normalized_thresholds:
            nav_entries.append(("#coverage-thresholds", "Coverage Thresholds"))
        if has_coverage_gaps:
            nav_entries.append(("#coverage-gaps", "Coverage Gaps"))
        if alias_pairs:
            nav_entries.append(("#aliases", "Aliases"))
        if presets_to_render:
            nav_entries.append(("#presets", "Presets"))
        if preview_resolved:
            nav_entries.append(("#resolved-inputs", "Resolved Inputs"))
        if nav_entries:
            html_lines.append("<nav class='toc' aria-label='Catalog sections'>")
            html_lines.append("  <div class='toc-title'>Jump to:</div>")
            html_lines.append("  <ul class='toc-links'>")
            for href, label in nav_entries:
                html_lines.append(
                    "    <li><a href='{href}'>{label}</a></li>".format(
                        href=_html_escape(href),
                        label=_html_escape(label),
                    )
                )
            html_lines.append("  </ul>")
            html_lines.append("</nav>")
        html_lines.append("<ul>")
        summary_destination = destination_label if output_path else "stdout"
        if is_compressed_destination:
            summary_destination += " (gzip)"
        summary_entries = [
            ("Generated at", reference["generated_at"]),
            ("Output", summary_destination),
            ("Format", output_format),
            ("Columns", str(total_columns)),
            ("Presets", str(len(presets_to_render))),
            ("Aliases", str(len(alias_pairs))),
        ]
        if catalog_csv_delimiter is not None:
            delimiter_hint = delimiter_label or _describe_delimiter(catalog_csv_delimiter)
            source_label = delimiter_source or "default"
            summary_entries.append(("Delimiter", f"{delimiter_hint} (source: {source_label})"))
        if matcher is not None:
            summary_entries.append(("Filters", f"{filter_mode} ({', '.join(filters)})"))
        else:
            summary_entries.append(("Filters", "none"))
        if preview_resolved:
            summary_entries.append(("Resolved inputs", str(len(preview_resolved))))
        for label, value in summary_entries:
            html_lines.append(f"  <li><strong>{_html_escape(label)}:</strong> {_html_escape(value)}</li>")
        html_lines.append("</ul>")
        html_lines.append("<h2 id='coverage'>Coverage</h2>")
        html_lines.append("<ul>")
        html_lines.append(
            "  <li>Descriptions: {covered}/{total} ({percent:.1f}%)</li>".format(
                covered=columns_with_descriptions,
                total=total_columns,
                percent=coverage_percentages["descriptions"],
            )
        )
        html_lines.append(
            "  <li>Presets: {covered}/{total} ({percent:.1f}%)</li>".format(
                covered=columns_with_presets,
                total=total_columns,
                percent=coverage_percentages["presets"],
            )
        )
        html_lines.append(
            "  <li>Aliases: {covered}/{total} ({percent:.1f}%)</li>".format(
                covered=columns_with_aliases,
                total=total_columns,
                percent=coverage_percentages["aliases"],
            )
        )
        html_lines.append("</ul>")
        if normalized_thresholds:
            html_lines.append("<h3 id='coverage-thresholds'>Coverage Thresholds</h3>")
            html_lines.append("<ul>")
            for metric, actual, required, status in sorted(threshold_status_entries, key=lambda item: item[0]):
                status_class = f"status-chip status-{status}"
                html_lines.append(
                    "  <li>{metric}: {actual:.1f}% (requires >= {required:.1f}%) "
                    "<span class='{status_class}'>{status}</span></li>".format(
                        metric=_html_escape(metric),
                        actual=actual,
                        required=required,
                        status=_html_escape(status),
                        status_class=_html_escape(status_class),
                    )
                )
            html_lines.append("</ul>")
        gap_pairs = [
            ("descriptions", columns_missing_descriptions),
            ("presets", columns_missing_presets),
            ("aliases", columns_missing_aliases),
        ]
        gap_entries = [
            (label, missing)
            for label, missing in gap_pairs
            if missing
        ]
        if gap_entries:
            html_lines.append("<h3 id='coverage-gaps'>Coverage Gaps</h3>")
            html_lines.append("<ul>")
            for label, missing in gap_entries:
                preview = ", ".join(missing[:10])
                if len(missing) > 10:
                    preview += f", +{len(missing) - 10} more"
                html_lines.append(f"  <li>{_html_escape(label)}: {_html_escape(preview)}</li>")
            html_lines.append("</ul>")
        html_lines.append("<h2 id='columns'>Columns</h2>")
        html_lines.append("<div class='table-wrapper'>")
        html_lines.append("<table>")
        html_lines.append("<thead><tr><th>Column</th><th>Description</th><th>Presets</th><th>Aliases</th></tr></thead>")
        html_lines.append("<tbody>")
        for field in ordered_columns:
            desc_raw = DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field, "") or ""
            desc_value = desc_raw or "—"
            desc_attr = "" if desc_raw else " class='cell-missing'"
            preset_values = tuple(column_presets.get(field) or ())
            preset_value = ", ".join(preset_values) or "—"
            preset_attr = "" if preset_values else " class='cell-missing'"
            alias_values = tuple(column_alias_lists.get(field) or ())
            alias_value = ", ".join(alias_values) or "—"
            alias_attr = "" if alias_values else " class='cell-missing'"
            html_lines.append(
                "<tr>"
                f"<td>{_html_escape(field)}</td>"
                f"<td{desc_attr}>{_html_escape(desc_value)}</td>"
                f"<td{preset_attr}>{_html_escape(preset_value)}</td>"
                f"<td{alias_attr}>{_html_escape(alias_value)}</td>"
                "</tr>"
            )
        html_lines.append("</tbody></table>")
        html_lines.append("</div>")
        if alias_pairs:
            html_lines.append("<h2 id='aliases'>Aliases</h2>")
            html_lines.append("<div class='table-wrapper'>")
            html_lines.append("<table>")
            html_lines.append("<thead><tr><th>Alias</th><th>Canonical</th></tr></thead>")
            html_lines.append("<tbody>")
            for alias, canonical in alias_pairs:
                html_lines.append(
                    "<tr><td>{alias}</td><td>{canonical}</td></tr>".format(
                        alias=_html_escape(alias),
                        canonical=_html_escape(canonical),
                    )
                )
            html_lines.append("</tbody></table>")
            html_lines.append("</div>")
        if presets_to_render:
            html_lines.append("<h2 id='presets'>Presets</h2>")
            html_lines.append("<div class='table-wrapper'>")
            html_lines.append("<table>")
            html_lines.append("<thead><tr><th>Preset</th><th>Columns</th><th>Description</th></tr></thead>")
            html_lines.append("<tbody>")
            for preset, columns in presets_to_render.items():
                joined = ", ".join(columns) or "—"
                description = _SELECTED_NAME_PRESET_DESCRIPTIONS.get(preset, "") or "—"
                html_lines.append(
                    "<tr><td>{preset}</td><td>{columns}</td><td>{desc}</td></tr>".format(
                        preset=_html_escape(preset),
                        columns=_html_escape(joined),
                        desc=_html_escape(description),
                    )
                )
            html_lines.append("</tbody></table>")
            html_lines.append("</div>")
        if preview_resolved:
            html_lines.append("<h2 id='resolved-inputs'>Resolved Inputs</h2>")
            html_lines.append("<div class='table-wrapper'>")
            html_lines.append("<table>")
            html_lines.append("<thead><tr><th>Input</th><th>Columns</th><th>Presets</th></tr></thead>")
            html_lines.append("<tbody>")
            for detail in preview_resolved:
                columns = ", ".join(detail["columns"]) or "<none>"
                presets = ", ".join(detail["presets"]) or "<none>"
                html_lines.append(
                    "<tr><td>{input}</td><td>{columns}</td><td>{presets}</td></tr>".format(
                        input=_html_escape(detail["input"]),
                        columns=_html_escape(columns),
                        presets=_html_escape(presets),
                    )
                )
            html_lines.append("</tbody></table>")
            html_lines.append("</div>")
        html_lines.append("</body>")
        html_lines.append("</html>")
        emit_lines(html_lines)
    else:
        text_lines: list[str] = []
        text_lines.append("[sweeps] --write-selected-columns supports the following columns:")
        summary_bits = [
            f"columns={len(ordered_columns)}",
            f"presets={len(presets_to_render)}",
            f"aliases={len(alias_pairs)}",
            f"format={output_format}",
        ]
        if catalog_csv_delimiter is not None:
            delimiter_hint = delimiter_label or _describe_delimiter(catalog_csv_delimiter)
            source_label = delimiter_source or "default"
            summary_bits.append(f"delimiter={delimiter_hint} (source={source_label})")
        if output_path is None:
            summary_bits.append("destination=stdout")
        else:
            summary_bits.append(f"destination={destination_label}")
            if is_compressed_destination:
                summary_bits.append("compressed")
        if preview_resolved:
            summary_bits.append(f"resolved_inputs={len(preview_resolved)}")
        if matcher is not None:
            summary_bits.append(f"filters={filter_mode}")
        text_lines.append("[sweeps] Column catalog summary: " + ", ".join(summary_bits))
        coverage_bits = [
            f"descriptions={columns_with_descriptions}/{total_columns} "
            f"({coverage_percentages['descriptions']:.1f}%)",
            f"presets={columns_with_presets}/{total_columns} "
            f"({coverage_percentages['presets']:.1f}%)",
            f"aliases={columns_with_aliases}/{total_columns} "
            f"({coverage_percentages['aliases']:.1f}%)",
        ]
        text_lines.append("[sweeps] Column coverage: " + ", ".join(coverage_bits))
        if normalized_thresholds:
            threshold_bits = [
                f"{metric}={actual:.1f}% (>= {required:.1f}%) {status}"
                for metric, actual, required, status in sorted(
                    threshold_status_entries, key=lambda item: item[0]
                )
            ]
            text_lines.append("[sweeps] Coverage thresholds: " + ", ".join(threshold_bits))
        gap_pairs = [
            ("descriptions", columns_missing_descriptions),
            ("presets", columns_missing_presets),
            ("aliases", columns_missing_aliases),
        ]
        for label, missing in gap_pairs:
            if not missing:
                continue
            preview = ", ".join(missing[:10])
            if len(missing) > 10:
                preview += f", +{len(missing) - 10} more"
            text_lines.append(f"[sweeps] Columns without {label}: {preview}")
        for field in ordered_columns:
            desc = DEFAULT_SELECTED_NAME_FIELD_DESCRIPTIONS.get(field)
            preset_list = column_presets.get(field) or ()
            alias_list = column_alias_lists.get(field) or ()
            hints: list[str] = []
            if preset_list:
                hints.append(f"presets: {', '.join(preset_list)}")
            if alias_list:
                hints.append(f"aliases: {', '.join(alias_list)}")
            hint_suffix = ""
            if hints:
                hint_suffix = f" [{'; '.join(hints)}]"
            if desc:
                text_lines.append(f"          {field}: {desc}{hint_suffix}")
            else:
                text_lines.append(f"          {field}{hint_suffix}")
        if alias_pairs:
            text_lines.append("[sweeps] Aliases (map to canonical columns):")
            for alias, canonical in alias_pairs:
                text_lines.append(f"          {alias} -> {canonical}")
        if presets_to_render:
            text_lines.append("[sweeps] Presets:")
            for preset, columns in presets_to_render.items():
                joined = ", ".join(columns)
                description = _SELECTED_NAME_PRESET_DESCRIPTIONS.get(preset)
                if description:
                    text_lines.append(f"          {preset}: {joined} -- {description}")
                else:
                    text_lines.append(f"          {preset}: {joined}")
        if preview_resolved:
            text_lines.append("[sweeps] Resolved --write-selected-columns previews:")
            for detail in preview_resolved:
                columns = detail["columns"]
                column_text = ", ".join(columns) if columns else "<none>"
                preset_hint = ""
                if detail["presets"]:
                    preset_hint = f" (presets: {', '.join(detail['presets'])})"
                text_lines.append(f"          {detail['input']!r} -> {column_text}{preset_hint}")
                if matcher is not None:
                    filtered_columns = [column for column in columns if column in ordered_column_set]
                    filtered_text = ", ".join(filtered_columns) if filtered_columns else "<none>"
                    text_lines.append(f"             (matches current filter: {filtered_text})")
        text_lines.append(
            "[sweeps] Combine presets and explicit columns by repeating --write-selected-columns or using comma lists."
        )
        emit_lines(text_lines)

    if threshold_failures:
        shortfall_bits = [
            "{metric}={actual:.2f}%<required {required:.2f}%".format(
                metric=metric,
                actual=actual,
                required=required,
            )
            for metric, actual, required in threshold_failures
        ]
        message = "[sweeps] --list-selected-columns coverage shortfall: " + ", ".join(shortfall_bits)
        if coverage_fail:
            raise ValueError(message)
        print(message, file=sys.stderr, flush=True)


def _parse_selected_name_columns(raw_values: Sequence[str] | None) -> SelectedNameColumnSelection | None:
    """Normalize --write-selected-columns input."""

    if not raw_values:
        return None
    available = ", ".join(DEFAULT_SELECTED_NAME_FIELDS)
    preset_desc = ", ".join(sorted(_SELECTED_NAME_COLUMN_PRESETS))
    parsed: list[str] = []
    seen: set[str] = set()
    used_presets: list[str] = []
    used_preset_keys: set[str] = set()
    for chunk in raw_values:
        if chunk is None:
            continue
        pieces = str(chunk).split(",")
        for piece in pieces:
            candidate = piece.strip()
            if not candidate:
                continue
            lowered = candidate.lower()
            if lowered in _SELECTED_NAME_COLUMN_PRESETS:
                if lowered not in used_preset_keys:
                    used_presets.append(lowered)
                    used_preset_keys.add(lowered)
                for column in _SELECTED_NAME_COLUMN_PRESETS[lowered]:
                    if column in seen:
                        continue
                    parsed.append(column)
                    seen.add(column)
                continue
            canonical = _SELECTED_NAME_FIELD_ALIASES.get(lowered)
            if not canonical:
                raise ValueError(
                    "--write-selected-columns accepts columns [{available}] or presets [{presets}] (got '{value}').".format(
                        available=available,
                        presets=preset_desc,
                        value=candidate,
                    )
                )
            if canonical in seen:
                continue
            parsed.append(canonical)
            seen.add(canonical)
    if not parsed:
        raise ValueError("--write-selected-columns requires at least one column name.")
    return SelectedNameColumnSelection(columns=tuple(parsed), presets=tuple(used_presets))


def _parse_defaults(raw_defaults: Any) -> SpecDefaults:
    if raw_defaults is None:
        return SpecDefaults()
    if not isinstance(raw_defaults, Mapping):
        raise ValueError("defaults must be an object mapping string keys to values.")
    dataset = Path(raw_defaults["dataset"]) if "dataset" in raw_defaults else None
    runner = None
    if "runner" in raw_defaults:
        runner = str(raw_defaults["runner"]).lower()
        if runner not in {"quick", "temporal"}:
            raise ValueError(f"defaults.runner must be 'quick' or 'temporal' (got {runner!r}).")
    list_only = None
    if "list_only" in raw_defaults:
        list_only = bool(raw_defaults["list_only"])
    extra_args = tuple(str(arg) for arg in raw_defaults.get("extra_args", []))
    env = _parse_env(raw_defaults.get("env"))
    summary_dir = Path(raw_defaults["summary_dir"]) if "summary_dir" in raw_defaults else None
    summary_suffix = str(raw_defaults.get("summary_suffix", "_summary.json"))
    tags = _parse_tags(raw_defaults.get("tags"))
    return SpecDefaults(
        dataset=dataset,
        runner=runner,
        list_only=list_only,
        extra_args=extra_args,
        env=env,
        summary_dir=summary_dir,
        summary_suffix=summary_suffix,
        tags=tags,
    )


def _parse_tags(raw_tags: Any) -> tuple[str, ...]:
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, (str, bytes)):
        raise ValueError("tags must be a list/array of strings.")
    if not isinstance(raw_tags, Sequence):
        raise ValueError("tags must be a list/array of strings.")
    parsed: list[str] = []
    for tag in raw_tags:
        parsed.append(str(tag))
    return tuple(parsed)


def _merge_env(base: Mapping[str, str] | None, override: Mapping[str, str] | None) -> Mapping[str, str] | None:
    if not base and not override:
        return None
    merged: dict[str, str] = {}
    if base:
        merged.update(base)
    if override:
        merged.update(override)
    return merged


def _execute_spec(spec: RunSpec, python_executable: str | None) -> ExecutedRun:
    runner_fn = sweeps.run_quick_benchmark if spec.runner == "quick" else sweeps.run_temporal_benchmark
    kwargs: dict[str, Any] = {"dataset": spec.dataset}
    if spec.summary_output:
        kwargs["summary_output"] = spec.summary_output
    if spec.list_only:
        kwargs["list_only"] = True
    if spec.extra_args:
        kwargs["extra_args"] = spec.extra_args
    if spec.run_id:
        kwargs["run_id"] = spec.run_id
    if python_executable:
        kwargs["python_executable"] = python_executable
    subprocess_kwargs: dict[str, Any] = {}
    if spec.env:
        merged_env = os.environ.copy()
        merged_env.update(spec.env)
        subprocess_kwargs["env"] = merged_env
    if subprocess_kwargs:
        kwargs["subprocess_kwargs"] = subprocess_kwargs
    if spec.env:
        overrides = ", ".join(f"{key}={value}" for key, value in spec.env.items())
        print(f"[sweeps] '{spec.name}' env overrides: {overrides}", flush=True)
    result = runner_fn(**kwargs)
    return ExecutedRun(spec=spec, command=result.command, artifacts=result.artifacts, returncode=result.completed.returncode)


def _print_artifacts(run: ExecutedRun) -> None:
    summary = str(run.artifacts.summary) if run.artifacts.summary else "None"
    print(
        f"[sweeps] '{run.spec.name}' artifacts:\n"
        f"          summary : {summary}\n"
        f"          manifest: {run.artifacts.manifest}\n"
        f"          console : {run.artifacts.console_report}",
        flush=True,
    )


def _collect_report_options(
    *,
    spec_path: Path,
    dataset_override: Path | None,
    force_dataset_override: bool,
    summary_dir_override: Path | None,
    summary_suffix_override: str | None,
    cli_env_override: Mapping[str, str] | None,
    env_files: Sequence[Path],
    selected_names: Collection[str] | None,
    only_files: Sequence[Path] | None,
    only_file_missing_names: Sequence[str] | None,
    only_missing_names: Sequence[str] | None,
    excluded_names: Collection[str] | None,
    exclude_run_files: Sequence[Path] | None,
    exclude_run_file_missing_names: Sequence[str] | None,
    exclude_run_missing_names: Sequence[str] | None,
    allowed_runners: Collection[str] | None,
    name_patterns: Collection[str] | None,
    exclude_name_patterns: Collection[str] | None,
    dataset_patterns: Collection[str] | None,
    exclude_dataset_patterns: Collection[str] | None,
    include_tags: Collection[str],
    exclude_tags: Collection[str],
    include_tag_patterns: Collection[str] | None,
    exclude_tag_patterns: Collection[str] | None,
    require_tag_patterns: Collection[str] | None,
    require_tags: Collection[str],
    append_tags: Collection[str] | None,
    skip_existing: bool,
    skip_list_only: bool,
    only_list_only: bool,
    list_tags_only: bool,
    list_runs_only: bool,
    write_selected_names: Path | None,
    write_selected_names_format: str,
    write_selected_names_compressed: bool,
    write_selected_names_delimiter: str | None,
    write_selected_names_columns: Sequence[str] | None,
    write_selected_names_column_presets: Sequence[str] | None,
    require_existing_dataset: bool,
    dry_run: bool,
    max_runs: int | None,
    min_runs: int | None,
    fail_on_missing_filter_names: bool,
    fail_fast: bool,
    python_executable: str | None,
    extra_args_override: Sequence[str] | None,
    start_from: str | None,
    shuffle_seed: int | None,
    plan_output: Path | None,
    report_notes: Sequence[str] | None,
    argv: Sequence[str] | None,
    working_dir: Path,
) -> Mapping[str, Any]:
    def _path_str(value: Path | None) -> str | None:
        return str(value) if value else None

    options: dict[str, Any] = {
        "spec": str(spec_path),
        "dataset_override": _path_str(dataset_override),
        "summary_dir_override": _path_str(summary_dir_override),
        "summary_suffix_override": summary_suffix_override,
        "python_executable": python_executable,
        "skip_existing": bool(skip_existing),
        "skip_list_only": bool(skip_list_only),
        "require_existing_dataset": bool(require_existing_dataset),
        "force_dataset_override": bool(force_dataset_override),
        "dry_run": bool(dry_run),
        "only_list_only": bool(only_list_only),
        "list_tags_only": bool(list_tags_only),
        "list_runs_only": bool(list_runs_only),
        "max_runs": max_runs,
        "min_runs": min_runs,
        "write_selected_names": str(write_selected_names) if write_selected_names else None,
        "write_selected_names_format": write_selected_names_format,
        "write_selected_names_compressed": bool(write_selected_names_compressed),
        "write_selected_names_delimiter": write_selected_names_delimiter,
        "write_selected_names_columns": list(write_selected_names_columns) if write_selected_names_columns else None,
        "write_selected_names_column_presets": list(write_selected_names_column_presets)
        if write_selected_names_column_presets
        else None,
        "fail_on_missing_filter_names": bool(fail_on_missing_filter_names),
        "fail_fast": bool(fail_fast),
        "only": sorted(selected_names) if selected_names else [],
        "only_files": [str(path) for path in only_files] if only_files else [],
        "only_file_missing_names": list(only_file_missing_names) if only_file_missing_names else [],
        "only_missing_names": list(only_missing_names) if only_missing_names else [],
        "exclude_runs": sorted(excluded_names) if excluded_names else [],
        "exclude_run_files": [str(path) for path in exclude_run_files] if exclude_run_files else [],
        "exclude_run_file_missing_names": list(exclude_run_file_missing_names) if exclude_run_file_missing_names else [],
        "exclude_run_missing_names": list(exclude_run_missing_names) if exclude_run_missing_names else [],
        "include_tags": sorted(include_tags),
        "exclude_tags": sorted(exclude_tags),
        "include_tag_patterns": list(include_tag_patterns) if include_tag_patterns else [],
        "exclude_tag_patterns": list(exclude_tag_patterns) if exclude_tag_patterns else [],
        "require_tag_patterns": list(require_tag_patterns) if require_tag_patterns else [],
        "require_tags": sorted(require_tags),
        "append_tags": list(append_tags) if append_tags else [],
        "allowed_runners": sorted(allowed_runners) if allowed_runners else [],
        "name_patterns": list(name_patterns) if name_patterns else [],
        "exclude_name_patterns": list(exclude_name_patterns) if exclude_name_patterns else [],
        "dataset_patterns": list(dataset_patterns) if dataset_patterns else [],
        "exclude_dataset_patterns": list(exclude_dataset_patterns) if exclude_dataset_patterns else [],
        "extra_args_override": list(extra_args_override) if extra_args_override else [],
        "start_from": start_from,
        "shuffle_seed": shuffle_seed,
        "plan_output": str(plan_output) if plan_output else None,
        "env_files": [str(path) for path in env_files] if env_files else [],
    }
    if argv:
        options["argv"] = list(argv)
    options["cwd"] = str(working_dir)
    if report_notes:
        options["report_notes"] = list(report_notes)
    spec_file_metadata = _spec_file_metadata(spec_path)
    if spec_file_metadata:
        options["spec_file"] = spec_file_metadata
    git_metadata = _git_metadata(spec_path)
    if git_metadata:
        options["git"] = git_metadata
    if cli_env_override:
        options["env_override"] = dict(cli_env_override)
    return options


def _spec_file_metadata(path: Path) -> Mapping[str, Any]:
    """Return digest + stat info for the spec so reports capture the exact input."""

    try:
        data = path.read_bytes()
        stats = path.stat()
    except (FileNotFoundError, OSError):
        return {}
    digest = hashlib.sha256(data).hexdigest()
    mtime = datetime.fromtimestamp(stats.st_mtime, tz=timezone.utc).isoformat()
    return {
        "path": str(path),
        "size_bytes": stats.st_size,
        "sha256": digest,
        "modified_at": mtime,
    }


def _git_metadata(path: Path) -> Mapping[str, Any]:
    """Collect repo metadata so reports record the exact code version."""

    target_dir = path if path.is_dir() else path.parent
    if not target_dir.exists():
        return {}

    def _git_output(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=str(target_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    repo_root = _git_output("rev-parse", "--show-toplevel")
    if not repo_root:
        return {}
    head = _git_output("rev-parse", "HEAD")
    branch = _git_output("rev-parse", "--abbrev-ref", "HEAD")
    describe = _git_output("describe", "--tags", "--always")
    status_output = _git_output("status", "--short")
    status_lines = tuple(line for line in (status_output or "").splitlines() if line)
    metadata: dict[str, Any] = {
        "root": repo_root,
        "head": head,
        "branch": branch,
        "describe": describe,
        "is_dirty": bool(status_lines),
    }
    if status_lines:
        metadata["status"] = list(status_lines)
    return metadata


def _write_report(
    path: Path,
    spec_path: Path,
    entries: Sequence[ReportEntry],
    *,
    summary: Mapping[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
) -> None:
    report: MutableMapping[str, Any] = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "spec": str(spec_path),
        "runs": [],
    }
    if options:
        report["options"] = options
    for entry in entries:
        artifacts_block: Mapping[str, Any] | None = None
        if entry.artifacts:
            artifacts_block = {
                "summary": str(entry.artifacts.summary) if entry.artifacts.summary else None,
                "manifest": str(entry.artifacts.manifest),
                "console_report": str(entry.artifacts.console_report),
            }
        row: Mapping[str, Any] = {
            "name": entry.spec.name,
            "runner": entry.spec.runner,
            "dataset": str(entry.spec.dataset),
            "list_only": entry.spec.list_only,
            "tags": list(entry.spec.tags),
            "summary_output": str(entry.spec.summary_output) if entry.spec.summary_output else None,
            "run_id": (entry.artifacts.run_id if entry.artifacts else entry.spec.run_id),
            "env": dict(entry.spec.env) if entry.spec.env else None,
            "status": entry.status,
            "command": list(entry.command) if entry.command else None,
            "returncode": entry.returncode,
            "error": entry.error,
            "skip_reason": entry.skip_reason,
            "artifacts": artifacts_block,
            "started_at": entry.started_at.isoformat(),
            "completed_at": entry.completed_at.isoformat(),
            "duration_seconds": max(
                0.0, (entry.completed_at - entry.started_at).total_seconds()
            ),
        }
        report["runs"].append(row)
    report["summary"] = summary or _summarize_entries(entries)
    if str(path) == "-":
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        sys.stdout.flush()
        print("[sweeps] wrote report to stdout", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"[sweeps] wrote report to {path}", flush=True)


def _write_plan(
    path: Path,
    specs: Sequence[RunSpec],
    *,
    spec_path: Path,
    options: Mapping[str, Any] | None = None,
) -> None:
    """Emit the filtered execution plan so operators can inspect run order."""

    plan: MutableMapping[str, Any] = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "spec": str(spec_path),
        "count": len(specs),
        "runs": [],
    }
    if options:
        plan["options"] = options
    plan["summary"] = _summarize_plan(specs)
    for spec in specs:
        plan["runs"].append(
            {
                "name": spec.name,
                "runner": spec.runner,
                "dataset": str(spec.dataset),
                "summary_output": str(spec.summary_output) if spec.summary_output else None,
                "list_only": spec.list_only,
                "extra_args": list(spec.extra_args),
                "run_id": spec.run_id,
                "tags": list(spec.tags),
                "env": dict(spec.env) if spec.env else None,
            }
        )
    target = str(path)
    if target == "-":
        json.dump(plan, sys.stdout, indent=2)
        sys.stdout.write("\n")
        sys.stdout.flush()
        print("[sweeps] wrote plan to stdout", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
    print(f"[sweeps] wrote plan to {path}", flush=True)


def _write_selected_names(
    path: Path,
    specs: Sequence[RunSpec],
    *,
    fmt: str,
    compressed: bool,
    csv_delimiter: str,
    columns: Sequence[str] | None = None,
) -> None:
    """Persist the filtered run names so other tooling can consume them (optionally gzipped)."""

    target = str(path)
    destination = "stdout" if target == "-" else str(path)
    use_gzip = bool(compressed and target != "-")
    compression_desc = " (gzipped)" if use_gzip else ""
    column_subset = tuple(columns) if columns else None

    def _open_destination(*, newline: str | None = None):
        if not use_gzip:
            return path.open("w", encoding="utf-8", newline=newline)
        return gzip.open(path, "wt", encoding="utf-8", newline=newline)

    def _build_entry(position: int, spec: RunSpec, *, selected: Sequence[str] | None = None) -> dict[str, Any]:
        entry = {
            "position": position,
            "name": spec.name,
            "runner": spec.runner,
            "dataset": str(spec.dataset),
            "summary_output": str(spec.summary_output) if spec.summary_output else None,
            "list_only": spec.list_only,
            "run_id": spec.run_id,
            "extra_args": list(spec.extra_args),
            "env": dict(spec.env) if spec.env else None,
            "tags": list(spec.tags),
        }
        if not selected:
            return entry
        return {key: entry[key] for key in selected}

    def _csv_value(column: str, *, position: int, spec: RunSpec) -> Any:
        if column == "position":
            return position
        if column == "name":
            return spec.name
        if column == "runner":
            return spec.runner
        if column == "dataset":
            return str(spec.dataset)
        if column == "summary_output":
            return str(spec.summary_output) if spec.summary_output else ""
        if column == "list_only":
            return spec.list_only
        if column == "run_id":
            return spec.run_id or ""
        if column == "extra_args":
            return " ".join(spec.extra_args)
        if column == "env":
            if not spec.env:
                return ""
            return ";".join(f"{key}={value}" for key, value in sorted(spec.env.items()))
        if column == "tags":
            return ";".join(spec.tags)
        raise ValueError(f"Unsupported column '{column}' for CSV export.")

    if fmt == "json":
        entries = [
            _build_entry(idx, spec, selected=column_subset)
            for idx, spec in enumerate(specs, start=1)
        ]
        payload = {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "count": len(entries),
            "runs": entries,
        }
        if target == "-":
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _open_destination() as handle:
                json.dump(payload, handle, indent=2)
        print(
            f"[sweeps] wrote {len(entries)} filtered run(s) to {destination} (json format{compression_desc})",
            flush=True,
        )
        return
    if fmt == "jsonl":
        if target == "-":
            for idx, spec in enumerate(specs, start=1):
                sys.stdout.write(json.dumps(_build_entry(idx, spec, selected=column_subset)))
                sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _open_destination() as handle:
                for idx, spec in enumerate(specs, start=1):
                    handle.write(json.dumps(_build_entry(idx, spec, selected=column_subset)))
                    handle.write("\n")
        print(
            f"[sweeps] wrote {len(specs)} filtered run(s) to {destination} (jsonl format{compression_desc})",
            flush=True,
        )
        return
    if fmt == "csv":
        csv_columns = tuple(column_subset or DEFAULT_SELECTED_NAME_FIELDS)
        rows = [
            tuple(_csv_value(column, position=idx, spec=spec) for column in csv_columns)
            for idx, spec in enumerate(specs, start=1)
        ]
        if target == "-":
            writer = csv.writer(sys.stdout, lineterminator="\n", delimiter=csv_delimiter)
            writer.writerow(csv_columns)
            writer.writerows(rows)
            sys.stdout.flush()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _open_destination(newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n", delimiter=csv_delimiter)
                writer.writerow(csv_columns)
                writer.writerows(rows)
        print(
            f"[sweeps] wrote {len(rows)} filtered run(s) to {destination} (csv format{compression_desc})",
            flush=True,
        )
        return
    if fmt != "text":
        raise ValueError(f"Unsupported --write-selected-format '{fmt}'.")
    names = [spec.name for spec in specs]
    if target == "-":
        if names:
            sys.stdout.write("\n".join(names))
            sys.stdout.write("\n")
        sys.stdout.flush()
        print(f"[sweeps] wrote {len(names)} filtered run name(s) to stdout", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open_destination() as handle:
        for name in names:
            handle.write(f"{name}\n")
    print(f"[sweeps] wrote {len(names)} filtered run name(s) to {path}{compression_desc}", flush=True)


def _print_tag_listing(specs: Sequence[RunSpec]) -> None:
    """Emit tag counts for the filtered run set."""

    if not specs:
        print("[sweeps] Tag listing: no runs survived filtering; nothing to display.", flush=True)
        return
    tag_counts = Counter()
    untagged_runs = 0
    for spec in specs:
        if spec.tags:
            tag_counts.update(spec.tags)
        else:
            untagged_runs += 1
    print(f"[sweeps] Tag listing ({len(specs)} run(s) survive filtering):", flush=True)
    for tag, count in sorted(tag_counts.items()):
        print(f"          {tag}: {count}", flush=True)
    if untagged_runs:
        print(f"          <untagged>: {untagged_runs}", flush=True)
    if not tag_counts and not untagged_runs:
        print("          <no tags attached to surviving runs>", flush=True)


def _print_run_listing(specs: Sequence[RunSpec]) -> None:
    """Emit surviving run details without executing the harnesses."""

    if not specs:
        print("[sweeps] Run listing: no runs survived filtering; nothing to display.", flush=True)
        return
    print(f"[sweeps] Run listing ({len(specs)} run(s) survive filtering):", flush=True)
    for spec in specs:
        tags_desc = ", ".join(spec.tags) if spec.tags else "<none>"
        summary_desc = str(spec.summary_output) if spec.summary_output else "None"
        mode_desc = "list_only" if spec.list_only else "exec"
        print(
            "[sweeps]   {name}: runner={runner}, dataset={dataset}, summary={summary}, mode={mode}, tags={tags}".format(
                name=spec.name,
                runner=spec.runner,
                dataset=spec.dataset,
                summary=summary_desc,
                mode=mode_desc,
                tags=tags_desc,
            ),
            flush=True,
        )


def _summarize_plan(specs: Sequence[RunSpec]) -> Mapping[str, Any]:
    """Capture plan-level aggregates so previews expose dataset/tag mix."""

    runner_counts = Counter(spec.runner for spec in specs)
    dataset_counts = Counter(str(spec.dataset) for spec in specs)
    tag_counts = Counter()
    list_only_runs = 0
    for spec in specs:
        tag_counts.update(spec.tags)
        if spec.list_only:
            list_only_runs += 1
    return {
        "total_runs": len(specs),
        "runner_counts": dict(runner_counts),
        "dataset_counts": dict(dataset_counts),
        "tag_counts": dict(tag_counts),
        "list_only_runs": list_only_runs,
    }


def _summarize_entries(entries: Sequence[ReportEntry]) -> Mapping[str, Any]:
    """Aggregate basic run stats for quick consumption."""

    def _duration(entry: ReportEntry) -> float:
        return max(0.0, (entry.completed_at - entry.started_at).total_seconds())

    status_counts = Counter(entry.status for entry in entries)
    runner_counts = Counter(entry.spec.runner for entry in entries)
    dataset_counts = Counter(str(entry.spec.dataset) for entry in entries)
    tag_counts = Counter()
    skip_reason_counts = Counter()
    list_only_total = 0
    list_only_executed = 0
    list_only_skipped = 0
    for entry in entries:
        tag_counts.update(entry.spec.tags)
        if entry.skip_reason:
            skip_reason_counts[entry.skip_reason] += 1
        if entry.spec.list_only:
            list_only_total += 1
            if entry.status.startswith("skipped"):
                list_only_skipped += 1
            else:
                list_only_executed += 1
    durations = [
        (_duration(entry), entry.spec.name)
        for entry in entries
        if not (entry.status.startswith("skipped") or entry.status == "dry_run")
    ]
    total_duration = sum(duration for duration, _ in durations)
    longest_duration = 0.0
    longest_run = None
    for duration, name in durations:
        if duration >= longest_duration:
            longest_duration = duration
            longest_run = name
    return {
        "total_runs": len(entries),
        "status_counts": dict(status_counts),
        "runner_counts": dict(runner_counts),
        "dataset_counts": dict(dataset_counts),
        "tag_counts": dict(tag_counts),
        "total_duration_seconds": total_duration,
        "longest_run_seconds": longest_duration if longest_run else None,
        "longest_run": longest_run,
        "skip_reason_counts": dict(skip_reason_counts),
        "list_only_total": list_only_total,
        "list_only_executed": list_only_executed,
        "list_only_skipped": list_only_skipped,
    }


def _exit_code_from_entries(entries: Sequence[ReportEntry]) -> int:
    """Return 1 when any run failed so CI can detect the error."""

    for entry in entries:
        if entry.status == "failed":
            return 1
    return 0


def _print_summary(summary: Mapping[str, Any]) -> None:
    """Emit a concise console summary mirroring the report metadata."""

    status_counts = summary.get("status_counts", {})
    status_bits = ", ".join(f"{key}={value}" for key, value in sorted(status_counts.items()))
    if not status_bits:
        status_bits = "none"
    runner_counts = summary.get("runner_counts", {})
    runner_bits = ", ".join(f"{key}={value}" for key, value in sorted(runner_counts.items()))
    if not runner_bits:
        runner_bits = "none"
    dataset_counts = summary.get("dataset_counts", {})
    dataset_bits = ", ".join(f"{key}={value}" for key, value in sorted(dataset_counts.items()))
    if not dataset_bits:
        dataset_bits = "none"
    tag_counts = summary.get("tag_counts", {})
    tag_bits = ", ".join(f"{key}={value}" for key, value in sorted(tag_counts.items()))
    if not tag_bits:
        tag_bits = "none"
    skip_reason_counts = summary.get("skip_reason_counts", {})
    skip_bits = ", ".join(f"{key}={value}" for key, value in sorted(skip_reason_counts.items()))
    if not skip_bits:
        skip_bits = "none"
    missing_filter_counts = summary.get("missing_filter_name_counts", {})
    missing_filter_bits = ", ".join(f"{key}={value}" for key, value in sorted(missing_filter_counts.items()))
    if not missing_filter_bits:
        missing_filter_bits = "none"
    list_only_bits = "none"
    list_only_total = summary.get("list_only_total")
    if list_only_total:
        exec_count = summary.get("list_only_executed", 0)
        skipped_count = summary.get("list_only_skipped", 0)
        list_only_bits = f"exec={exec_count}, skipped={skipped_count}, total={list_only_total}"
    constraint_bits = "none"
    min_runs_required = summary.get("min_runs_required")
    if min_runs_required is not None:
        min_runs_actual = summary.get("min_runs_actual")
        satisfied = summary.get("min_runs_satisfied")
        state = "ok" if satisfied else "FAILED"
        constraint_bits = f"min_runs={min_runs_required} actual={min_runs_actual} ({state})"
    total_runs = summary.get("total_runs", 0)
    total_duration = summary.get("total_duration_seconds")
    longest_run = summary.get("longest_run")
    longest_duration = summary.get("longest_run_seconds")
    longest_desc = "n/a"
    if longest_run:
        if longest_duration is not None:
            longest_desc = f"{longest_run} ({longest_duration:.2f}s)"
        else:
            longest_desc = longest_run
    duration_desc = (
        f"{total_duration:.2f}s" if isinstance(total_duration, (int, float)) else "n/a"
    )
    print(
        "[sweeps] Summary: total_runs={total_runs}, status_counts={status_bits}, runners={runners}, datasets={datasets}, tags={tags}, list_only={list_only}, skip_reasons={skip_reasons}, missing_filters={missing_filters}, constraints={constraints}, total_duration={duration}, longest={longest}".format(
            total_runs=total_runs,
            status_bits=status_bits,
            runners=runner_bits,
            datasets=dataset_bits,
            tags=tag_bits,
            list_only=list_only_bits,
            skip_reasons=skip_bits,
            missing_filters=missing_filter_bits,
            constraints=constraint_bits,
            duration=duration_desc,
            longest=longest_desc,
        ),
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
