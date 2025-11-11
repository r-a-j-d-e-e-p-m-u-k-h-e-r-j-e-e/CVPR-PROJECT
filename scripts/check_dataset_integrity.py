#!/usr/bin/env python3
"""Validate matting dataset structure before running temporal benchmarks.

This prevents wasting benchmark runs on half-downloaded sequences by ensuring
every sequence under the root directory has matching RGB/alpha folders and
frame counts. Example usage:

    python scripts/check_dataset_integrity.py \
        --dataset-root datasets/VideoMatting108 \
        --image-dir images --alpha-dir alpha
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg")


@dataclass
class SequenceReport:
    name: str
    image_count: int = 0
    alpha_count: int = 0
    missing_alpha: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.issues and not self.missing_alpha


def _list_frames(root: Path, extensions: Sequence[str]) -> List[Path]:
    frames: List[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            frames.append(path)
    return frames


def _fingerprint_reports(dataset_root: Path, reports: Iterable[SequenceReport]) -> str:
    """Derive a deterministic hash signature for the dataset snapshot."""

    hasher = hashlib.sha256()
    hasher.update(str(dataset_root).encode("utf-8"))
    for report in sorted(reports, key=lambda entry: entry.name):
        hasher.update(report.name.encode("utf-8"))
        hasher.update(str(report.image_count).encode("utf-8"))
        hasher.update(str(report.alpha_count).encode("utf-8"))
        for issue in sorted(report.issues):
            hasher.update(b"I")
            hasher.update(issue.encode("utf-8"))
        for missing in sorted(report.missing_alpha):
            hasher.update(b"M")
            hasher.update(missing.encode("utf-8"))
    return hasher.hexdigest()


def check_sequence(sequence_dir: Path, image_dir: str, alpha_dir: str | None, extensions: Sequence[str]) -> SequenceReport:
    report = SequenceReport(name=sequence_dir.name)
    image_root = sequence_dir / image_dir
    if not image_root.exists():
        report.issues.append(f"missing image directory '{image_dir}'")
        return report
    images = _list_frames(image_root, extensions)
    report.image_count = len(images)
    if not images:
        report.issues.append("no frames found")
        return report
    if alpha_dir:
        alpha_root = sequence_dir / alpha_dir
        if not alpha_root.exists():
            report.issues.append(f"missing alpha directory '{alpha_dir}'")
            return report
        alphas = _list_frames(alpha_root, (".png",))
        report.alpha_count = len(alphas)
        if report.alpha_count == 0:
            report.issues.append("no alpha mattes found")
            return report
        alpha_lookup = {frame.relative_to(alpha_root): frame for frame in alphas}
        for image_path in images:
            rel = image_path.relative_to(image_root).with_suffix(".png")
            if rel not in alpha_lookup:
                report.missing_alpha.append(str(rel))
    return report


def run_checks(dataset_root: Path, image_dir: str, alpha_dir: str | None, extensions: Sequence[str]) -> dict:
    dataset_root = dataset_root.expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root '{dataset_root}' does not exist.")
    sequence_dirs = [path for path in sorted(dataset_root.iterdir()) if path.is_dir()]
    reports: List[SequenceReport] = []
    for seq_dir in sequence_dirs:
        reports.append(check_sequence(seq_dir, image_dir, alpha_dir, extensions))
    valid = sum(1 for report in reports if report.is_valid)
    invalid = len(reports) - valid
    fingerprint = _fingerprint_reports(dataset_root, reports)
    payload = {
        "dataset_root": str(dataset_root),
        "dataset_fingerprint": fingerprint,
        "sequences_scanned": len(reports),
        "sequences_valid": valid,
        "sequences_invalid": invalid,
        "reports": [
            {
                "name": report.name,
                "image_count": report.image_count,
                "alpha_count": report.alpha_count,
                "missing_alpha": report.missing_alpha,
                "issues": report.issues,
                "is_valid": report.is_valid,
            }
            for report in reports
        ],
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/VideoMatting108"),
        help="Root directory containing VideoMatting108-style sequences.",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="images",
        help="Subdirectory with RGB frames.",
    )
    parser.add_argument(
        "--alpha-dir",
        type=str,
        default="alpha",
        help="Subdirectory with alpha mattes (omit for prediction-only datasets).",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=list(SUPPORTED_EXTS),
        help="Accepted image extensions for frames.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON report path (prints human summary otherwise).",
    )
    args = parser.parse_args()
    payload = run_checks(
        dataset_root=args.dataset_root,
        image_dir=args.image_dir,
        alpha_dir=args.alpha_dir,
        extensions=tuple(ext.lower() for ext in args.extensions),
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[dataset-check] Wrote integrity report to {args.json_out}")
    else:
        print(f"[dataset-check] Root: {payload['dataset_root']}")
        print(f"[dataset-check] Fingerprint: {payload['dataset_fingerprint']}")
        print(
            f"[dataset-check] {payload['sequences_valid']} / {payload['sequences_scanned']} sequences ready "
            f"({payload['sequences_invalid']} need fixes)"
        )
        for report in payload["reports"]:
            status = "OK" if report["is_valid"] else "BROKEN"
            suffix = ""
            if report["issues"]:
                suffix = f" issues: {', '.join(report['issues'])}"
            elif report["missing_alpha"]:
                suffix = f" missing alpha files: {len(report['missing_alpha'])}"
            print(f"  - {report['name']}: {status}{suffix}")
    if payload["sequences_invalid"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
