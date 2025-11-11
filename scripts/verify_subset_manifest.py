#!/usr/bin/env python3
"""Verify subset manifests by checking file existence and optional hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence


def _resolve_path(path_str: str, bases: Sequence[Path]) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    for base in bases:
        candidate = (base / path).resolve()
        if candidate.exists():
            return candidate
    return (bases[0] / path).resolve()


def _compute_hash(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ensure_within_root(path: Path, root: Path, description: str, errors: list[str]) -> None:
    """Ensure `path` resides within `root` to keep manifests self-contained."""
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        errors.append(f"{description} '{path}' is outside destination root '{root}'")


def _verify_record(record: dict, root: Path, hash_checks: bool, errors: list[str]) -> None:
    record_path = Path(record["path"])
    path = record_path if record_path.is_absolute() else root / record_path
    _ensure_within_root(path, root, "hash record path", errors)
    if not path.exists():
        errors.append(f"missing file: {path}")
        return
    if hash_checks:
        algorithm = record.get("hash_algorithm")
        expected = record.get("hash")
        if not algorithm or not expected:
            errors.append(f"record missing hash metadata: {record}")
            return
        actual = _compute_hash(path, algorithm)
        if actual != expected:
            errors.append(f"hash mismatch: {path} (expected {expected}, got {actual})")


def _verify_source_record_content(
    *,
    record: dict,
    entry_name: str,
    source_path: Path,
    errors: list[str],
) -> None:
    if not source_path.exists():
        errors.append(f"{entry_name} source file missing: {source_path}")
        return
    algorithm = record.get("hash_algorithm")
    expected = record.get("hash")
    if not algorithm or not expected:
        errors.append(
            f"{entry_name} source record missing hash metadata (hash_algorithm/hash required): {record}"
        )
        return
    actual = _compute_hash(source_path, algorithm)
    if actual != expected:
        errors.append(
            f"{entry_name} source mismatch for {source_path} (expected {expected}, got {actual})"
        )


def _verify_hash_record_coverage(
    *,
    kind: str,
    entry_name: str,
    expected_paths: Sequence[str],
    records: Sequence[dict],
    errors: list[str],
) -> None:
    """Ensure each file listed in the manifest has a corresponding hash record."""
    normalized_expected = {str(Path(path)) for path in expected_paths}
    normalized_records: set[str] = set()
    for record in records:
        record_path = record.get("path")
        if not record_path:
            errors.append(f"{entry_name} {kind} record missing 'path': {record}")
            continue
        normalized_records.add(str(Path(record_path)))
    missing = sorted(normalized_expected - normalized_records)
    extra = sorted(normalized_records - normalized_expected)
    if missing:
        errors.append(
            f"{entry_name} {kind} missing hash records for: {', '.join(missing)}"
        )
    if extra:
        errors.append(
            f"{entry_name} {kind} hash records reference unknown files: {', '.join(extra)}"
        )


def _verify_entry(
    entry: dict,
    dest_root: Path,
    bases: Sequence[Path],
    source_root: Path | None,
    source_bases: Sequence[Path],
    hash_checks: bool,
    require_hash_records: bool,
    verify_source_content: bool,
    errors: list[str],
) -> None:
    entry_name = entry.get("sequence") or entry.get("destination") or "<unknown sequence>"
    seq_root = _resolve_path(entry["destination"], bases)
    _ensure_within_root(seq_root, dest_root, f"{entry_name} destination", errors)
    if not seq_root.exists():
        errors.append(f"sequence destination missing: {seq_root}")
    if source_root and entry.get("source"):
        source_path = _resolve_path(entry["source"], source_bases)
        _ensure_within_root(source_path, source_root, f"{entry_name} source", errors)
    for rel in entry.get("images", []):
        path = Path(rel)
        target = path if path.is_absolute() else dest_root / path
        _ensure_within_root(target, dest_root, f"{entry_name} image", errors)
        if not target.exists():
            errors.append(f"missing image: {target}")
    for rel in entry.get("alphas", []):
        path = Path(rel)
        target = path if path.is_absolute() else dest_root / path
        _ensure_within_root(target, dest_root, f"{entry_name} alpha", errors)
        if not target.exists():
            errors.append(f"missing alpha: {target}")

    for record in entry.get("image_records", []):
        _verify_record(record, dest_root, hash_checks, errors)
        record_source = record.get("source")
        source_path: Path | None = None
        if source_root and record_source:
            source_path = _resolve_path(record_source, source_bases)
            _ensure_within_root(source_path, source_root, f"{entry_name} image record source", errors)
        elif source_root and not record_source:
            errors.append(f"{entry_name} image record missing source path: {record}")
        if verify_source_content and record_source:
            if source_path is None:
                source_path = _resolve_path(record_source, source_bases)
            _verify_source_record_content(
                record=record,
                entry_name=f"{entry_name} image",
                source_path=source_path,
                errors=errors,
            )
        elif verify_source_content and not record_source:
            errors.append(f"{entry_name} image record cannot verify source content without 'source': {record}")
    for record in entry.get("alpha_records", []):
        _verify_record(record, dest_root, hash_checks, errors)
        record_source = record.get("source")
        source_path = None
        if source_root and record_source:
            source_path = _resolve_path(record_source, source_bases)
            _ensure_within_root(source_path, source_root, f"{entry_name} alpha record source", errors)
        elif source_root and not record_source:
            errors.append(f"{entry_name} alpha record missing source path: {record}")
        if verify_source_content and record_source:
            if source_path is None:
                source_path = _resolve_path(record_source, source_bases)
            _verify_source_record_content(
                record=record,
                entry_name=f"{entry_name} alpha",
                source_path=source_path,
                errors=errors,
            )
        elif verify_source_content and not record_source:
            errors.append(f"{entry_name} alpha record cannot verify source content without 'source': {record}")
    if require_hash_records:
        _verify_hash_record_coverage(
            kind="images",
            entry_name=entry_name,
            expected_paths=entry.get("images", []),
            records=entry.get("image_records", []),
            errors=errors,
        )
        _verify_hash_record_coverage(
            kind="alphas",
            entry_name=entry_name,
            expected_paths=entry.get("alphas", []),
            records=entry.get("alpha_records", []),
            errors=errors,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to a manifest created by create_subset_dataset.py")
    parser.add_argument(
        "--root",
        type=Path,
        help="Override destination root (defaults to manifest['destination'] resolved relative to the manifest)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help=(
            "Optional original dataset root; when provided (or when manifest['source'] exists) "
            "all source paths must remain within this directory."
        ),
    )
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Only verify file existence (skip recomputing hashes even if present)",
    )
    parser.add_argument(
        "--verify-source-content",
        action="store_true",
        help=(
            "Recompute hashes for each record source file to ensure the subset still matches the original dataset. "
            "Requires hash-enabled manifests and a resolvable source root."
        ),
    )
    args = parser.parse_args()

    manifest_path = args.manifest
    data = json.loads(manifest_path.read_text())
    manifest_dir = manifest_path.parent
    default_bases = (manifest_dir, Path.cwd())
    dest_root = args.root.resolve() if args.root else _resolve_path(data["destination"], default_bases)
    if not dest_root.exists():
        raise FileNotFoundError(f"Destination root '{dest_root}' does not exist")
    source_root: Path | None = None
    if args.source_root:
        source_root = args.source_root.resolve()
    elif data.get("source"):
        source_root = _resolve_path(data["source"], default_bases)

    metadata = data.get("metadata") or {}
    manifest_uid = data.get("manifest_uid")
    metadata_uid = metadata.get("manifest_uid")
    if metadata_uid and manifest_uid and metadata_uid != manifest_uid:
        raise ValueError(
            f"Manifest UID mismatch between top-level ('{manifest_uid}') and metadata ('{metadata_uid}')."
        )
    if not manifest_uid and metadata_uid:
        manifest_uid = metadata_uid

    errors: list[str] = []
    entry_bases = (dest_root.parent, manifest_dir, Path.cwd())
    source_bases: Sequence[Path] = ()
    if source_root:
        source_bases = (source_root, manifest_dir, Path.cwd())
    verify_source_content = args.verify_source_content
    if verify_source_content and not source_root:
        raise SystemExit("--verify-source-content requires --source-root or manifest['source']")
    require_hash_records = bool(data.get("hash_files"))
    if verify_source_content and not require_hash_records:
        raise SystemExit("--verify-source-content can only be used with hash-enabled manifests")
    for entry in data.get("entries", []):
        _verify_entry(
            entry,
            dest_root,
            entry_bases,
            source_root,
            source_bases,
            not args.skip_hash,
            require_hash_records,
            verify_source_content,
            errors,
        )

    if errors:
        print("Manifest verification FAILED:")
        for err in errors:
            print(f" - {err}")
        raise SystemExit(1)
    uid_suffix = f" (uid={manifest_uid})" if manifest_uid else ""
    print(f"Manifest {manifest_path}{uid_suffix} verified successfully against {dest_root}")


if __name__ == "__main__":
    main()
