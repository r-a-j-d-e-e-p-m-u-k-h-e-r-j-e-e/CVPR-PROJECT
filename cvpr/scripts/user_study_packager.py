#!/usr/bin/env python
"""Assemble randomized A/B clips for user studies."""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path
from typing import List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create randomized A/B video pairs")
    parser.add_argument("method_a", type=Path, help="Directory with reference method videos")
    parser.add_argument("method_b", type=Path, help="Directory with EC-TSS videos")
    parser.add_argument("output", type=Path, help="Output directory for randomized clips")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    parser.add_argument("--extensions", nargs="*", default=[".mp4", ".mov", ".mkv"], help="Video extensions to consider")
    return parser.parse_args()


def collect_files(root: Path, extensions: List[str]) -> List[Path]:
    files: List[Path] = []
    for path in sorted(root.iterdir()):
        if path.suffix.lower() in extensions:
            files.append(path)
    return files


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    extensions = [ext.lower() for ext in args.extensions]
    files_a = collect_files(args.method_a, extensions)
    files_b = collect_files(args.method_b, extensions)

    lookup_b = {path.name: path for path in files_b}
    paired: List[Tuple[Path, Path]] = []
    for file_a in files_a:
        if file_a.name in lookup_b:
            paired.append((file_a, lookup_b[file_a.name]))

    if not paired:
        raise SystemExit("No matching filenames between the two directories")

    metadata_path = args.output / "pairs.csv"
    rows = []

    for clip_idx, (path_a, path_b) in enumerate(paired):
        clip_dir = args.output / f"clip_{clip_idx:03d}"
        clip_dir.mkdir(parents=True, exist_ok=True)

        order = rng.choice([(path_a, path_b), (path_b, path_a)])
        variant_names = ["option1", "option2"]
        answers = []
        for variant_name, source in zip(variant_names, order):
            target = clip_dir / f"{variant_name}{source.suffix.lower()}"
            shutil.copy2(source, target)
            answers.append("A" if source == path_a else "B")

        rows.append(
            {
                "clip_id": f"clip_{clip_idx:03d}",
                "filename": path_a.name,
                "option1": answers[0],
                "option2": answers[1],
            }
        )

    with metadata_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "filename", "option1", "option2"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Created {len(rows)} randomized clips at {args.output}")


if __name__ == "__main__":
    main()
