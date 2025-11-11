#!/usr/bin/env python3
"""Create a manageable subset from a large matting dataset.

This helper copies a limited number of sequences/frames into a new directory so
that we can iterate quickly on benchmarks or unit tests without needing the
full VideoMatting108 download on every machine. The script is format-agnostic
as long as each sequence uses a consistent layout (e.g., ``images/`` and
``alpha/`` subdirectories).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import shlex
import shutil
import socket
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm


SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
_FALLBACK_WARNED: set[str] = set()


@dataclass
class SequenceInfo:
    name: str
    source_dir: Path
    image_root: Path
    alpha_root: Path | None
    image_paths: list[Path]
    alpha_paths: list[Path]


def _discover_sequences(
    source_root: Path,
    image_dir: str,
    alpha_dir: str | None,
    extensions: Sequence[str],
) -> tuple[list[SequenceInfo], list[dict[str, str]]]:
    sequences: list[SequenceInfo] = []
    skipped: list[dict[str, str]] = []
    for seq_dir in sorted(source_root.iterdir()):
        if not seq_dir.is_dir():
            continue
        image_root = seq_dir / image_dir
        if not image_root.exists():
            skipped.append(
                {
                    "sequence": seq_dir.name,
                    "reason": f"missing image dir '{image_dir}'",
                }
            )
            continue
        images = sorted(
            path for path in image_root.rglob("*") if path.is_file() and path.suffix.lower() in extensions
        )
        if not images:
            skipped.append(
                {
                    "sequence": seq_dir.name,
                    "reason": "no frames with a supported extension",
                }
            )
            continue
        alpha_paths: list[Path] = []
        if alpha_dir:
            alpha_root = seq_dir / alpha_dir
            if not alpha_root.exists():
                tqdm.write(f"[subset] Skipping {seq_dir.name}: missing alpha dir '{alpha_dir}'")
                skipped.append(
                    {
                        "sequence": seq_dir.name,
                        "reason": f"missing alpha dir '{alpha_dir}'",
                    }
                )
                continue
            missing_alpha = False
            for img in images:
                rel = img.relative_to(image_root)
                candidate = alpha_root / rel.with_suffix(".png")
                if not candidate.exists():
                    tqdm.write(
                        f"[subset] Skipping {seq_dir.name}: missing alpha frame for {rel}"
                    )
                    skipped.append(
                        {
                            "sequence": seq_dir.name,
                            "reason": f"missing alpha frame for {rel}",
                        }
                    )
                    missing_alpha = True
                    break
                alpha_paths.append(candidate)
            if missing_alpha:
                continue
        sequences.append(
            SequenceInfo(
                name=seq_dir.name,
                source_dir=seq_dir,
                image_root=image_root,
                alpha_root=alpha_root if alpha_dir else None,
                image_paths=images,
                alpha_paths=alpha_paths,
            )
        )
    return sequences, skipped


def create_subset(
    source_root: Path,
    dest_root: Path,
    *,
    max_sequences: int | None,
    max_frames: int | None,
    image_dir: str,
    alpha_dir: str | None,
    extensions: Sequence[str],
    shuffle_sequences: bool,
    random_frames: bool,
    even_frames: bool,
    seed: int | None,
    copy_mode: str,
    hash_algorithm: str | None,
) -> tuple[list[dict], list[dict[str, str]]]:
    sequences, skipped_sequences = _discover_sequences(source_root, image_dir, alpha_dir, extensions)
    if not sequences:
        raise FileNotFoundError(f"No sequences found under {source_root}")
    if random_frames and even_frames:
        raise ValueError("Cannot enable both random and even frame sampling.")

    rng = random.Random(seed)
    if shuffle_sequences:
        rng.shuffle(sequences)
    selected = sequences[: max_sequences or len(sequences)]
    manifest: list[dict] = []
    dest_root.mkdir(parents=True, exist_ok=True)

    for seq in selected:
        seq_dest = dest_root / seq.name
        seq_dest_images = seq_dest / image_dir
        seq_dest_alpha = seq_dest / (alpha_dir or "alpha")
        seq_dest_images.mkdir(parents=True, exist_ok=True)
        if alpha_dir:
            seq_dest_alpha.mkdir(parents=True, exist_ok=True)

        frame_limit = max_frames or len(seq.image_paths)
        frame_indices = list(range(len(seq.image_paths)))
        sampling_mode = "head"
        if random_frames:
            count = min(frame_limit, len(frame_indices))
            selected_indices = sorted(rng.sample(frame_indices, k=count))
            sampling_mode = "random"
        elif even_frames:
            count = min(frame_limit, len(frame_indices))
            if count <= 0:
                selected_indices = []
            elif count == 1:
                selected_indices = [frame_indices[len(frame_indices) // 2]]
            elif count >= len(frame_indices):
                selected_indices = frame_indices
            else:
                max_index = len(frame_indices) - 1
                selected_indices = []
                for i in range(count):
                    pos = round(i * max_index / (count - 1))
                    if selected_indices:
                        pos = max(selected_indices[-1] + 1, pos)
                        remaining = count - i - 1
                        ceiling = max_index - remaining
                        pos = min(pos, ceiling)
                    selected_indices.append(pos)
            sampling_mode = "even"
        else:
            selected_indices = frame_indices[: min(frame_limit, len(frame_indices))]
        if not selected_indices:
            continue
        total = len(selected_indices)
        copied_images: list[str] = []
        copied_alpha: list[str] = []
        image_records: list[dict] = []
        alpha_records: list[dict] = []
        for idx in tqdm(selected_indices, desc=f"Copying {seq.name}", unit="frame"):
            image_path = seq.image_paths[idx]
            rel = image_path.relative_to(seq.image_root)
            dest_image = seq_dest_images / rel
            dest_image.parent.mkdir(parents=True, exist_ok=True)
            image_hash = _compute_hash(image_path, hash_algorithm) if hash_algorithm else None
            _transfer_file(image_path, dest_image, copy_mode)
            copied_images.append(str(dest_image.relative_to(dest_root)))
            if hash_algorithm and image_hash:
                image_records.append(
                    {
                        "path": str(dest_image.relative_to(dest_root)),
                        "hash": image_hash,
                        "hash_algorithm": hash_algorithm,
                        "source": str(image_path),
                    }
                )

            if seq.alpha_paths:
                alpha_src = seq.alpha_paths[idx]
                alpha_rel = (
                    alpha_src.relative_to(seq.alpha_root)
                    if seq.alpha_root
                    else rel.with_suffix(".png")
                )
                dest_alpha = seq_dest_alpha / alpha_rel
                dest_alpha.parent.mkdir(parents=True, exist_ok=True)
                alpha_hash = _compute_hash(alpha_src, hash_algorithm) if hash_algorithm else None
                _transfer_file(alpha_src, dest_alpha, copy_mode)
                copied_alpha.append(str(dest_alpha.relative_to(dest_root)))
                if hash_algorithm and alpha_hash:
                    alpha_records.append(
                        {
                            "path": str(dest_alpha.relative_to(dest_root)),
                            "hash": alpha_hash,
                            "hash_algorithm": hash_algorithm,
                            "source": str(alpha_src),
                        }
                    )

        manifest.append(
            {
                "sequence": seq.name,
                "frames": total,
                "source": str(seq.source_dir),
                "destination": str(seq_dest),
                "frame_sampling": sampling_mode,
                "images": copied_images,
                "alphas": copied_alpha,
                "frame_indices": selected_indices,
                "copy_mode": copy_mode,
                "image_records": image_records,
                "alpha_records": alpha_records,
            }
        )

    return manifest, skipped_sequences


def _transfer_file(src: Path, dest: Path, mode: str) -> None:
    """Copy/link a file according to the requested mode with fallbacks."""
    if mode == "copy":
        shutil.copy2(src, dest)
        return
    if dest.exists():
        dest.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dest)
        except OSError as exc:
            if "hardlink" not in _FALLBACK_WARNED:
                tqdm.write(f"[subset] Hardlink failed ({exc}); falling back to copy2")
                _FALLBACK_WARNED.add("hardlink")
            shutil.copy2(src, dest)
        return
    if mode == "symlink":
        try:
            dest.symlink_to(src)
        except OSError as exc:
            if "symlink" not in _FALLBACK_WARNED:
                tqdm.write(f"[subset] Symlink failed ({exc}); falling back to copy2")
                _FALLBACK_WARNED.add("symlink")
            shutil.copy2(src, dest)
        return
    raise ValueError(f"Unsupported copy mode: {mode}")


def _compute_hash(path: Path, algorithm: str | None) -> str | None:
    if not algorithm:
        return None
    hasher = hashlib.new(algorithm)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _detect_git_state() -> dict[str, Any] | None:
    """Best-effort capture of the repository commit + dirty state."""
    try:
        root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    repo_root = root_result.stdout.strip()
    if not repo_root:
        return None
    def _run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=repo_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
        output = result.stdout.strip()
        return output or None

    commit = _run_git("rev-parse", "HEAD")
    status = _run_git("status", "--porcelain")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    describe = _run_git("describe", "--tags", "--always")
    git_info: dict[str, Any] = {"root": repo_root}
    if commit:
        git_info["commit"] = commit
    if status is not None:
        git_info["dirty"] = bool(status)
    if branch:
        git_info["branch"] = branch
    if describe:
        git_info["describe"] = describe
    return git_info


def _build_manifest_metadata(manifest_uid: str) -> dict[str, Any]:
    """Capture environment details so manifests remain auditable."""
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    command = " ".join(shlex.quote(arg) for arg in sys.argv)
    metadata: dict[str, Any] = {
        "tool": "create_subset_dataset.py",
        "created_at": created_at,
        "command": command,
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "manifest_uid": manifest_uid,
    }
    user = os.environ.get("USER") or os.environ.get("USERNAME")
    if user:
        metadata["user"] = user
    git_state = _detect_git_state()
    if git_state:
        metadata["git"] = git_state
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source dataset root")
    parser.add_argument("--dest", type=Path, required=True, help="Destination subset root")
    parser.add_argument("--max-sequences", type=int, default=4, help="Max sequences to copy")
    parser.add_argument("--max-frames", type=int, default=150, help="Max frames per sequence")
    parser.add_argument("--image-dir", type=str, default="images", help="Subdirectory with RGB frames")
    parser.add_argument("--alpha-dir", type=str, default="alpha", help="Subdirectory with alpha mattes (optional)")
    parser.add_argument("--manifest", type=Path, help="Optional path to save the copy manifest as JSON")
    parser.add_argument("--shuffle-sequences", action="store_true", help="Shuffle sequences before selecting")
    parser.add_argument(
        "--random-frames",
        action="store_true",
        help="Sample frames randomly instead of taking the first N frames per sequence",
    )
    parser.add_argument(
        "--even-frames",
        action="store_true",
        help="Evenly space the selected frames across each sequence for broader coverage",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        help="Seed used for sequence/frame sampling (default: system entropy)",
    )
    parser.add_argument(
        "--ext",
        type=str,
        nargs="*",
        default=list(SUPPORTED_EXTS),
        help="Image extensions to include",
    )
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to materialize files in the subset (copy=default, hardlink/symlink save disk)",
    )
    parser.add_argument(
        "--hash-files",
        action="store_true",
        help="Include cryptographic hashes for each copied frame in the manifest",
    )
    parser.add_argument(
        "--hash-algorithm",
        type=str,
        default="sha256",
        help="Hash algorithm to use when --hash-files is set (default: sha256)",
    )

    args = parser.parse_args()
    if args.random_frames and args.even_frames:
        parser.error("--random-frames and --even-frames cannot be used together")
    hash_algorithm: str | None = None
    if args.hash_files:
        algo = args.hash_algorithm.lower()
        if algo not in hashlib.algorithms_available:
            parser.error(f"Hash algorithm '{args.hash_algorithm}' is not supported on this platform")
        hash_algorithm = algo

    extensions = tuple(ext.lower() for ext in args.ext)
    manifest, skipped_sequences = create_subset(
        args.source,
        args.dest,
        max_sequences=args.max_sequences,
        max_frames=args.max_frames,
        image_dir=args.image_dir,
        alpha_dir=args.alpha_dir,
        extensions=extensions,
        shuffle_sequences=args.shuffle_sequences,
        random_frames=args.random_frames,
        even_frames=args.even_frames,
        seed=args.random_seed,
        copy_mode=args.copy_mode,
        hash_algorithm=hash_algorithm,
    )
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest_uid = uuid.uuid4().hex
        metadata = _build_manifest_metadata(manifest_uid)
        manifest_payload = {
            "source": str(args.source),
            "destination": str(args.dest),
            "image_dir": args.image_dir,
            "alpha_dir": args.alpha_dir,
            "extensions": list(extensions),
            "max_sequences": args.max_sequences,
            "max_frames": args.max_frames,
            "shuffle_sequences": args.shuffle_sequences,
            "random_frames": args.random_frames,
            "even_frames": args.even_frames,
            "seed": args.random_seed,
            "copy_mode": args.copy_mode,
            "hash_files": args.hash_files,
            "hash_algorithm": hash_algorithm,
            "manifest_uid": manifest_uid,
            "metadata": metadata,
            "entries": manifest,
            "skipped_sequences": skipped_sequences,
        }
        args.manifest.write_text(json.dumps(manifest_payload, indent=2))
    for entry in manifest:
        print(
            f"Copied {entry['frames']} frames from {entry['sequence']} "
            f"→ {entry['destination']}"
        )
    if skipped_sequences:
        print(f"Skipped {len(skipped_sequences)} sequence(s) due to validation issues:")
        for record in skipped_sequences:
            print(f"  - {record['sequence']}: {record['reason']}")


if __name__ == "__main__":
    main()
