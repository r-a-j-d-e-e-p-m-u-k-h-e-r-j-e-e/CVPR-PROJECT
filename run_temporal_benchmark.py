#!/usr/bin/env python3
"""
Optimized temporal benchmark focusing on FCD/HFTE metrics.
Uses minimal memory by processing in chunks and clearing GPU cache.
"""
import argparse
import gc
import sys
import csv
import json
import math
import platform
import random
import subprocess
import fnmatch
import hashlib
import shutil
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np
import cv2
from tqdm import tqdm
import onnxruntime as ort

# Imports
from cvpr.src.video_dataset import VideoMattingDataset, VideoSequence
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.stabilizer import TemporalStabilizer
from cvpr.src.edge_utils import estimate_hairline_mask
from cvpr.src.flow_utils import compute_farneback_flow
from cvpr.src.metrics import (
    edge_orientation_jitter,
    edge_weighted_flow_delta,
    edge_weighted_high_frequency_temporal_energy,
    flow_compensated_delta,
    flow_occlusion_weight_map,
    high_frequency_temporal_energy,
    phase_residual_energy,
)

try:
    # Local integrity checker ensures benchmarks never run on corrupt datasets.
    from scripts.check_dataset_integrity import (
        SUPPORTED_EXTS as DATASET_FRAME_EXTENSIONS,
        run_checks as validate_dataset_integrity,
    )
except ImportError:  # pragma: no cover - fallback when script is relocated.
    validate_dataset_integrity = None
    DATASET_FRAME_EXTENSIONS = (".png", ".jpg", ".jpeg")

SUPPORTED_SKIP_REASONS: tuple[str, ...] = ("insufficient_frames", "no_metrics", "unknown")
EDGE_ATTENTION_GAIN_ACTIVE_DELTA: float = 0.02
REPO_ROOT = Path(__file__).resolve().parent
VERIFY_SUBSET_MANIFEST_SCRIPT = REPO_ROOT / "scripts" / "verify_subset_manifest.py"
SUBSET_MANIFEST_CSV_FIELDNAMES: tuple[str, ...] = (
    "subset_manifest_path",
    "subset_manifest_uid",
    "subset_manifest_destination",
    "subset_manifest_source",
    "subset_manifest_entry_count",
    "subset_manifest_hash_files",
    "subset_manifest_hash_algorithm",
    "subset_manifest_copy_mode",
    "subset_manifest_max_sequences",
    "subset_manifest_max_frames",
    "subset_manifest_shuffle_sequences",
    "subset_manifest_random_frames",
    "subset_manifest_even_frames",
    "subset_manifest_seed",
    "subset_manifest_verified",
    "subset_manifest_verified_at",
    "subset_manifest_verification_skip_hash",
    "subset_manifest_image_dir",
    "subset_manifest_alpha_dir",
    "subset_manifest_extensions",
    "subset_manifest_created_at",
    "subset_manifest_command",
    "subset_manifest_tool",
    "subset_manifest_hostname",
    "subset_manifest_user",
    "subset_manifest_python_version",
    "subset_manifest_platform",
    "subset_manifest_git_commit",
    "subset_manifest_git_branch",
    "subset_manifest_git_describe",
    "subset_manifest_git_dirty",
    "subset_manifest_git_root",
)


def _dataset_has_sequences(dataset_root: Path, image_dir: str, extensions: Sequence[str]) -> bool:
    """
    Return True when ``dataset_root`` contains at least one valid sequence.

    A valid sequence is any subdirectory that has an ``image_dir`` folder with
    at least one frame whose suffix matches ``extensions`` (case-insensitive).
    """

    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        return False
    lowered_exts = tuple(ext.lower() for ext in extensions if ext)
    try:
        for entry in dataset_root.iterdir():
            if not entry.is_dir():
                continue
            image_root = entry / image_dir
            if not image_root.exists():
                continue
            for frame in image_root.rglob("*"):
                if not frame.is_file():
                    continue
                if not lowered_exts or frame.suffix.lower() in lowered_exts:
                    return True
    except OSError:
        return False
    return False


def _archive_top_levels_from_names(raw_names: Sequence[str]) -> set[str]:
    """
    Return the unique top-level entries present inside an archive.
    """
    top_levels: set[str] = set()
    for raw in raw_names:
        if not raw:
            continue
        raw = raw.lstrip("/").split("/", 1)[0].strip()
        if not raw or raw == "__MACOSX":
            continue
        top_levels.add(raw)
        if len(top_levels) > 1:
            break
    return top_levels


def _maybe_materialize_dataset_from_archive(
    dataset_root: Path, image_dir: str, extensions: Sequence[str]
) -> bool:
    """
    If an archive for ``dataset_root`` exists (e.g., VideoMatting108.zip) and the dataset
    folder is empty, automatically extract it so benchmarks can proceed without manual
    unzip steps. Returns True when new sequences become available.
    """

    dataset_root = Path(dataset_root)
    if _dataset_has_sequences(dataset_root, image_dir, extensions):
        return False

    parent = dataset_root.parent
    candidate_suffixes: tuple[str, ...] = (".zip", ".tar.gz", ".tgz", ".tar")
    archive_path: Optional[Path] = None
    for suffix in candidate_suffixes:
        candidate = parent / f"{dataset_root.name}{suffix}"
        try:
            if candidate.exists() and candidate.is_file():
                if candidate.stat().st_size <= 0:
                    print(
                        f"[dataset] Archive {candidate} is empty; skipping automatic extraction."
                    )
                    continue
                archive_path = candidate
                break
        except OSError:
            continue

    if archive_path is None:
        return False

    print(
        f"[dataset] No sequences detected under {dataset_root}. "
        f"Attempting to extract archive {archive_path}..."
    )
    dataset_root.mkdir(parents=True, exist_ok=True)
    extracted = False
    try:
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as archive:
                top_levels = _archive_top_levels_from_names(archive.namelist())
                if len(top_levels) == 1 and dataset_root.name in top_levels:
                    target_dir = dataset_root.parent
                else:
                    target_dir = dataset_root
                archive.extractall(target_dir)
        else:
            with tarfile.open(archive_path, "r:*") as archive:
                names = [member.name for member in archive.getmembers()]
                top_levels = _archive_top_levels_from_names(names)
                if len(top_levels) == 1 and dataset_root.name in top_levels:
                    target_dir = dataset_root.parent
                else:
                    target_dir = dataset_root
                archive.extractall(target_dir)
        extracted = True
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        print(f"[dataset] WARNING: Failed to extract {archive_path}: {exc}")
        return False

    if not extracted:
        return False

    if _dataset_has_sequences(dataset_root, image_dir, extensions):
        print(f"[dataset] Archive extraction succeeded; sequences ready under {dataset_root}.")
        return True

    nested_root = dataset_root / dataset_root.name
    if nested_root.exists() and nested_root.is_dir():
        try:
            nested_entries = list(nested_root.iterdir())
        except OSError:
            nested_entries = []
        if nested_entries and not _dataset_has_sequences(dataset_root, image_dir, extensions):
            print(
                f"[dataset] Detected nested archive structure at {nested_root}. "
                "Relocating contents to dataset root."
            )
            for entry in nested_entries:
                destination = dataset_root / entry.name
                if destination.exists():
                    if destination.is_dir():
                        shutil.rmtree(destination)
                    else:
                        destination.unlink()
                entry.rename(destination)
            try:
                nested_root.rmdir()
            except OSError:
                pass

    if _dataset_has_sequences(dataset_root, image_dir, extensions):
        print(f"[dataset] Archive extraction succeeded after flattening nested directory.")
        return True

    print(
        f"[dataset] WARNING: Archive {archive_path} was extracted, "
        f"but no sequences were found under {dataset_root}."
    )
    return False


def _normalize_skip_reason(value: str) -> str:
    """
    Normalize CLI-provided skip reason filters so users can pass case-insensitive values
    (e.g., "Insufficient-Frames") without guessing the exact snake_case token.
    """
    cleaned = value.strip().lower()
    if not cleaned:
        return ""
    for delimiter in ("-", " "):
        cleaned = cleaned.replace(delimiter, "_")
    normalized_parts = [part for part in cleaned.split("_") if part]
    return "_".join(normalized_parts)


def _collect_git_metadata() -> dict[str, str | bool]:
    git_info: dict[str, str | bool] = {}
    try:
        subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return git_info

    def _run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        return result.stdout.strip() or None

    commit = _run_git("rev-parse", "HEAD")
    if commit:
        git_info["git_commit"] = commit
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    if branch:
        git_info["git_branch"] = branch
    status = _run_git("status", "--porcelain")
    if status is not None:
        git_info["git_dirty"] = bool(status)
    describe = _run_git("describe", "--tags", "--always")
    if describe:
        git_info["git_describe"] = describe
    return git_info


def _collect_version_info() -> dict[str, str | bool]:
    versions: dict[str, str | bool] = {
        "python": platform.python_version(),
        "numpy": getattr(np, "__version__", "unknown"),
        "opencv": getattr(cv2, "__version__", "unknown"),
        "onnxruntime": getattr(ort, "__version__", "unknown"),
    }
    try:
        import torch  # type: ignore

        versions["torch"] = getattr(torch, "__version__", "unknown")
    except Exception:
        # Torch is optional for discovery/CPU-only flows, so ignore import errors.
        pass
    versions.update(_collect_git_metadata())
    return versions


def _write_json_file(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as manifest_file:
        json.dump(payload, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")


def _write_manifest(path: Path, payload: dict) -> None:
    _write_json_file(path, payload)


def _write_console_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content_lines = lines if lines else ["(no aggregate summary captured)"]
    content = "\n".join(content_lines).rstrip() + "\n"
    with path.open("w", encoding="utf-8") as report_file:
        report_file.write(content)


def _json_safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return None


def _json_safe_float_list(values: Optional[Sequence[Any]]) -> list[Optional[float]]:
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        iterable = values.reshape(-1).tolist()
    else:
        try:
            iterable = list(values)
        except TypeError:
            iterable = [values]
    return [_json_safe_float(v) for v in iterable]


def _json_safe_int(value: Any) -> Optional[int]:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isfinite(value):
            return int(value)
    return None


def _build_edge_attention_telemetry_entry(
    *,
    run_id: str,
    dataset_label: str,
    sequence_name: str,
    sequence_index: Optional[int],
    frames_processed: int,
    frames_planned: int,
    frames_available: int,
    throughput_fps: Optional[float],
    metrics_row: dict[str, Any],
    gain_trace: Optional[Sequence[Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    frames_total = _json_safe_int(metrics_row.get("frames"))
    frame_pairs = _json_safe_int(metrics_row.get("frame_pairs"))
    entry = {
        "timestamp": timestamp,
        "run_id": run_id,
        "dataset": dataset_label,
        "sequence": sequence_name,
        "sequence_index": _json_safe_int(sequence_index),
        "frames_processed": int(frames_processed),
        "frames_planned": int(frames_planned),
        "frames_available": int(frames_available),
        "frames_total_reported": frames_total,
        "frame_pairs": frame_pairs,
        "throughput_fps": _json_safe_float(throughput_fps),
    }
    metrics = {
        "FCD_mean": _json_safe_float(metrics_row.get("FCD_mean")),
        "FCD_p95": _json_safe_float(metrics_row.get("FCD_p95")),
        "HFTE_mean": _json_safe_float(metrics_row.get("HFTE_mean")),
        "HFTE_p95": _json_safe_float(metrics_row.get("HFTE_p95")),
        "EdgeFCD_mean": _json_safe_float(metrics_row.get("EdgeFCD_mean")),
        "EdgeFCD_p95": _json_safe_float(metrics_row.get("EdgeFCD_p95")),
        "EdgeHFTE_mean": _json_safe_float(metrics_row.get("EdgeHFTE_mean")),
        "EdgeHFTE_p95": _json_safe_float(metrics_row.get("EdgeHFTE_p95")),
        "OcclFCD_mean": _json_safe_float(metrics_row.get("OcclFCD_mean")),
        "OcclFCD_p95": _json_safe_float(metrics_row.get("OcclFCD_p95")),
        "OcclHFTE_mean": _json_safe_float(metrics_row.get("OcclHFTE_mean")),
        "OcclHFTE_p95": _json_safe_float(metrics_row.get("OcclHFTE_p95")),
        "HairFCD_mean": _json_safe_float(metrics_row.get("HairFCD_mean")),
        "HairHFTE_mean": _json_safe_float(metrics_row.get("HairHFTE_mean")),
        "BandFCD_mean": _json_safe_float(metrics_row.get("BandFCD_mean")),
        "BandHFTE_mean": _json_safe_float(metrics_row.get("BandHFTE_mean")),
    }
    tail_gains = {
        "TailGain_FCD_percent": _json_safe_float(metrics_row.get("TailGain_FCD_percent")),
        "TailGain_HFTE_percent": _json_safe_float(metrics_row.get("TailGain_HFTE_percent")),
        "TailGain_EdgeFCD_percent": _json_safe_float(metrics_row.get("TailGain_EdgeFCD_percent")),
        "TailGain_EdgeHFTE_percent": _json_safe_float(metrics_row.get("TailGain_EdgeHFTE_percent")),
        "TailGain_OcclFCD_percent": _json_safe_float(metrics_row.get("TailGain_OcclFCD_percent")),
        "TailGain_OcclHFTE_percent": _json_safe_float(metrics_row.get("TailGain_OcclHFTE_percent")),
        "TailGain_HairFCD_percent": _json_safe_float(metrics_row.get("TailGain_HairFCD_percent")),
        "TailGain_HairHFTE_percent": _json_safe_float(metrics_row.get("TailGain_HairHFTE_percent")),
        "TailGain_BandFCD_percent": _json_safe_float(metrics_row.get("TailGain_BandFCD_percent")),
        "TailGain_BandHFTE_percent": _json_safe_float(metrics_row.get("TailGain_BandHFTE_percent")),
        "EdgeConsistencyGain_percent": _json_safe_float(metrics_row.get("EdgeConsistencyGain_percent")),
    }
    edge_gain_stats = {
        "mean": _json_safe_float(metrics_row.get("EdgeAttnGain_mean")),
        "std": _json_safe_float(metrics_row.get("EdgeAttnGain_std")),
        "min": _json_safe_float(metrics_row.get("EdgeAttnGain_min")),
        "max": _json_safe_float(metrics_row.get("EdgeAttnGain_max")),
        "last": _json_safe_float(metrics_row.get("EdgeAttnGain_last")),
        "dev_mean": _json_safe_float(metrics_row.get("EdgeAttnGain_dev_mean")),
        "dev_p95": _json_safe_float(metrics_row.get("EdgeAttnGain_dev_p95")),
        "active_rate": _json_safe_float(metrics_row.get("EdgeAttnGain_active_rate")),
    }
    entry["edge_attention"] = {
        "config": config,
        "gain_trace": _json_safe_float_list(gain_trace),
        "gain_stats": edge_gain_stats,
    }
    entry["metrics"] = metrics
    entry["tail_gains"] = tail_gains
    return entry


def _write_file_sha256(source: Path, digest_path: Path) -> str:
    hasher = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if not chunk:
                break
            hasher.update(chunk)
    digest_value = hasher.hexdigest()
    digest_path.parent.mkdir(parents=True, exist_ok=True)
    digest_path.write_text(digest_value + "\n", encoding="utf-8")
    return digest_value


def _compute_percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return float("nan")
    try:
        return float(np.percentile(values, percentile))
    except Exception:
        return float("nan")


def _mean_of_finite(values: Sequence[float]) -> float:
    """Return the mean over finite values, otherwise NaN."""

    finite_vals = [
        float(v)
        for v in values
        if isinstance(v, (int, float)) and np.isfinite(v)
    ]
    if not finite_vals:
        return float("nan")
    return float(np.mean(finite_vals))


def _compute_burst_ratio(tail_value: float, mean_value: float) -> float:
    if (
        not math.isfinite(tail_value)
        or not math.isfinite(mean_value)
        or mean_value <= 0
    ):
        return float("nan")
    return tail_value / mean_value


def _compute_tail_gain_percent(baseline_tail: float, challenger_tail: float) -> float:
    """
    Positive value means the challenger reduced the tail relative to the per-frame baseline.
    """
    if (
        not math.isfinite(baseline_tail)
        or not math.isfinite(challenger_tail)
        or baseline_tail <= 0
    ):
        return float("nan")
    return ((baseline_tail - challenger_tail) / baseline_tail) * 100.0


def _sanitize_sequence_name_for_cache(name: str) -> str:
    sanitized = "".join(char if char.isalnum() or char in ("_", "-") else "_" for char in name)
    sanitized = sanitized.strip("_-")
    return sanitized or "sequence"


def _load_or_compute_cached_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    cache_dir: Path | None,
    sequence_name: str,
    prev_index: int,
    curr_index: int,
    cache_namespace: str | None = None,
) -> np.ndarray:
    if cache_dir is None:
        return compute_farneback_flow(prev_gray, curr_gray)

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_sequence_name_for_cache(sequence_name)
    namespace_hash = "default"
    if cache_namespace:
        namespace_hash = hashlib.sha1(cache_namespace.encode("utf-8")).hexdigest()[:12]
    cache_path = cache_dir / f"{namespace_hash}_{safe_name}_{prev_index:05d}_{curr_index:05d}.npy"

    if cache_path.exists():
        try:
            flow = np.load(cache_path)
            if flow.shape[:2] == prev_gray.shape:
                return flow.astype(np.float32)
        except Exception:
            pass

    flow = compute_farneback_flow(prev_gray, curr_gray)
    try:
        np.save(cache_path, flow.astype(np.float32))
    except Exception:
        pass
    return flow


def _format_method_label(method_name: str, ema_decay: float) -> str:
    label_map = {
        "per_frame": "Per-Frame",
        "ema": f"EMA-{ema_decay:g}",
        "ectss": "EC-TSS",
    }
    return label_map.get(method_name, method_name)


def _warp_mask_with_flow(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp a weighting mask forward using optical flow."""

    if mask is None or flow is None:
        return mask
    h, w = mask.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(
        mask.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return warped


def _combine_weight_maps(
    *,
    mode: str,
    current_mask: Optional[np.ndarray],
    previous_mask: Optional[np.ndarray],
    flow_forward: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Merge current/previous soft masks according to the requested strategy."""

    if current_mask is None and previous_mask is None:
        return None
    if mode == "current" or flow_forward is None:
        return current_mask
    if mode == "running":
        if current_mask is None:
            return previous_mask
        if previous_mask is None:
            return current_mask
        return np.maximum(current_mask, previous_mask)
    if mode == "flow_union":
        union = current_mask.copy() if current_mask is not None else None
        if previous_mask is not None:
            warped_prev = _warp_mask_with_flow(previous_mask, flow_forward)
            union = warped_prev if union is None else np.maximum(union, warped_prev)
        return union
    raise ValueError(f"Unsupported hair mask mode: {mode}")


def _combine_hair_masks(
    *,
    mode: str,
    current_mask: Optional[np.ndarray],
    previous_mask: Optional[np.ndarray],
    flow_forward: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Backward-compatible wrapper that specializes _combine_weight_maps for hair metrics."""

    return _combine_weight_maps(
        mode=mode,
        current_mask=current_mask,
        previous_mask=previous_mask,
        flow_forward=flow_forward,
    )


def _apply_occlusion_weight(
    mask: Optional[np.ndarray],
    occlusion_weight: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Gate a weight map with an occlusion reliability mask."""

    if mask is None or occlusion_weight is None:
        return mask
    mask_f = mask.astype(np.float32)
    occ = np.clip(occlusion_weight.astype(np.float32), 0.0, 1.0)
    if occ.ndim == 3 and occ.shape[-1] == 1:
        occ = occ[..., 0]
    if occ.shape != mask_f.shape:
        occ = cv2.resize(occ, (mask_f.shape[1], mask_f.shape[0]), interpolation=cv2.INTER_LINEAR)
    weighted = mask_f * occ
    if np.max(weighted) > 0:
        weighted /= np.max(weighted)
    return weighted


def _estimate_hair_mask(
    matte: np.ndarray,
    frame_gray: np.ndarray,
    *,
    threshold: float,
    min_pixels: int,
    blur_radius: int,
) -> Optional[np.ndarray]:
    """Build a soft hair mask for weight-aware metrics."""

    mask = estimate_hairline_mask(
        matte,
        frame_gray,
        blur_radius=max(3, int(blur_radius) | 1),
    )
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if threshold > 0.0:
        mask = (mask - float(threshold)) / (1.0 - float(threshold) + 1e-6)
        mask = np.clip(mask, 0.0, 1.0)
    if not np.any(mask > 0.0):
        return None
    if min_pixels > 0 and float(mask.sum()) < float(min_pixels):
        return None
    return mask


def _estimate_boundary_band_mask(
    matte: np.ndarray,
    *,
    band_distance: int,
    min_pixels: int,
    blur_radius: int,
) -> Optional[np.ndarray]:
    """Approximate the alpha transition band so we can score halo stability."""

    if band_distance <= 0:
        return None
    matte_float = np.clip(matte.astype(np.float32), 0.0, 1.0)
    kernel_radius = max(1, int(band_distance))
    kernel_size = kernel_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    band = cv2.morphologyEx(matte_float, cv2.MORPH_GRADIENT, kernel)
    if blur_radius > 0:
        blur = max(1, int(blur_radius) | 1)
        band = cv2.GaussianBlur(band, (blur, blur), 0)
    band = np.clip(band, 0.0, 1.0)
    max_val = float(band.max())
    if max_val <= 0.0:
        return None
    band /= max_val + 1e-6
    if min_pixels > 0 and float(band.sum()) < float(min_pixels):
        return None
    return band.astype(np.float32)


def _load_subset_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive parsing
        raise ValueError(f"Subset manifest '{path}' is not valid JSON: {exc}") from exc
    if "destination" not in payload:
        raise ValueError(f"Subset manifest '{path}' is missing the 'destination' field.")
    return payload


def _resolve_manifest_destination(manifest_payload: dict, manifest_path: Path) -> Path:
    destination_raw = manifest_payload.get("destination")
    if not destination_raw:
        raise ValueError(f"Subset manifest '{manifest_path}' does not declare a destination path.")
    destination = Path(destination_raw)
    if destination.is_absolute():
        return destination
    manifest_candidate = (manifest_path.parent / destination).resolve()
    cwd_candidate = (Path.cwd() / destination).resolve()
    if manifest_candidate.exists() and manifest_candidate.is_dir():
        return manifest_candidate
    return cwd_candidate


def _verify_subset_manifest_cli(manifest_path: Path, dataset_root: Path, skip_hash: bool) -> str:
    if not VERIFY_SUBSET_MANIFEST_SCRIPT.exists():
        raise FileNotFoundError(
            f"Verification script not found at {VERIFY_SUBSET_MANIFEST_SCRIPT}; "
            "run scripts/verify_subset_manifest.py manually to debug."
        )
    cmd = [
        sys.executable,
        str(VERIFY_SUBSET_MANIFEST_SCRIPT),
        str(manifest_path),
        "--root",
        str(dataset_root),
    ]
    if skip_hash:
        cmd.append("--skip-hash")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Subset manifest verification failed:\n"
            f"{result.stdout.strip()}\n"
            f"Command: {' '.join(cmd)}"
    )
    return result.stdout.strip()


def _subset_manifest_fields_for_csv(info: dict[str, object] | None) -> dict[str, object]:
    defaults = {field: "" for field in SUBSET_MANIFEST_CSV_FIELDNAMES}
    if not info:
        return defaults
    fields = defaults.copy()
    mapping = {
        "path": "subset_manifest_path",
        "uid": "subset_manifest_uid",
        "destination": "subset_manifest_destination",
        "source": "subset_manifest_source",
        "entry_count": "subset_manifest_entry_count",
        "hash_files": "subset_manifest_hash_files",
        "hash_algorithm": "subset_manifest_hash_algorithm",
        "copy_mode": "subset_manifest_copy_mode",
        "max_sequences": "subset_manifest_max_sequences",
        "max_frames": "subset_manifest_max_frames",
        "shuffle_sequences": "subset_manifest_shuffle_sequences",
        "random_frames": "subset_manifest_random_frames",
        "even_frames": "subset_manifest_even_frames",
        "seed": "subset_manifest_seed",
        "verified": "subset_manifest_verified",
        "verified_at": "subset_manifest_verified_at",
        "verification_skip_hash": "subset_manifest_verification_skip_hash",
        "image_dir": "subset_manifest_image_dir",
        "alpha_dir": "subset_manifest_alpha_dir",
        "created_at": "subset_manifest_created_at",
        "command": "subset_manifest_command",
        "tool": "subset_manifest_tool",
        "hostname": "subset_manifest_hostname",
        "user": "subset_manifest_user",
        "python_version": "subset_manifest_python_version",
        "platform": "subset_manifest_platform",
        "git_commit": "subset_manifest_git_commit",
        "git_branch": "subset_manifest_git_branch",
        "git_describe": "subset_manifest_git_describe",
        "git_dirty": "subset_manifest_git_dirty",
        "git_root": "subset_manifest_git_root",
    }
    for source_key, csv_key in mapping.items():
        value = info.get(source_key)
        fields[csv_key] = value if value is not None else ""
    extensions = info.get("extensions")
    if isinstance(extensions, (list, tuple, set)):
        fields["subset_manifest_extensions"] = ",".join(str(ext) for ext in extensions)
    elif extensions is not None:
        fields["subset_manifest_extensions"] = str(extensions)
    return fields

def evaluate_sequence(
    sequence: VideoSequence,
    model_session,
    *,
    max_frames: int | None,
    min_frames: int,
    ema_decay: float,
    edge_attention_enabled: bool = TemporalStabilizer.enable_edge_attention,
    edge_attention_autogain: bool = TemporalStabilizer.enable_edge_attention_autogain,
    edge_attention_base_alpha: float = TemporalStabilizer.edge_attention_base_alpha,
    edge_attention_mix: float = TemporalStabilizer.edge_attention_mix,
    edge_attention_gain_range: float = TemporalStabilizer.edge_attention_gain_range,
    flow_cache_dir: Path | None = None,
    flow_cache_namespace: str | None = None,
    hair_metrics: bool = False,
    hair_mask_mode: str = "flow_union",
    hair_mask_threshold: float = 0.25,
    hair_mask_min_pixels: int = 96,
    hair_mask_blur: int = 7,
    band_metrics: bool = False,
    band_mask_mode: str = "flow_union",
    band_distance_pixels: int = 6,
    band_mask_min_pixels: int = 128,
    band_mask_blur: int = 5,
) -> tuple[list[dict], dict, int]:
    frames = list(sequence.iter_frames())
    if max_frames:
        frames = frames[:max_frames]
    num_frames = len(frames)
    if num_frames < min_frames:
        return [], {}, num_frames

    print(f"Processing sequence '{sequence.name}' with {num_frames} frames...")

    seq_results = {
        "per_frame": {
            "fcd": [],
            "hfte": [],
            "eoj": [],
            "edge_fcd": [],
            "edge_hfte": [],
            "occl_fcd": [],
            "occl_hfte": [],
            "phase": [],
            "occl_phase": [],
            "occl_eoj": [],
            "edge_attention_gain": [],
        },
        "ema": {
            "fcd": [],
            "hfte": [],
            "eoj": [],
            "edge_fcd": [],
            "edge_hfte": [],
            "occl_fcd": [],
            "occl_hfte": [],
            "phase": [],
            "occl_phase": [],
            "occl_eoj": [],
            "edge_attention_gain": [],
        },
        "ectss": {
            "fcd": [],
            "hfte": [],
            "eoj": [],
            "edge_fcd": [],
            "edge_hfte": [],
            "occl_fcd": [],
            "occl_hfte": [],
            "phase": [],
            "occl_phase": [],
            "occl_eoj": [],
            "edge_attention_gain": [],
        },
    }
    if hair_metrics:
        for metrics in seq_results.values():
            metrics["hair_fcd"] = []
            metrics["hair_hfte"] = []
            metrics["hair_phase"] = []
            metrics["hair_eoj"] = []
    if band_metrics:
        for metrics in seq_results.values():
            metrics["band_fcd"] = []
            metrics["band_hfte"] = []
            metrics["band_phase"] = []
            metrics["band_eoj"] = []

    stabilizer = TemporalStabilizer(
        enable_edge_attention=edge_attention_enabled,
        enable_edge_attention_autogain=edge_attention_autogain,
        edge_attention_base_alpha=edge_attention_base_alpha,
        edge_attention_mix=edge_attention_mix,
        edge_attention_gain_range=edge_attention_gain_range,
    )
    ema_state = None
    prev_perframe = None
    prev_ema = None
    prev_ectss = None
    prev_gray = None
    prev_hair_mask: Optional[np.ndarray] = None
    prev_band_mask: Optional[np.ndarray] = None

    for idx, sample in enumerate(tqdm(frames, desc=f"{sequence.name}", leave=False)):
        matte = model_session.predict(sample.image).astype(np.float32)
        gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)

        pred_perframe = matte.copy()

        if ema_state is None:
            ema_state = matte.copy()
        else:
            ema_state = ema_decay * ema_state + (1.0 - ema_decay) * matte
        pred_ema = ema_state.copy()

        pred_ectss = stabilizer.stabilize(sample.image, matte)
        seq_results["ectss"]["edge_attention_gain"].append(
            float(
                getattr(
                    stabilizer.state,
                    "last_edge_attention_gain_applied",
                    float("nan"),
                )
            )
        )

        curr_hair_mask = None
        if hair_metrics:
            curr_hair_mask = _estimate_hair_mask(
                pred_perframe,
                gray,
                threshold=hair_mask_threshold,
                min_pixels=hair_mask_min_pixels,
                blur_radius=hair_mask_blur,
            )
        curr_band_mask = None
        if band_metrics:
            curr_band_mask = _estimate_boundary_band_mask(
                pred_perframe,
                band_distance=band_distance_pixels,
                min_pixels=band_mask_min_pixels,
                blur_radius=band_mask_blur,
            )

        if idx > 0 and prev_gray is not None:
            flow = _load_or_compute_cached_flow(
                prev_gray,
                gray,
                flow_cache_dir,
                sequence.name,
                idx - 1,
                idx,
                cache_namespace=flow_cache_namespace,
            )
            backward_flow = _load_or_compute_cached_flow(
                gray,
                prev_gray,
                flow_cache_dir,
                sequence.name,
                idx,
                idx - 1,
                cache_namespace=flow_cache_namespace,
            )
            occlusion_weight = flow_occlusion_weight_map(flow, backward_flow)
            hair_weight = None
            if hair_metrics:
                hair_weight = _combine_hair_masks(
                    mode=hair_mask_mode,
                    current_mask=curr_hair_mask,
                    previous_mask=prev_hair_mask,
                    flow_forward=flow,
                )
                if hair_weight is not None:
                    hair_weight = np.clip(hair_weight.astype(np.float32), 0.0, 1.0)
                    if hair_mask_blur > 0:
                        blur = max(1, int(hair_mask_blur) | 1)
                        hair_weight = cv2.GaussianBlur(hair_weight, (blur, blur), 0)
                    hair_weight = _apply_occlusion_weight(hair_weight, occlusion_weight)
                    if hair_mask_min_pixels > 0 and float(hair_weight.sum()) < float(
                        hair_mask_min_pixels
                    ):
                        hair_weight = None
            band_weight = None
            if band_metrics:
                band_weight = _combine_weight_maps(
                    mode=band_mask_mode,
                    current_mask=curr_band_mask,
                    previous_mask=prev_band_mask,
                    flow_forward=flow,
                )
                if band_weight is not None:
                    band_weight = np.clip(band_weight.astype(np.float32), 0.0, 1.0)
                    if band_mask_blur > 0:
                        blur = max(1, int(band_mask_blur) | 1)
                        band_weight = cv2.GaussianBlur(band_weight, (blur, blur), 0)
                    band_weight = _apply_occlusion_weight(band_weight, occlusion_weight)
                    if band_mask_min_pixels > 0 and float(band_weight.sum()) < float(
                        band_mask_min_pixels
                    ):
                        band_weight = None

            for method_name, prev_pred, curr_pred in [
                ("per_frame", prev_perframe, pred_perframe),
                ("ema", prev_ema, pred_ema),
                ("ectss", prev_ectss, pred_ectss),
            ]:
                fcd = flow_compensated_delta(prev_pred, curr_pred, flow)
                hfte = high_frequency_temporal_energy(prev_pred, curr_pred, flow)
                seq_results[method_name]["fcd"].append(fcd)
                seq_results[method_name]["hfte"].append(hfte)
                eoj = edge_orientation_jitter(
                    prev_pred,
                    curr_pred,
                    flow_forward=flow,
                )
                seq_results[method_name]["eoj"].append(eoj)
                edge_fcd = edge_weighted_flow_delta(prev_pred, curr_pred, flow)
                seq_results[method_name]["edge_fcd"].append(edge_fcd)
                edge_hfte = edge_weighted_high_frequency_temporal_energy(prev_pred, curr_pred, flow)
                seq_results[method_name]["edge_hfte"].append(edge_hfte)
                occl_fcd = flow_compensated_delta(
                    prev_pred,
                    curr_pred,
                    flow,
                    weight=occlusion_weight,
                )
                seq_results[method_name]["occl_fcd"].append(occl_fcd)
                occl_hfte = high_frequency_temporal_energy(
                    prev_pred,
                    curr_pred,
                    flow,
                    weight=occlusion_weight,
                )
                seq_results[method_name]["occl_hfte"].append(occl_hfte)
                occl_eoj = edge_orientation_jitter(
                    prev_pred,
                    curr_pred,
                    flow_forward=flow,
                    weight=occlusion_weight,
                )
                seq_results[method_name]["occl_eoj"].append(occl_eoj)
                phase_energy = phase_residual_energy(
                    prev_pred,
                    curr_pred,
                    flow_forward=flow,
                )
                seq_results[method_name]["phase"].append(phase_energy)
                occl_phase_energy = phase_residual_energy(
                    prev_pred,
                    curr_pred,
                    flow_forward=flow,
                    weight=occlusion_weight,
                )
                seq_results[method_name]["occl_phase"].append(occl_phase_energy)
                if hair_metrics and hair_weight is not None:
                    hair_fcd = flow_compensated_delta(
                        prev_pred,
                        curr_pred,
                        flow,
                        weight=hair_weight,
                    )
                    hair_hfte = high_frequency_temporal_energy(
                        prev_pred,
                        curr_pred,
                        flow,
                        weight=hair_weight,
                    )
                    hair_eoj = edge_orientation_jitter(
                        prev_pred,
                        curr_pred,
                        flow_forward=flow,
                        weight=hair_weight,
                    )
                    seq_results[method_name]["hair_fcd"].append(hair_fcd)
                    seq_results[method_name]["hair_hfte"].append(hair_hfte)
                    seq_results[method_name]["hair_eoj"].append(hair_eoj)
                    hair_mask_bool = hair_weight > 0.1
                    hair_phase = phase_residual_energy(
                        prev_pred,
                        curr_pred,
                        flow_forward=flow,
                        hair_mask=hair_mask_bool,
                    )
                    seq_results[method_name]["hair_phase"].append(hair_phase)
                if band_metrics and band_weight is not None:
                    band_fcd = flow_compensated_delta(
                        prev_pred,
                        curr_pred,
                        flow,
                        weight=band_weight,
                    )
                    band_hfte = high_frequency_temporal_energy(
                        prev_pred,
                        curr_pred,
                        flow,
                        weight=band_weight,
                    )
                    band_eoj = edge_orientation_jitter(
                        prev_pred,
                        curr_pred,
                        flow_forward=flow,
                        weight=band_weight,
                    )
                    seq_results[method_name]["band_fcd"].append(band_fcd)
                    seq_results[method_name]["band_hfte"].append(band_hfte)
                    seq_results[method_name]["band_eoj"].append(band_eoj)
                    band_phase = phase_residual_energy(
                        prev_pred,
                        curr_pred,
                        flow_forward=flow,
                        weight=band_weight,
                    )
                    seq_results[method_name]["band_phase"].append(band_phase)

        prev_perframe = pred_perframe
        prev_ema = pred_ema
        prev_ectss = pred_ectss
        prev_gray = gray
        if hair_metrics:
            prev_hair_mask = curr_hair_mask.copy() if curr_hair_mask is not None else None
        if band_metrics:
            prev_band_mask = curr_band_mask.copy() if curr_band_mask is not None else None

        del matte, pred_perframe, pred_ema, pred_ectss
        if idx % 10 == 0:
            gc.collect()

    seq_stats: list[dict] = []
    per_frame_tail_reference = {
        "FCD_p95": _compute_percentile(seq_results["per_frame"]["fcd"], 95.0),
        "HFTE_p95": _compute_percentile(seq_results["per_frame"]["hfte"], 95.0),
        "EOJ_p95": _compute_percentile(seq_results["per_frame"]["eoj"], 95.0),
        "EdgeFCD_p95": _compute_percentile(seq_results["per_frame"]["edge_fcd"], 95.0),
        "EdgeHFTE_p95": _compute_percentile(seq_results["per_frame"]["edge_hfte"], 95.0),
        "OcclFCD_p95": _compute_percentile(seq_results["per_frame"]["occl_fcd"], 95.0),
        "OcclHFTE_p95": _compute_percentile(seq_results["per_frame"]["occl_hfte"], 95.0),
        "OcclEOJ_p95": _compute_percentile(seq_results["per_frame"]["occl_eoj"], 95.0),
        "Phase_p95": _compute_percentile(seq_results["per_frame"]["phase"], 95.0),
        "OcclPhase_p95": _compute_percentile(seq_results["per_frame"]["occl_phase"], 95.0),
    }
    if hair_metrics:
        per_frame_tail_reference.update(
            {
                "HairFCD_p95": _compute_percentile(
                    seq_results["per_frame"].get("hair_fcd", []),
                    95.0,
                ),
                "HairHFTE_p95": _compute_percentile(
                    seq_results["per_frame"].get("hair_hfte", []),
                    95.0,
                ),
                "HairEOJ_p95": _compute_percentile(
                    seq_results["per_frame"].get("hair_eoj", []),
                    95.0,
                ),
                "HairPhase_p95": _compute_percentile(
                    seq_results["per_frame"].get("hair_phase", []),
                    95.0,
                ),
            }
        )
    if band_metrics:
        per_frame_tail_reference.update(
            {
                "BandFCD_p95": _compute_percentile(
                    seq_results["per_frame"].get("band_fcd", []),
                    95.0,
                ),
                "BandHFTE_p95": _compute_percentile(
                    seq_results["per_frame"].get("band_hfte", []),
                    95.0,
                ),
                "BandEOJ_p95": _compute_percentile(
                    seq_results["per_frame"].get("band_eoj", []),
                    95.0,
                ),
                "BandPhase_p95": _compute_percentile(
                    seq_results["per_frame"].get("band_phase", []),
                    95.0,
                ),
            }
        )
    for method_name in ["per_frame", "ema", "ectss"]:
        fcd_vals = seq_results[method_name]["fcd"]
        hfte_vals = seq_results[method_name]["hfte"]
        eoj_vals = seq_results[method_name]["eoj"]
        edge_vals = seq_results[method_name]["edge_fcd"]
        edge_hfte_vals = seq_results[method_name]["edge_hfte"]
        occl_fcd_vals = seq_results[method_name]["occl_fcd"]
        occl_hfte_vals = seq_results[method_name]["occl_hfte"]
        occl_eoj_vals = seq_results[method_name]["occl_eoj"]
        phase_vals = seq_results[method_name]["phase"]
        occl_phase_vals = seq_results[method_name]["occl_phase"]
        hair_vals = seq_results[method_name].get("hair_fcd", [])
        hair_hfte_vals = seq_results[method_name].get("hair_hfte", [])
        hair_phase_vals = seq_results[method_name].get("hair_phase", [])
        hair_eoj_vals = seq_results[method_name].get("hair_eoj", [])
        band_vals = seq_results[method_name].get("band_fcd", [])
        band_hfte_vals = seq_results[method_name].get("band_hfte", [])
        band_phase_vals = seq_results[method_name].get("band_phase", [])
        band_eoj_vals = seq_results[method_name].get("band_eoj", [])
        edge_attn_gain_vals = seq_results[method_name].get("edge_attention_gain", [])

        fcd_mean = np.mean(fcd_vals) if fcd_vals else float("nan")
        fcd_std = np.std(fcd_vals) if fcd_vals else float("nan")
        fcd_p95 = _compute_percentile(fcd_vals, 95.0)
        fcd_burst_ratio = _compute_burst_ratio(fcd_p95, fcd_mean)
        hfte_mean = np.mean(hfte_vals) if hfte_vals else float("nan")
        hfte_std = np.std(hfte_vals) if hfte_vals else float("nan")
        hfte_p95 = _compute_percentile(hfte_vals, 95.0)
        hfte_burst_ratio = _compute_burst_ratio(hfte_p95, hfte_mean)
        eoj_mean = np.mean(eoj_vals) if eoj_vals else float("nan")
        eoj_std = np.std(eoj_vals) if eoj_vals else float("nan")
        eoj_p95 = _compute_percentile(eoj_vals, 95.0)
        eoj_burst_ratio = _compute_burst_ratio(eoj_p95, eoj_mean)
        edge_mean = np.mean(edge_vals) if edge_vals else float("nan")
        edge_std = np.std(edge_vals) if edge_vals else float("nan")
        edge_p95 = _compute_percentile(edge_vals, 95.0)
        edge_burst_ratio = _compute_burst_ratio(edge_p95, edge_mean)
        edge_hfte_mean = np.mean(edge_hfte_vals) if edge_hfte_vals else float("nan")
        edge_hfte_std = np.std(edge_hfte_vals) if edge_hfte_vals else float("nan")
        edge_hfte_p95 = _compute_percentile(edge_hfte_vals, 95.0)
        edge_hfte_burst_ratio = _compute_burst_ratio(edge_hfte_p95, edge_hfte_mean)
        occl_fcd_mean = np.mean(occl_fcd_vals) if occl_fcd_vals else float("nan")
        occl_fcd_std = np.std(occl_fcd_vals) if occl_fcd_vals else float("nan")
        occl_fcd_p95 = _compute_percentile(occl_fcd_vals, 95.0)
        occl_fcd_burst_ratio = _compute_burst_ratio(occl_fcd_p95, occl_fcd_mean)
        occl_hfte_mean = np.mean(occl_hfte_vals) if occl_hfte_vals else float("nan")
        occl_hfte_std = np.std(occl_hfte_vals) if occl_hfte_vals else float("nan")
        occl_hfte_p95 = _compute_percentile(occl_hfte_vals, 95.0)
        occl_hfte_burst_ratio = _compute_burst_ratio(occl_hfte_p95, occl_hfte_mean)
        occl_eoj_mean = np.mean(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_std = np.std(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_p95 = _compute_percentile(occl_eoj_vals, 95.0)
        occl_eoj_burst_ratio = _compute_burst_ratio(occl_eoj_p95, occl_eoj_mean)
        occl_eoj_mean = np.mean(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_std = np.std(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_p95 = _compute_percentile(occl_eoj_vals, 95.0)
        occl_eoj_burst_ratio = _compute_burst_ratio(occl_eoj_p95, occl_eoj_mean)
        phase_mean = np.mean(phase_vals) if phase_vals else float("nan")
        phase_std = np.std(phase_vals) if phase_vals else float("nan")
        phase_p95 = _compute_percentile(phase_vals, 95.0)
        phase_burst_ratio = _compute_burst_ratio(phase_p95, phase_mean)
        occl_phase_mean = np.mean(occl_phase_vals) if occl_phase_vals else float("nan")
        occl_phase_std = np.std(occl_phase_vals) if occl_phase_vals else float("nan")
        occl_phase_p95 = _compute_percentile(occl_phase_vals, 95.0)
        occl_phase_burst_ratio = _compute_burst_ratio(occl_phase_p95, occl_phase_mean)
        if hair_metrics:
            hair_mean = np.mean(hair_vals) if hair_vals else float("nan")
            hair_std = np.std(hair_vals) if hair_vals else float("nan")
            hair_p95 = _compute_percentile(hair_vals, 95.0)
            hair_burst_ratio = _compute_burst_ratio(hair_p95, hair_mean)
            hair_hfte_mean = np.mean(hair_hfte_vals) if hair_hfte_vals else float("nan")
            hair_hfte_std = np.std(hair_hfte_vals) if hair_hfte_vals else float("nan")
            hair_hfte_p95 = _compute_percentile(hair_hfte_vals, 95.0)
            hair_hfte_burst_ratio = _compute_burst_ratio(hair_hfte_p95, hair_hfte_mean)
            hair_eoj_mean = np.mean(hair_eoj_vals) if hair_eoj_vals else float("nan")
            hair_eoj_std = np.std(hair_eoj_vals) if hair_eoj_vals else float("nan")
            hair_eoj_p95 = _compute_percentile(hair_eoj_vals, 95.0)
            hair_eoj_burst_ratio = _compute_burst_ratio(hair_eoj_p95, hair_eoj_mean)
            hair_phase_mean = np.mean(hair_phase_vals) if hair_phase_vals else float("nan")
            hair_phase_std = np.std(hair_phase_vals) if hair_phase_vals else float("nan")
            hair_phase_p95 = _compute_percentile(hair_phase_vals, 95.0)
            hair_phase_burst_ratio = _compute_burst_ratio(hair_phase_p95, hair_phase_mean)
        else:
            hair_mean = float("nan")
            hair_std = float("nan")
            hair_p95 = float("nan")
            hair_burst_ratio = float("nan")
            hair_hfte_mean = float("nan")
            hair_hfte_std = float("nan")
            hair_hfte_p95 = float("nan")
            hair_hfte_burst_ratio = float("nan")
            hair_eoj_mean = float("nan")
            hair_eoj_std = float("nan")
            hair_eoj_p95 = float("nan")
            hair_eoj_burst_ratio = float("nan")
            hair_phase_mean = float("nan")
            hair_phase_std = float("nan")
            hair_phase_p95 = float("nan")
            hair_phase_burst_ratio = float("nan")
        if band_metrics:
            band_mean = np.mean(band_vals) if band_vals else float("nan")
            band_std = np.std(band_vals) if band_vals else float("nan")
            band_p95 = _compute_percentile(band_vals, 95.0)
            band_burst_ratio = _compute_burst_ratio(band_p95, band_mean)
            band_hfte_mean = np.mean(band_hfte_vals) if band_hfte_vals else float("nan")
            band_hfte_std = np.std(band_hfte_vals) if band_hfte_vals else float("nan")
            band_hfte_p95 = _compute_percentile(band_hfte_vals, 95.0)
            band_hfte_burst_ratio = _compute_burst_ratio(band_hfte_p95, band_hfte_mean)
            band_eoj_mean = np.mean(band_eoj_vals) if band_eoj_vals else float("nan")
            band_eoj_std = np.std(band_eoj_vals) if band_eoj_vals else float("nan")
            band_eoj_p95 = _compute_percentile(band_eoj_vals, 95.0)
            band_eoj_burst_ratio = _compute_burst_ratio(band_eoj_p95, band_eoj_mean)
            band_phase_mean = np.mean(band_phase_vals) if band_phase_vals else float("nan")
            band_phase_std = np.std(band_phase_vals) if band_phase_vals else float("nan")
            band_phase_p95 = _compute_percentile(band_phase_vals, 95.0)
            band_phase_burst_ratio = _compute_burst_ratio(band_phase_p95, band_phase_mean)
        else:
            band_mean = float("nan")
            band_std = float("nan")
            band_p95 = float("nan")
            band_burst_ratio = float("nan")
            band_hfte_mean = float("nan")
            band_hfte_std = float("nan")
            band_hfte_p95 = float("nan")
            band_hfte_burst_ratio = float("nan")
            band_eoj_mean = float("nan")
            band_eoj_std = float("nan")
            band_eoj_p95 = float("nan")
            band_eoj_burst_ratio = float("nan")
            band_phase_mean = float("nan")
            band_phase_std = float("nan")
            band_phase_p95 = float("nan")
            band_phase_burst_ratio = float("nan")
        if method_name == "per_frame":
            tail_gain_fcd = 0.0
            tail_gain_hfte = 0.0
            tail_gain_edge_fcd = 0.0
            tail_gain_edge_hfte = 0.0
            tail_gain_occl_fcd = 0.0
            tail_gain_occl_hfte = 0.0
            tail_gain_eoj = 0.0
            tail_gain_occl_eoj = 0.0
            tail_gain_phase = 0.0
            tail_gain_occl_phase = 0.0
            tail_gain_hair_fcd = 0.0 if hair_metrics else float("nan")
            tail_gain_hair_hfte = 0.0 if hair_metrics else float("nan")
            tail_gain_hair_eoj = 0.0 if hair_metrics else float("nan")
            tail_gain_hair_phase = 0.0 if hair_metrics else float("nan")
            tail_gain_band_fcd = 0.0 if band_metrics else float("nan")
            tail_gain_band_hfte = 0.0 if band_metrics else float("nan")
            tail_gain_band_eoj = 0.0 if band_metrics else float("nan")
            tail_gain_band_phase = 0.0 if band_metrics else float("nan")
        else:
            tail_gain_fcd = _compute_tail_gain_percent(
                per_frame_tail_reference["FCD_p95"],
                fcd_p95,
            )
            tail_gain_hfte = _compute_tail_gain_percent(
                per_frame_tail_reference["HFTE_p95"],
                hfte_p95,
            )
            tail_gain_eoj = _compute_tail_gain_percent(
                per_frame_tail_reference["EOJ_p95"],
                eoj_p95,
            )
            tail_gain_edge_fcd = _compute_tail_gain_percent(
                per_frame_tail_reference["EdgeFCD_p95"],
                edge_p95,
            )
            tail_gain_edge_hfte = _compute_tail_gain_percent(
                per_frame_tail_reference["EdgeHFTE_p95"],
                edge_hfte_p95,
            )
            tail_gain_occl_fcd = _compute_tail_gain_percent(
                per_frame_tail_reference["OcclFCD_p95"],
                occl_fcd_p95,
            )
            tail_gain_occl_hfte = _compute_tail_gain_percent(
                per_frame_tail_reference["OcclHFTE_p95"],
                occl_hfte_p95,
            )
            tail_gain_occl_eoj = _compute_tail_gain_percent(
                per_frame_tail_reference["OcclEOJ_p95"],
                occl_eoj_p95,
            )
            tail_gain_phase = _compute_tail_gain_percent(
                per_frame_tail_reference["Phase_p95"],
                phase_p95,
            )
            tail_gain_occl_phase = _compute_tail_gain_percent(
                per_frame_tail_reference["OcclPhase_p95"],
                occl_phase_p95,
            )
            if hair_metrics:
                tail_gain_hair_fcd = _compute_tail_gain_percent(
                    per_frame_tail_reference["HairFCD_p95"],
                    hair_p95,
                )
                tail_gain_hair_hfte = _compute_tail_gain_percent(
                    per_frame_tail_reference["HairHFTE_p95"],
                    hair_hfte_p95,
                )
                tail_gain_hair_eoj = _compute_tail_gain_percent(
                    per_frame_tail_reference["HairEOJ_p95"],
                    hair_eoj_p95,
                )
                tail_gain_hair_phase = _compute_tail_gain_percent(
                    per_frame_tail_reference["HairPhase_p95"],
                    hair_phase_p95,
                )
            else:
                tail_gain_hair_fcd = float("nan")
                tail_gain_hair_hfte = float("nan")
                tail_gain_hair_eoj = float("nan")
                tail_gain_hair_phase = float("nan")
            if band_metrics:
                tail_gain_band_fcd = _compute_tail_gain_percent(
                    per_frame_tail_reference["BandFCD_p95"],
                    band_p95,
                )
                tail_gain_band_hfte = _compute_tail_gain_percent(
                    per_frame_tail_reference["BandHFTE_p95"],
                    band_hfte_p95,
                )
                tail_gain_band_eoj = _compute_tail_gain_percent(
                    per_frame_tail_reference["BandEOJ_p95"],
                    band_eoj_p95,
                )
                tail_gain_band_phase = _compute_tail_gain_percent(
                    per_frame_tail_reference["BandPhase_p95"],
                    band_phase_p95,
                )
            else:
                tail_gain_band_fcd = float("nan")
                tail_gain_band_hfte = float("nan")
                tail_gain_band_eoj = float("nan")
                tail_gain_band_phase = float("nan")

        edge_consistency_gain = _mean_of_finite(
            [
                tail_gain_edge_fcd,
                tail_gain_edge_hfte,
                tail_gain_occl_fcd,
                tail_gain_occl_hfte,
            ]
        )
        if edge_attn_gain_vals:
            edge_attn_gain_arr = np.asarray(edge_attn_gain_vals, dtype=np.float32)
            edge_attn_gain_mean = float(np.mean(edge_attn_gain_arr))
            edge_attn_gain_std = float(np.std(edge_attn_gain_arr))
            edge_attn_gain_min = float(np.min(edge_attn_gain_arr))
            edge_attn_gain_max = float(np.max(edge_attn_gain_arr))
            edge_attn_gain_last = float(edge_attn_gain_arr[-1])
            edge_attn_gain_abs_dev = np.abs(edge_attn_gain_arr - 1.0)
            edge_attn_gain_dev_mean = float(np.mean(edge_attn_gain_abs_dev))
            edge_attn_gain_dev_p95 = _compute_percentile(
                edge_attn_gain_abs_dev.tolist(),
                95.0,
            )
            edge_attn_gain_active_rate = float(
                np.mean(edge_attn_gain_abs_dev >= EDGE_ATTENTION_GAIN_ACTIVE_DELTA)
            )
        else:
            edge_attn_gain_mean = float("nan")
            edge_attn_gain_std = float("nan")
            edge_attn_gain_min = float("nan")
            edge_attn_gain_max = float("nan")
            edge_attn_gain_last = float("nan")
            edge_attn_gain_dev_mean = float("nan")
            edge_attn_gain_dev_p95 = float("nan")
            edge_attn_gain_active_rate = float("nan")

        label = _format_method_label(method_name, ema_decay)
        seq_stats.append(
            {
                "sequence": sequence.name,
                "method": method_name,
                "method_label": label,
                "FCD_mean": fcd_mean,
                "FCD_std": fcd_std,
                "FCD_p95": fcd_p95,
                "FCD_burst_ratio": fcd_burst_ratio,
                "HFTE_mean": hfte_mean,
                "HFTE_std": hfte_std,
                "HFTE_p95": hfte_p95,
                "HFTE_burst_ratio": hfte_burst_ratio,
                "EOJ_mean": eoj_mean,
                "EOJ_std": eoj_std,
                "EOJ_p95": eoj_p95,
                "EOJ_burst_ratio": eoj_burst_ratio,
                "Phase_mean": phase_mean,
                "Phase_std": phase_std,
                "Phase_p95": phase_p95,
                "Phase_burst_ratio": phase_burst_ratio,
                "EdgeFCD_mean": edge_mean,
                "EdgeFCD_std": edge_std,
                "EdgeFCD_p95": edge_p95,
                "EdgeFCD_burst_ratio": edge_burst_ratio,
                "EdgeHFTE_mean": edge_hfte_mean,
                "EdgeHFTE_std": edge_hfte_std,
                "EdgeHFTE_p95": edge_hfte_p95,
                "EdgeHFTE_burst_ratio": edge_hfte_burst_ratio,
                "OcclFCD_mean": occl_fcd_mean,
                "OcclFCD_std": occl_fcd_std,
                "OcclFCD_p95": occl_fcd_p95,
                "OcclFCD_burst_ratio": occl_fcd_burst_ratio,
                "OcclHFTE_mean": occl_hfte_mean,
                "OcclHFTE_std": occl_hfte_std,
                "OcclHFTE_p95": occl_hfte_p95,
                "OcclHFTE_burst_ratio": occl_hfte_burst_ratio,
                "OcclEOJ_mean": occl_eoj_mean,
                "OcclEOJ_std": occl_eoj_std,
                "OcclEOJ_p95": occl_eoj_p95,
                "OcclEOJ_burst_ratio": occl_eoj_burst_ratio,
                "OcclPhase_mean": occl_phase_mean,
                "OcclPhase_std": occl_phase_std,
                "OcclPhase_p95": occl_phase_p95,
                "OcclPhase_burst_ratio": occl_phase_burst_ratio,
                "HairFCD_mean": hair_mean,
                "HairFCD_std": hair_std,
                "HairFCD_p95": hair_p95,
                "HairFCD_burst_ratio": hair_burst_ratio,
                "HairHFTE_mean": hair_hfte_mean,
                "HairHFTE_std": hair_hfte_std,
                "HairHFTE_p95": hair_hfte_p95,
                "HairHFTE_burst_ratio": hair_hfte_burst_ratio,
                "HairEOJ_mean": hair_eoj_mean,
                "HairEOJ_std": hair_eoj_std,
                "HairEOJ_p95": hair_eoj_p95,
                "HairEOJ_burst_ratio": hair_eoj_burst_ratio,
                "HairPhase_mean": hair_phase_mean,
                "HairPhase_std": hair_phase_std,
                "HairPhase_p95": hair_phase_p95,
                "HairPhase_burst_ratio": hair_phase_burst_ratio,
                "BandFCD_mean": band_mean,
                "BandFCD_std": band_std,
                "BandFCD_p95": band_p95,
                "BandFCD_burst_ratio": band_burst_ratio,
                "BandHFTE_mean": band_hfte_mean,
                "BandHFTE_std": band_hfte_std,
                "BandHFTE_p95": band_hfte_p95,
                "BandHFTE_burst_ratio": band_hfte_burst_ratio,
                "BandEOJ_mean": band_eoj_mean,
                "BandEOJ_std": band_eoj_std,
                "BandEOJ_p95": band_eoj_p95,
                "BandEOJ_burst_ratio": band_eoj_burst_ratio,
                "BandPhase_mean": band_phase_mean,
                "BandPhase_std": band_phase_std,
                "BandPhase_p95": band_phase_p95,
                "BandPhase_burst_ratio": band_phase_burst_ratio,
                "EdgeAttnGain_mean": edge_attn_gain_mean,
                "EdgeAttnGain_std": edge_attn_gain_std,
                "EdgeAttnGain_min": edge_attn_gain_min,
                "EdgeAttnGain_max": edge_attn_gain_max,
                "EdgeAttnGain_last": edge_attn_gain_last,
                "EdgeAttnGain_dev_mean": edge_attn_gain_dev_mean,
                "EdgeAttnGain_dev_p95": edge_attn_gain_dev_p95,
                "EdgeAttnGain_active_rate": edge_attn_gain_active_rate,
                "TailGain_FCD_percent": tail_gain_fcd,
                "TailGain_HFTE_percent": tail_gain_hfte,
                "TailGain_EOJ_percent": tail_gain_eoj,
                "TailGain_Phase_percent": tail_gain_phase,
                "TailGain_EdgeFCD_percent": tail_gain_edge_fcd,
                "TailGain_EdgeHFTE_percent": tail_gain_edge_hfte,
                "TailGain_OcclFCD_percent": tail_gain_occl_fcd,
                "TailGain_OcclHFTE_percent": tail_gain_occl_hfte,
                "TailGain_OcclEOJ_percent": tail_gain_occl_eoj,
                "TailGain_OcclPhase_percent": tail_gain_occl_phase,
                "TailGain_HairFCD_percent": tail_gain_hair_fcd,
                "TailGain_HairHFTE_percent": tail_gain_hair_hfte,
                "TailGain_HairEOJ_percent": tail_gain_hair_eoj,
                "TailGain_HairPhase_percent": tail_gain_hair_phase,
                "TailGain_BandFCD_percent": tail_gain_band_fcd,
                "TailGain_BandHFTE_percent": tail_gain_band_hfte,
                "TailGain_BandEOJ_percent": tail_gain_band_eoj,
                "TailGain_BandPhase_percent": tail_gain_band_phase,
                "EdgeConsistencyGain_percent": edge_consistency_gain,
                "frames": num_frames,
                "deltas": len(fcd_vals),
                "frame_pairs": len(fcd_vals),
            }
        )

        print(f"{label:12s} ({sequence.name}):")
        print(f"  FCD:  {fcd_mean:.6f} ± {fcd_std:.6f}")
        print(f"  HFTE: {hfte_mean:.6f} ± {hfte_std:.6f}")
        print(f"  EOJ:  {eoj_mean:.6f} ± {eoj_std:.6f}")
        print(f"  Phase: {phase_mean:.6f} ± {phase_std:.6f}")
        print(f"  EdgeFCD:  {edge_mean:.6f} ± {edge_std:.6f}")
        print(f"  EdgeHFTE: {edge_hfte_mean:.6f} ± {edge_hfte_std:.6f}")
        print(f"  OcclFCD:  {occl_fcd_mean:.6f} ± {occl_fcd_std:.6f}")
        print(f"  OcclHFTE: {occl_hfte_mean:.6f} ± {occl_hfte_std:.6f}")
        print(f"  OcclEOJ: {occl_eoj_mean:.6f} ± {occl_eoj_std:.6f}")
        print(f"  OcclPhase: {occl_phase_mean:.6f} ± {occl_phase_std:.6f}")
        if hair_metrics:
            print(f"  HairFCD:  {hair_mean:.6f} ± {hair_std:.6f}")
            print(f"  HairHFTE: {hair_hfte_mean:.6f} ± {hair_hfte_std:.6f}")
            print(f"  HairEOJ:  {hair_eoj_mean:.6f} ± {hair_eoj_std:.6f}")
            print(f"  HairPhase: {hair_phase_mean:.6f} ± {hair_phase_std:.6f}")
        if band_metrics:
            print(f"  BandFCD:  {band_mean:.6f} ± {band_std:.6f}")
            print(f"  BandHFTE: {band_hfte_mean:.6f} ± {band_hfte_std:.6f}")
            print(f"  BandEOJ:  {band_eoj_mean:.6f} ± {band_eoj_std:.6f}")
            print(f"  BandPhase: {band_phase_mean:.6f} ± {band_phase_std:.6f}")
        tail_line = (
            f"    Tail95 FCD/HFTE/EOJ/Phase: "
            f"{fcd_p95:.6f} / {hfte_p95:.6f} / {eoj_p95:.6f} / {phase_p95:.6f} "
            f"(burst {fcd_burst_ratio:.2f}x / {hfte_burst_ratio:.2f}x / "
            f"{eoj_burst_ratio:.2f}x / {phase_burst_ratio:.2f}x)"
        )
        print(tail_line)
        edge_tail_line = (
            f"    Tail95 EdgeFCD: {edge_p95:.6f} "
            f"(burst {edge_burst_ratio:.2f}x)"
        )
        print(edge_tail_line)
        edge_hfte_tail = (
            f"    Tail95 EdgeHFTE: {edge_hfte_p95:.6f} "
            f"(burst {edge_hfte_burst_ratio:.2f}x)"
        )
        print(edge_hfte_tail)
        occl_tail = (
            f"    Tail95 OcclFCD/OcclHFTE/OcclEOJ/OcclPhase: "
            f"{occl_fcd_p95:.6f} / {occl_hfte_p95:.6f} / {occl_eoj_p95:.6f} / {occl_phase_p95:.6f} "
            f"(burst {occl_fcd_burst_ratio:.2f}x / {occl_hfte_burst_ratio:.2f}x / "
            f"{occl_eoj_burst_ratio:.2f}x / {occl_phase_burst_ratio:.2f}x)"
        )
        print(occl_tail)
        if hair_metrics:
            hair_tail = (
                f"    Tail95 HairFCD/HairHFTE/HairEOJ/HairPhase: "
                f"{hair_p95:.6f} / {hair_hfte_p95:.6f} / {hair_eoj_p95:.6f} / {hair_phase_p95:.6f} "
                f"(burst {hair_burst_ratio:.2f}x / {hair_hfte_burst_ratio:.2f}x / "
                f"{hair_eoj_burst_ratio:.2f}x / {hair_phase_burst_ratio:.2f}x)"
            )
            print(hair_tail)
        if band_metrics:
            band_tail = (
                f"    Tail95 BandFCD/BandHFTE/BandEOJ/BandPhase: "
                f"{band_p95:.6f} / {band_hfte_p95:.6f} / {band_eoj_p95:.6f} / {band_phase_p95:.6f} "
                f"(burst {band_burst_ratio:.2f}x / {band_hfte_burst_ratio:.2f}x / "
                f"{band_eoj_burst_ratio:.2f}x / {band_phase_burst_ratio:.2f}x)"
            )
            print(band_tail)
        if method_name == "per_frame":
            print("    TailGain%: baseline reference")
        else:
            print(
                "    TailGain% (FCD/HFTE/EOJ/EdgeFCD/EdgeHFTE/"
                "OcclFCD/OcclHFTE/OcclEOJ"
                + ("/HairFCD/HairHFTE/HairEOJ" if hair_metrics else "")
                + ("/BandFCD/BandHFTE/BandEOJ" if band_metrics else "")
                + "/Phase/OcclPhase"
                + ("/HairPhase" if hair_metrics else "")
                + ("/BandPhase" if band_metrics else "")
                + "): "
                f"{tail_gain_fcd:+.2f} / "
                f"{tail_gain_hfte:+.2f} / "
                f"{tail_gain_eoj:+.2f} / "
                f"{tail_gain_edge_fcd:+.2f} / "
                f"{tail_gain_edge_hfte:+.2f} / "
                f"{tail_gain_occl_fcd:+.2f} / "
                f"{tail_gain_occl_hfte:+.2f} / "
                f"{tail_gain_occl_eoj:+.2f}"
                + (
                    f" / {tail_gain_hair_fcd:+.2f} / {tail_gain_hair_hfte:+.2f} / {tail_gain_hair_eoj:+.2f}"
                    if hair_metrics
                    else ""
                )
                + (
                    f" / {tail_gain_band_fcd:+.2f} / {tail_gain_band_hfte:+.2f} / {tail_gain_band_eoj:+.2f}"
                    if band_metrics
                    else ""
                )
                + f" / {tail_gain_phase:+.2f} / {tail_gain_occl_phase:+.2f}"
                + (f" / {tail_gain_hair_phase:+.2f}" if hair_metrics else "")
                + (f" / {tail_gain_band_phase:+.2f}" if band_metrics else "")
            )
        print(f"    EdgeConsistencyGain%: {edge_consistency_gain:+.2f}")
        print()

    return seq_stats, seq_results, num_frames


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EC-TSS temporal benchmark runner.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/benchmark_minimal"),
        help="Root directory containing per-sequence folders with frames (and optional alpha).",
    )
    parser.add_argument(
        "--subset-manifest",
        type=Path,
        help=(
            "Path to a create_subset_dataset manifest describing --dataset. "
            "Recorded in all outputs and verified before benchmarking."
        ),
    )
    parser.add_argument(
        "--subset-manifest-skip-hash",
        action="store_true",
        help="Skip hash recomputation when verifying --subset-manifest (existence checks still run).",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        nargs="*",
        help="Optional sequence names to benchmark (defaults to every sequence discovered).",
    )
    parser.add_argument(
        "--sequence-manifest",
        type=Path,
        help=(
            "Path to a newline-delimited list of sequence names (supports comments starting with '#'). "
            "When provided, overrides --sequence."
        ),
    )
    parser.add_argument(
        "--sequence-patterns",
        type=str,
        nargs="+",
        help=(
            "Shell-style pattern(s) (e.g., 'vid_*') applied to dataset sequence names. "
            "When provided, overrides --sequence."
        ),
    )
    parser.add_argument(
        "--sequence-exclude",
        type=str,
        nargs="+",
        help="Shell-style pattern(s) of sequence names to exclude after other filters.",
    )
    parser.add_argument(
        "--sequence-sample-count",
        type=int,
        default=None,
        help=(
            "Randomly sample up to this many sequences after all selection filters are applied "
            "(must be > 0 when provided)."
        ),
    )
    parser.add_argument(
        "--sequence-sample-seed",
        type=int,
        default=None,
        help="Optional RNG seed paired with --sequence-sample-count for reproducible subsets.",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="images",
        help="Relative directory name that stores RGB frames inside each sequence folder.",
    )
    parser.add_argument(
        "--alpha-dir",
        type=str,
        default="alpha",
        help="Relative directory name that stores alpha mattes (ignored if --allow-missing-alpha).",
    )
    parser.add_argument(
        "--allow-missing-alpha",
        action="store_true",
        help="Permit sequences without alpha mattes so RGB-only datasets can be benchmarked.",
    )
    parser.add_argument(
        "--dataset-extensions",
        type=str,
        nargs="+",
        default=list(DATASET_FRAME_EXTENSIONS),
        help="Image extensions to scan during dataset validation (defaults to PNG/JPEG trio).",
    )
    parser.add_argument(
        "--dataset-check-json",
        type=Path,
        help="Optional JSON destination for the integrity payload captured before benchmarking.",
    )
    parser.add_argument(
        "--skip-dataset-check",
        action="store_true",
        help="Bypass integrity validation (dangerous; only use for synthetic dry-runs).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("cvpr/models/modnet.onnx"),
        help="ONNX matting model path (default: MODNet).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="modnet",
        choices=["modnet", "rvm"],
        help="Matting backend to instantiate (modnet or rvm).",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Disable GPU providers and force ONNX Runtime to run on CPU.",
    )
    parser.add_argument(
        "--flow-cache-dir",
        type=Path,
        help=(
            "Optional directory to cache Farneback optical flows between frames. "
            "Speeds up repeated runs over the same dataset."
        ),
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=(512, 512),
        help="Resize frames to this (H W) before inference (set 0 0 to disable).",
    )
    parser.add_argument(
        "--downsample-ratio",
        type=float,
        default=1.0,
        help="Optional RVM downsample ratio passed to the ONNX session (ignored by MODNet).",
    )
    parser.add_argument(
        "--enable-hair-metrics",
        action="store_true",
        help="Enable hair-focused temporal metrics that emphasize high-frequency edge strands.",
    )
    parser.add_argument(
        "--hair-mask-mode",
        type=str,
        default="flow_union",
        choices=["current", "running", "flow_union"],
        help=(
            "Strategy for mixing current/previous hair masks when --enable-hair-metrics is active. "
            "'flow_union' warps the previous mask with optical flow before union."
        ),
    )
    parser.add_argument(
        "--hair-mask-threshold",
        type=float,
        default=0.25,
        help=(
            "Confidence threshold applied to the soft hair prior before weighting the metrics. "
            "Ignored unless --enable-hair-metrics is set."
        ),
    )
    parser.add_argument(
        "--hair-mask-min-pixels",
        type=int,
        default=96,
        help=(
            "Minimum number of active hair pixels required to keep the mask; "
            "smaller masks are discarded to avoid noise."
        ),
    )
    parser.add_argument(
        "--hair-mask-blur",
        type=int,
        default=7,
        help=(
            "Odd-kernel Gaussian blur radius for smoothing the hair mask weights "
            "(only used when --enable-hair-metrics is set)."
        ),
    )
    parser.add_argument(
        "--enable-band-metrics",
        action="store_true",
        help=(
            "Enable edge-band metrics that focus on alpha transition halos to quantify boundary shimmer."
        ),
    )
    parser.add_argument(
        "--band-mask-mode",
        type=str,
        default="flow_union",
        choices=["current", "running", "flow_union"],
        help=(
            "Strategy for mixing boundary band masks when --enable-band-metrics is active "
            "(flow_union warps the previous mask before union)."
        ),
    )
    parser.add_argument(
        "--band-distance-pixels",
        type=int,
        default=6,
        help=(
            "Approximate half-width (in pixels) of the boundary band used for weighting the new metrics."
        ),
    )
    parser.add_argument(
        "--band-mask-min-pixels",
        type=int,
        default=128,
        help=(
            "Minimum active pixels required to keep the boundary mask; smaller masks are discarded."
        ),
    )
    parser.add_argument(
        "--band-mask-blur",
        type=int,
        default=5,
        help=(
            "Odd-kernel Gaussian blur radius applied to the boundary band weights "
            "(only used when --enable-band-metrics is set)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/temporal_metrics_FINAL.csv"),
        help="Destination CSV file for the aggregated metrics.",
    )
    parser.add_argument(
        "--output-digest",
        type=Path,
        help=(
            "Optional path to write a SHA256 digest for --output so downstream analyzers "
            "can require the exact CSV bytes."
        ),
    )
    parser.add_argument(
        "--quick-csv-output",
        type=Path,
        help=(
            "Optional CSV that mirrors quick_benchmark.py's schema for downstream analysis "
            "(dataset/sequence/sequence_index, model metadata, FCD/HFTE)."
        ),
    )
    parser.add_argument(
        "--quick-csv-digest",
        type=Path,
        help="Optional path to write a SHA256 digest for --quick-csv-output when provided.",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="Optional JSON file that records the filtered/sampled sequence manifest.",
    )
    parser.add_argument(
        "--auto-manifest-output",
        action="store_true",
        help=(
            "If set and --manifest-output is omitted, derives a deterministic manifest path from "
            "--summary-output (or results/<run_id>_manifest.json when no summary path is provided)."
        ),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Optional JSON file that captures aggregate benchmark metrics and metadata.",
    )
    parser.add_argument(
        "--console-report-output",
        type=Path,
        help=(
            "Optional text file capturing the aggregate console summary "
            "(per-method metrics, extremes, throughput)."
        ),
    )
    parser.add_argument(
        "--auto-console-report-output",
        action="store_true",
        help=(
            "If set and --console-report-output is omitted, derives a deterministic path "
            "from --summary-output (or results/<run_id>_console.txt when no summary path is provided)."
        ),
    )
    parser.add_argument(
        "--edge-attention-telemetry-jsonl",
        type=Path,
        help=(
            "Optional JSONL file capturing per-sequence edge-attention gain traces plus summary stats "
            "so edge-consistency gating can be correlated with FCD/HFTE outcomes."
        ),
    )
    parser.add_argument(
        "--edge-attention-telemetry-append",
        action="store_true",
        help="Append to --edge-attention-telemetry-jsonl instead of truncating it.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        help="Optional identifier stored in the CSV so appended runs stay distinguishable (defaults to timestamp).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to the output CSV instead of overwriting (header added only if file is new).",
    )
    parser.add_argument(
        "--quick-csv-append",
        action="store_true",
        help="Append to --quick-csv-output instead of overwriting (header added when needed).",
    )
    parser.add_argument(
        "--notes",
        type=str,
        help="Optional free-form notes stored alongside results for provenance.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=50,
        help="Maximum frames per sequence (set <=0 for all).",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=2,
        help="Minimum frames required (after any frame limit) before computing temporal deltas.",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.9,
        help="EMA smoothing factor used for the baseline.",
    )
    edge_attention_group = parser.add_mutually_exclusive_group()
    edge_attention_group.set_defaults(
        edge_attention_enabled=TemporalStabilizer.enable_edge_attention
    )
    edge_attention_group.add_argument(
        "--enable-edge-attention",
        dest="edge_attention_enabled",
        action="store_true",
        help="Force-enable EC-TSS edge-consistency attention gating regardless of config defaults.",
    )
    edge_attention_group.add_argument(
        "--disable-edge-attention",
        dest="edge_attention_enabled",
        action="store_false",
        help="Disable the occlusion-aware edge attention gate for ablation or debugging runs.",
    )
    edge_autogain_group = parser.add_mutually_exclusive_group()
    edge_autogain_group.set_defaults(
        edge_attention_autogain=TemporalStabilizer.enable_edge_attention_autogain
    )
    edge_autogain_group.add_argument(
        "--enable-edge-attention-autogain",
        dest="edge_attention_autogain",
        action="store_true",
        help="Allow the stress controller to boost or relax edge attention strength on the fly.",
    )
    edge_autogain_group.add_argument(
        "--disable-edge-attention-autogain",
        dest="edge_attention_autogain",
        action="store_false",
        help="Keep the edge attention base alpha fixed (no stress-driven gain modulation).",
    )
    parser.add_argument(
        "--edge-attention-base-alpha",
        type=float,
        default=TemporalStabilizer.edge_attention_base_alpha,
        help=(
            "Base fusion weight (0-1) applied before occlusion-aware attention modulation "
            "inside EC-TSS."
        ),
    )
    parser.add_argument(
        "--edge-attention-mix",
        type=float,
        default=TemporalStabilizer.edge_attention_mix,
        help=(
            "Blend ratio (0-1) between the new edge attention output and the legacy EMA fallback."
        ),
    )
    parser.add_argument(
        "--edge-attention-gain-range",
        type=float,
        default=TemporalStabilizer.edge_attention_gain_range,
        help=(
            "Stress-controller gain range (0-1). Higher values allow edge attention autogain to swing harder."
        ),
    )
    parser.add_argument(
        "--list-sequences",
        action="store_true",
        help="List the discovered sequences for the dataset and exit without running the benchmark.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=0,
        help=(
            "Legacy alias for --sequence-sample-count; randomly sample this many sequences after filtering "
            "(0 means use all)."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        help="Legacy alias for --sequence-sample-seed; seed used with --sample-count for reproducible subsets.",
    )
    parser.add_argument(
        "--limit-per-sequence-json",
        type=int,
        metavar="N",
        help=(
            "Cap the number of per-sequence metric rows stored in summary/manifest JSON artifacts "
            "(set 0 to omit them entirely)."
        ),
    )
    parser.add_argument(
        "--fail-on-skip",
        action="store_true",
        help="Exit with status code 2 if any sequences are skipped (artifacts are still written).",
    )
    parser.add_argument(
        "--fail-on-skip-reasons",
        type=str,
        nargs="+",
        metavar="REASON",
        help=(
            "Exit with status code 2 only when skipped sequences match one of these reasons "
            "(implies --fail-on-skip). Valid reasons: insufficient_frames, no_metrics, unknown."
        ),
    )
    parsed = parser.parse_args(argv)
    if parsed.min_frames < 2:
        parser.error("--min-frames must be >= 2 for temporal delta metrics.")
    for flag_name, value in [
        ("--edge-attention-base-alpha", parsed.edge_attention_base_alpha),
        ("--edge-attention-mix", parsed.edge_attention_mix),
        ("--edge-attention-gain-range", parsed.edge_attention_gain_range),
    ]:
        if not 0.0 <= value <= 1.0:
            parser.error(f"{flag_name} must be within [0, 1]; received {value}.")
    if parsed.fail_on_skip_reasons:
        normalized_reasons: list[str] = []
        invalid_reasons: list[str] = []
        seen_reasons: set[str] = set()
        for reason in parsed.fail_on_skip_reasons:
            normalized = _normalize_skip_reason(reason)
            if not normalized or normalized in seen_reasons:
                continue
            if normalized not in SUPPORTED_SKIP_REASONS:
                invalid_reasons.append(reason)
                continue
            seen_reasons.add(normalized)
            normalized_reasons.append(normalized)
        if invalid_reasons:
            valid_values = ", ".join(SUPPORTED_SKIP_REASONS)
            parser.error(
                "--fail-on-skip-reasons only supports: "
                f"{valid_values}. Invalid value(s): {', '.join(invalid_reasons)}."
            )
        parsed.fail_on_skip_reasons = normalized_reasons
    sequence_sample_count = parsed.sequence_sample_count
    legacy_sample_count = parsed.sample_count or 0
    if sequence_sample_count is not None:
        if sequence_sample_count <= 0:
            parser.error("--sequence-sample-count must be a positive integer when provided.")
        if legacy_sample_count and legacy_sample_count > 0 and legacy_sample_count != sequence_sample_count:
            parser.error(
                "Use either --sequence-sample-count or --sample-count (legacy), but not both with different values."
            )
    elif legacy_sample_count and legacy_sample_count <= 0:
        legacy_sample_count = 0
    if sequence_sample_count is None and legacy_sample_count > 0:
        sequence_sample_count = legacy_sample_count
    sequence_sample_seed = parsed.sequence_sample_seed
    legacy_sample_seed = parsed.sample_seed
    if sequence_sample_seed is not None and legacy_sample_seed is not None:
        if sequence_sample_seed != legacy_sample_seed:
            parser.error(
                "Use either --sequence-sample-seed or --sample-seed (legacy), but not both with different values."
            )
    if sequence_sample_seed is None:
        sequence_sample_seed = legacy_sample_seed
    parsed.sequence_sample_count = sequence_sample_count
    parsed.sequence_sample_seed = sequence_sample_seed
    parsed.sample_count = sequence_sample_count or 0
    parsed.sample_seed = sequence_sample_seed
    if parsed.subset_manifest_skip_hash and not parsed.subset_manifest:
        parser.error("--subset-manifest-skip-hash requires --subset-manifest.")
    return parsed


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])
    if args.limit_per_sequence_json is not None and args.limit_per_sequence_json < 0:
        print("--limit-per-sequence-json must be >= 0")
        return 1
    dataset_check_json_path: Path | None = None
    if args.dataset_check_json:
        dataset_check_json_path = args.dataset_check_json.expanduser().resolve()
        args.dataset_check_json = dataset_check_json_path
    dataset_extensions = tuple(ext.lower() for ext in args.dataset_extensions)
    args.dataset_extensions = dataset_extensions
    dataset_validation_payload: dict[str, object] | None = None
    fail_on_skip_reasons: list[str] = list(args.fail_on_skip_reasons or [])
    guard_monitors_filtered_reasons = bool(fail_on_skip_reasons)
    guard_monitors_all_skips = args.fail_on_skip and not guard_monitors_filtered_reasons
    fail_on_skip_enabled = guard_monitors_all_skips or guard_monitors_filtered_reasons
    benchmark_started_at = datetime.now()
    benchmark_started_at_iso = benchmark_started_at.isoformat(timespec="seconds")
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    notes = args.notes or ""
    auto_manifest_selected = False
    if args.auto_manifest_output and args.manifest_output is None:
        if args.summary_output:
            derived_manifest_path = args.summary_output.parent / f"{args.summary_output.stem}_manifest.json"
        else:
            derived_manifest_path = Path("results") / f"{run_id}_manifest.json"
        args.manifest_output = derived_manifest_path
        auto_manifest_selected = True
    auto_console_report_selected = False
    if args.auto_console_report_output and args.console_report_output is None:
        if args.summary_output:
            derived_console_path = Path(f"{args.summary_output}.console.txt")
        else:
            derived_console_path = Path("results") / f"{run_id}_console.txt"
        args.console_report_output = derived_console_path
        auto_console_report_selected = True

    dataset_root = args.dataset.expanduser().resolve()
    args.dataset = dataset_root

    if not _dataset_has_sequences(dataset_root, args.image_dir, dataset_extensions):
        _maybe_materialize_dataset_from_archive(dataset_root, args.image_dir, dataset_extensions)

    if not _dataset_has_sequences(dataset_root, args.image_dir, dataset_extensions):
        fallback_candidates: list[Path] = []
        dataset_name = dataset_root.name.lower()
        if "videomatting108" in dataset_name:
            fallback_candidates.extend(
                [
                    dataset_root.parent / f"{dataset_root.name}_subset",
                    dataset_root.parent / f"{dataset_root.name}_subset_uid_demo",
                    dataset_root.parent / f"{dataset_root.name}_subset_random",
                ]
            )
        fallback_candidates.append(Path("datasets/benchmark_minimal"))
        for candidate in fallback_candidates:
            candidate = candidate.expanduser().resolve()
            if candidate == dataset_root or not candidate.exists():
                continue
            if _dataset_has_sequences(candidate, args.image_dir, dataset_extensions):
                print(
                    f"[dataset] No sequences detected under {dataset_root}. "
                    f"Falling back to {candidate}."
                )
                args.dataset_fallback_from = dataset_root
                dataset_root = candidate
                args.dataset = dataset_root
                break

    fallback_from = getattr(args, "dataset_fallback_from", None)
    if fallback_from:
        print(
            f"[dataset] WARNING: requested dataset at {fallback_from} is empty. "
            f"Using fallback at {dataset_root} instead."
        )
        print(
            "[dataset] Download the full dataset to avoid reporting subset-only metrics."
        )
        fallback_tag = f"[dataset_fallback:{Path(fallback_from).name}->{dataset_root.name}]"
        if fallback_tag not in notes:
            notes = (f"{fallback_tag} {notes}").strip()
            args.notes = notes

    if not args.skip_dataset_check:
        if validate_dataset_integrity is None:
            raise RuntimeError(
                "scripts.check_dataset_integrity module is unavailable. Run the benchmark "
                "from the project root or pass --skip-dataset-check to override."
            )
        validation_alpha_dir = None if args.allow_missing_alpha else args.alpha_dir
        print("\n[preflight] Validating dataset integrity before benchmarking...")
        dataset_validation_payload = validate_dataset_integrity(
            dataset_root=dataset_root,
            image_dir=args.image_dir,
            alpha_dir=validation_alpha_dir,
            extensions=dataset_extensions,
        )
        valid = dataset_validation_payload.get("sequences_valid", 0)
        total = dataset_validation_payload.get("sequences_scanned", 0)
        invalid = dataset_validation_payload.get("sequences_invalid", 0)
        print(
            f"[preflight] Dataset check: {valid} / {total} sequences ready "
            f"({invalid} broken)."
        )
        fingerprint = dataset_validation_payload.get("dataset_fingerprint")
        if isinstance(fingerprint, str) and fingerprint:
            print(f"[preflight] Dataset fingerprint: {fingerprint}")
        if dataset_check_json_path:
            _write_json_file(dataset_check_json_path, dataset_validation_payload)
            print(f"[preflight] Integrity payload saved to {dataset_check_json_path}")
        if invalid:
            raise SystemExit(
                "[preflight] Dataset integrity failed; fix missing frames or rerun "
                "with --skip-dataset-check if you must bypass this guard."
            )
    else:
        print("[preflight] Dataset integrity check skipped via --skip-dataset-check.")

    flow_cache_dir: Path | None = None
    if args.flow_cache_dir:
        flow_cache_dir = args.flow_cache_dir.expanduser().resolve()
        flow_cache_dir.mkdir(parents=True, exist_ok=True)
        args.flow_cache_dir = flow_cache_dir
    else:
        args.flow_cache_dir = None
    subset_manifest_info: dict[str, object] | None = None
    subset_manifest_path: Path | None = None
    if args.subset_manifest:
        subset_manifest_path = args.subset_manifest.resolve()
        if not subset_manifest_path.exists():
            raise FileNotFoundError(f"Subset manifest '{subset_manifest_path}' does not exist.")
        subset_manifest_payload = _load_subset_manifest(subset_manifest_path)
        manifest_metadata = subset_manifest_payload.get("metadata") or {}
        manifest_uid = (
            subset_manifest_payload.get("manifest_uid")
            or manifest_metadata.get("manifest_uid")
        )
        if not manifest_uid:
            manifest_uid = hashlib.sha256(subset_manifest_path.read_bytes()).hexdigest()
        subset_destination = _resolve_manifest_destination(subset_manifest_payload, subset_manifest_path)
        if subset_destination != dataset_root:
            raise ValueError(
                "Subset manifest destination "
                f"'{subset_destination}' does not match --dataset '{dataset_root}'."
            )
        verification_output = _verify_subset_manifest_cli(
            subset_manifest_path, dataset_root, args.subset_manifest_skip_hash
        )
        if verification_output:
            print(verification_output)
        git_metadata = manifest_metadata.get("git") or {}
        subset_manifest_info = {
            "path": str(subset_manifest_path),
            "uid": manifest_uid,
            "destination": str(subset_destination),
            "source": subset_manifest_payload.get("source"),
            "entry_count": len(subset_manifest_payload.get("entries", [])),
            "hash_files": bool(subset_manifest_payload.get("hash_files")),
            "hash_algorithm": subset_manifest_payload.get("hash_algorithm"),
            "copy_mode": subset_manifest_payload.get("copy_mode"),
            "max_sequences": subset_manifest_payload.get("max_sequences"),
            "max_frames": subset_manifest_payload.get("max_frames"),
            "shuffle_sequences": subset_manifest_payload.get("shuffle_sequences"),
            "random_frames": subset_manifest_payload.get("random_frames"),
            "even_frames": subset_manifest_payload.get("even_frames"),
            "seed": subset_manifest_payload.get("seed"),
            "verified": True,
            "verified_at": datetime.now().isoformat(timespec="seconds"),
            "verification_skip_hash": args.subset_manifest_skip_hash,
            "verification_log": verification_output.splitlines(),
            "image_dir": subset_manifest_payload.get("image_dir"),
            "alpha_dir": subset_manifest_payload.get("alpha_dir"),
            "extensions": subset_manifest_payload.get("extensions"),
            "metadata": manifest_metadata,
            "created_at": manifest_metadata.get("created_at"),
            "command": manifest_metadata.get("command"),
            "tool": manifest_metadata.get("tool"),
            "hostname": manifest_metadata.get("hostname"),
            "user": manifest_metadata.get("user"),
            "python_version": manifest_metadata.get("python_version"),
            "platform": manifest_metadata.get("platform"),
            "git_commit": git_metadata.get("commit"),
            "git_branch": git_metadata.get("branch"),
            "git_describe": git_metadata.get("describe"),
            "git_dirty": git_metadata.get("dirty"),
            "git_root": git_metadata.get("root"),
        }

    subset_manifest_csv_fields = _subset_manifest_fields_for_csv(subset_manifest_info)

    input_size: tuple[int, int] | None = None
    if args.input_size:
        height, width = args.input_size
        if height > 0 and width > 0:
            input_size = (int(height), int(width))

    min_frames_required = args.min_frames

    if args.max_frames is not None and args.max_frames <= 0:
        max_frames = None
    else:
        max_frames = args.max_frames
    frame_limit_label: int | str = max_frames if max_frames is not None else "ALL"
    input_size_label = (
        f"{input_size[0]}x{input_size[1]}" if input_size is not None else "native"
    )

    print("=== EC-TSS Temporal Benchmark ===")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Backend: {args.backend}")
    print(f"Downsample ratio: {args.downsample_ratio}")
    print(f"Max frames per sequence: {frame_limit_label}")
    print(f"Minimum frames required for metrics: {min_frames_required}")
    if auto_manifest_selected and not args.list_sequences:
        print(f"Auto manifest output: {args.manifest_output}")
    if fail_on_skip_enabled:
        if guard_monitors_filtered_reasons:
            reason_label = ", ".join(fail_on_skip_reasons)
            print(f"Fail-on-skip guard: enabled for reasons: {reason_label}")
        elif guard_monitors_all_skips:
            print("Fail-on-skip guard: enabled (any skipped sequence ends the run).")
        else:
            print("Fail-on-skip guard: enabled.")
    print()

    dataset_label = str(args.dataset)
    flow_cache_namespace: str | None = None
    if args.flow_cache_dir:
        namespace_parts = [
            f"dataset={dataset_label}",
            f"image_dir={args.image_dir}",
            f"alpha_dir={args.alpha_dir or 'none'}",
            f"require_alpha={not args.allow_missing_alpha}",
        ]
        flow_cache_namespace = "|".join(namespace_parts)
    dataset = VideoMattingDataset.from_root(
        args.dataset,
        image_dir=args.image_dir,
        alpha_dir=args.alpha_dir,
        require_alpha=not args.allow_missing_alpha,
    )
    sequences_available = list(dataset)
    if not sequences_available:
        print(f"No sequences found under {args.dataset}.")
        return 1
    name_lookup = {sequence.name: sequence for sequence in sequences_available}
    selector_metadata: dict[str, object] = {
        "selection_mode": "dataset_all",
        "sequence_names": list(args.sequence) if args.sequence else None,
        "sequence_manifest": str(args.sequence_manifest) if args.sequence_manifest else None,
        "sequence_patterns": list(args.sequence_patterns) if args.sequence_patterns else None,
        "sequence_exclude": list(args.sequence_exclude) if args.sequence_exclude else None,
        "sequence_sample_count_requested": args.sequence_sample_count,
        "sequence_sample_seed": args.sequence_sample_seed,
        "subset_manifest": subset_manifest_info,
    }
    manifest_entries: list[str] | None = None
    selection_mode = "dataset_all"

    if args.sequence_manifest:
        selection_mode = "sequence_manifest"
        manifest_path = args.sequence_manifest
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Sequence manifest '{manifest_path}' does not exist."
            )
        requested_names: list[str] = []
        with manifest_path.open("r") as manifest_file:
            for raw_line in manifest_file:
                entry = raw_line.strip()
                if not entry or entry.startswith("#"):
                    continue
                requested_names.append(entry)
        if not requested_names:
            raise ValueError(
                f"Sequence manifest '{manifest_path}' contained no usable entries."
            )
        missing = [name for name in requested_names if name not in name_lookup]
        if missing:
            missing_list = ", ".join(missing)
            available = ", ".join(sorted(name_lookup.keys()))
            raise FileNotFoundError(
                f"Manifest '{manifest_path}' references unknown sequence(s): {missing_list}. "
                f"Available sequences: {available}"
            )
        manifest_sequences: list[VideoSequence] = []
        seen_manifest: set[str] = set()
        manifest_entries = []
        for name in requested_names:
            if name in seen_manifest:
                continue
            seen_manifest.add(name)
            manifest_entries.append(name)
            manifest_sequences.append(name_lookup[name])
        dataset = VideoMattingDataset(root=dataset.root, sequences=manifest_sequences)
        print(
            f"Loaded {len(manifest_sequences)} sequence(s) from manifest {manifest_path}."
        )
        selector_metadata["sequence_manifest_entries"] = manifest_entries
    elif args.sequence_patterns:
        selection_mode = "sequence_patterns"
        pattern_matches: list[VideoSequence] = []
        seen_patterns: set[str] = set()
        for sequence in sequences_available:
            if any(
                fnmatch.fnmatch(sequence.name, pattern)
                for pattern in args.sequence_patterns
            ):
                if sequence.name in seen_patterns:
                    continue
                seen_patterns.add(sequence.name)
                pattern_matches.append(sequence)
        if not pattern_matches:
            pattern_list = ", ".join(args.sequence_patterns)
            available = ", ".join(sorted(name_lookup.keys()))
            raise ValueError(
                f"No sequences matched --sequence-patterns ({pattern_list}). "
                f"Available sequences: {available}"
            )
        dataset = VideoMattingDataset(root=dataset.root, sequences=pattern_matches)
        print(
            "Selected %d sequence(s) via --sequence-patterns (%s)."
            % (len(pattern_matches), ", ".join(args.sequence_patterns))
        )
    elif args.sequence:
        selection_mode = "sequence_names"
        missing = [name for name in args.sequence if name not in name_lookup]
        if missing:
            missing_list = ", ".join(missing)
            raise FileNotFoundError(
                f"Sequence(s) not found under {args.dataset}: {missing_list}"
            )
        filtered_sequences = [name_lookup[name] for name in args.sequence]
        dataset = VideoMattingDataset(root=dataset.root, sequences=filtered_sequences)
    selector_metadata["selection_mode"] = selection_mode

    excluded_name_list: list[str] = []
    if args.sequence_exclude:
        sequences = list(dataset)
        if sequences:
            excluded_names: list[str] = []
            remaining_sequences: list[VideoSequence] = []
            for sequence in sequences:
                if any(
                    fnmatch.fnmatch(sequence.name, pattern)
                    for pattern in args.sequence_exclude
                ):
                    excluded_names.append(sequence.name)
                else:
                    remaining_sequences.append(sequence)
            if excluded_names:
                excluded_name_list = sorted(set(excluded_names))
                excluded_preview = ", ".join(excluded_name_list)
                print(
                    "Excluding %d sequence(s) via --sequence-exclude (%s): %s"
                    % (
                        len(excluded_names),
                        ", ".join(args.sequence_exclude),
                        excluded_preview,
                    )
                )
            if not remaining_sequences:
                print(
                    "All sequences were removed by --sequence-exclude; no sequences remain."
                )
            dataset = VideoMattingDataset(
                root=dataset.root,
                sequences=remaining_sequences,
            )
    if excluded_name_list:
        selector_metadata["sequence_excluded_names"] = excluded_name_list

    selector_metadata["pre_sample_sequence_count"] = len(dataset)
    if args.sample_count and args.sample_count > 0:
        indexed_sequences = list(enumerate(dataset))
        original_count = len(indexed_sequences)
        if original_count == 0:
            print("No sequences available to sample from, exiting.")
            return 1
        sample_size = min(args.sample_count, original_count)
        rng = random.Random(args.sample_seed)
        if sample_size < original_count:
            sampled_pairs = rng.sample(indexed_sequences, sample_size)
            sampled_pairs.sort(key=lambda pair: pair[0])
            sampled_sequences = [pair[1] for pair in sampled_pairs]
            sampled_names = [sequence.name for sequence in sampled_sequences]
            sampled_name_set = set(sampled_names)
            retained_names = list(sampled_names)
            dropped_names = sorted(
                {
                    seq.name
                    for _, seq in indexed_sequences
                    if seq.name not in sampled_name_set
                }
            )
            seed_label = args.sample_seed if args.sample_seed is not None else "system"
            print(
                f"Randomly selected {sample_size}/{original_count} sequence(s) "
                f"(seed={seed_label})."
            )
            if dropped_names:
                print(
                    f"Sampled out {len(dropped_names)} sequence(s): "
                    + ", ".join(dropped_names)
                )
            dataset = VideoMattingDataset(root=dataset.root, sequences=sampled_sequences)
            selector_metadata["sequence_sampled"] = {
                "retained": retained_names,
                "dropped": dropped_names,
            }
        else:
            print(f"--sequence-sample-count={args.sample_count} >= available sequences "
                  f"({original_count}); keeping all selections.")
            dataset = VideoMattingDataset(root=dataset.root, sequences=[seq for _, seq in indexed_sequences])
    selector_metadata["post_sample_sequence_count"] = len(dataset)

    sequence_count = len(dataset)
    sequence_stats = []
    for sequence in dataset:
        frame_count = len(sequence)
        planned_frames = frame_count if max_frames is None else min(frame_count, max_frames)
        sequence_stats.append(
            {
                "name": sequence.name,
                "frame_count": frame_count,
                "planned_frames": planned_frames,
            }
        )
    sequence_stats = sorted(
        sequence_stats,
        key=lambda entry: (
            entry.get("name") or "",
            entry.get("frame_count") or 0,
            entry.get("planned_frames") or 0,
        ),
    )
    total_available_frames = sum(entry["frame_count"] for entry in sequence_stats)
    total_planned_frames = sum(entry["planned_frames"] for entry in sequence_stats)
    sequence_plan_lookup = {entry["name"]: entry for entry in sequence_stats}
    sequence_index_lookup = {
        sequence.name: idx for idx, sequence in enumerate(getattr(dataset, "sequences", []))
    }
    version_info = _collect_version_info()
    manifest_writes = 0

    def emit_manifest(mode: str, extra: dict | None = None) -> None:
        nonlocal manifest_writes
        if not args.manifest_output:
            return
        manifest_timestamp = datetime.now().isoformat(timespec="seconds")
        payload: dict = {
            "mode": mode,
            "run_id": run_id,
            "timestamp": manifest_timestamp,
            "dataset": dataset_label,
            "model": str(args.model),
            "backend": args.backend,
            "sequence_count": sequence_count,
            "total_frames": total_planned_frames,
            "available_frames": total_available_frames,
            "frame_limit": frame_limit_label,
            "max_frames": max_frames,
            "min_frames_required": min_frames_required,
            "ema_decay": args.ema_decay,
            "edge_attention_enabled": args.edge_attention_enabled,
            "edge_attention_autogain": args.edge_attention_autogain,
            "edge_attention_base_alpha": args.edge_attention_base_alpha,
            "edge_attention_mix": args.edge_attention_mix,
            "edge_attention_gain_range": args.edge_attention_gain_range,
            "edge_attention_telemetry_jsonl": (
                str(args.edge_attention_telemetry_jsonl) if args.edge_attention_telemetry_jsonl else None
            ),
            "edge_attention_telemetry_append": args.edge_attention_telemetry_append,
            "edge_attention_telemetry_entries": 0,
            "sample_count": args.sample_count,
            "sample_seed": args.sample_seed if args.sample_seed is not None else "",
            "requested_sequences": args.sequence or [],
            "sequence_manifest": str(args.sequence_manifest)
            if args.sequence_manifest
            else None,
            "subset_manifest": subset_manifest_info,
            "dataset_validation": dataset_validation_payload,
            "dataset_validation_extensions": list(dataset_extensions),
            "dataset_validation_json": (
                str(dataset_check_json_path) if dataset_check_json_path else None
            ),
            "dataset_validation_skipped": args.skip_dataset_check,
            "sequence_patterns": args.sequence_patterns or [],
            "sequence_exclude_patterns": args.sequence_exclude or [],
            "cpu_only": args.cpu_only,
            "output_csv": str(args.output),
            "summary_output": str(args.summary_output) if args.summary_output else None,
            "console_report_output": (
                str(args.console_report_output) if args.console_report_output else None
            ),
            "allow_missing_alpha": args.allow_missing_alpha,
            "image_dir": args.image_dir,
            "alpha_dir": args.alpha_dir,
            "input_size": list(input_size) if input_size else None,
            "notes": notes,
            "fail_on_skip": fail_on_skip_enabled,
            "fail_on_skip_reasons": fail_on_skip_reasons,
            "fail_on_skip_triggered": False,
            "fail_on_skip_triggered_reasons": [],
            "sequences": sequence_stats,
            "benchmark_started_at": benchmark_started_at_iso,
            "versions": version_info,
            "selectors": selector_metadata,
        }
        if extra:
            payload.update(extra)
        _write_manifest(args.manifest_output, payload)
        manifest_writes += 1
        verb = "updated" if manifest_writes > 1 else "saved"
        print(f"Sequence manifest {verb} to {args.manifest_output}")

    if args.list_sequences:
        list_console_lines: list[str] = []

        def _list_log(message: str) -> None:
            print(message)
            list_console_lines.append(message)

        if auto_manifest_selected:
            _list_log(f"Auto manifest output: {args.manifest_output}")
        if auto_console_report_selected:
            _list_log(f"Auto console report output: {args.console_report_output}")
        _list_log("Discovered sequences:")
        for entry in sequence_stats:
            frame_count = int(entry["frame_count"])
            planned_frames = int(entry["planned_frames"])
            suffix = "frame" if frame_count == 1 else "frames"
            planned_suffix = "frame" if planned_frames == 1 else "frames"
            if planned_frames != frame_count:
                _list_log(
                    f"- {entry['name']} ({frame_count} {suffix}, "
                    f"planned {planned_frames} {planned_suffix})"
                )
            else:
                _list_log(f"- {entry['name']} ({frame_count} {suffix})")
        _list_log(f"Total sequences: {sequence_count}")
        planned_label = "frame" if total_planned_frames == 1 else "frames"
        available_label = "frame" if total_available_frames == 1 else "frames"
        if total_planned_frames != total_available_frames:
            _list_log(
                f"Total planned frames: {total_planned_frames} {planned_label} "
                f"(available {total_available_frames} {available_label})"
            )
        else:
            _list_log(f"Total frames: {total_planned_frames} {planned_label}")
        list_completed_at = datetime.now()
        list_duration = (list_completed_at - benchmark_started_at).total_seconds()
        emit_manifest(
            "list",
            {
                "benchmark_completed_at": list_completed_at.isoformat(timespec="seconds"),
                "duration_seconds": list_duration,
            },
        )
        if args.summary_output:
            list_summary_payload = {
                "mode": "list",
                "generated_at": list_completed_at.isoformat(timespec="seconds"),
                "run_id": run_id,
                "notes": notes,
                "dataset": dataset_label,
                "model": str(args.model),
                "backend": args.backend,
                "providers": [],
                "cpu_only": args.cpu_only,
                "output_csv": str(args.output),
                "benchmark_started_at": benchmark_started_at_iso,
                "benchmark_completed_at": list_completed_at.isoformat(timespec="seconds"),
                "duration_seconds": list_duration,
                "versions": version_info,
                "sequence_count": sequence_count,
                "processed_sequences": 0,
                "skipped_sequence_count": 0,
                "skip_rate": 0.0,
                "processed_sequence_rate": 0.0,
                "skip_rate_percent": 0.0,
                "processed_sequence_rate_percent": 0.0,
                "processed_frame_rate": 0.0,
                "processed_frame_rate_percent": 0.0,
                "processed_available_frame_rate": 0.0,
                "processed_available_frame_rate_percent": 0.0,
                "skipped_frame_count": 0,
                "skipped_frame_rate": 0.0,
                "skipped_frame_rate_percent": 0.0,
                "skipped_available_frame_count": 0,
                "skipped_available_frame_rate": 0.0,
                "skipped_available_frame_rate_percent": 0.0,
                "skipped_planned_frame_count": 0,
                "skipped_planned_frame_rate": 0.0,
                "skipped_planned_frame_rate_percent": 0.0,
                "frame_limit": frame_limit_label,
                "ema_decay": args.ema_decay,
                "edge_attention_enabled": args.edge_attention_enabled,
                "edge_attention_autogain": args.edge_attention_autogain,
                "edge_attention_base_alpha": args.edge_attention_base_alpha,
                "edge_attention_mix": args.edge_attention_mix,
                "edge_attention_gain_range": args.edge_attention_gain_range,
                "edge_attention_telemetry_jsonl": (
                    str(args.edge_attention_telemetry_jsonl) if args.edge_attention_telemetry_jsonl else None
                ),
                "edge_attention_telemetry_append": args.edge_attention_telemetry_append,
                "edge_attention_telemetry_entries": 0,
                "sample_count": args.sample_count,
                "sample_seed": args.sample_seed if args.sample_seed is not None else "",
                "requested_sequences": args.sequence or [],
                "sequence_manifest": str(args.sequence_manifest)
                if args.sequence_manifest
                else None,
                "subset_manifest": subset_manifest_info,
                "dataset_validation": dataset_validation_payload,
                "dataset_validation_extensions": list(dataset_extensions),
                "dataset_validation_json": (
                    str(dataset_check_json_path) if dataset_check_json_path else None
                ),
                "dataset_validation_skipped": args.skip_dataset_check,
                "sequence_patterns": args.sequence_patterns or [],
                "selectors": selector_metadata,
                "allow_missing_alpha": args.allow_missing_alpha,
                "image_dir": args.image_dir,
                "alpha_dir": args.alpha_dir,
                "input_size": list(input_size) if input_size else None,
                "max_frames": max_frames,
                "min_frames_required": min_frames_required,
                "total_available_frames": total_available_frames,
                "total_planned_frames": total_planned_frames,
                "frames_processed": 0,
                "overall_throughput_fps": None,
                "fail_on_skip": fail_on_skip_enabled,
                "fail_on_skip_reasons": fail_on_skip_reasons,
                "fail_on_skip_triggered": False,
                "fail_on_skip_triggered_reasons": [],
                "aggregate_rows": [],
                "aggregate_summary": {},
                "per_sequence_rows": [],
                "per_sequence_rows_total": 0,
                "per_sequence_rows_included": 0,
                "per_sequence_rows_truncated": False,
                "per_sequence_rows_limit": args.limit_per_sequence_json,
                "sequence_stats": sequence_stats,
                "skipped_sequences": [],
                "skip_reason_counts": {},
                "skip_reason_rates": {},
                "skip_reason_rates_percent": {},
                "skip_reason_frame_counts": {},
                "skip_reason_frame_rates": {},
                "skip_reason_frame_rates_percent": {},
                "skip_reason_available_frame_counts": {},
                "skip_reason_available_frame_rates": {},
                "skip_reason_available_frame_rates_percent": {},
                "skip_reason_planned_frame_counts": {},
                "skip_reason_planned_frame_rates": {},
                "skip_reason_planned_frame_rates_percent": {},
                "skip_reason_skipped_sequence_rates": {},
                "skip_reason_skipped_frame_rates": {},
                "skip_reason_skipped_available_frame_rates": {},
                "skip_reason_skipped_planned_frame_rates": {},
                "skip_reason_skipped_sequence_rates_percent": {},
                "skip_reason_skipped_frame_rates_percent": {},
                "skip_reason_skipped_available_frame_rates_percent": {},
                "skip_reason_skipped_planned_frame_rates_percent": {},
                "skip_reason_sequences": {},
                "skip_reason_sequence_details": {},
                "skip_reason_breakdown": {},
                "sequence_runtimes": [],
                "method_extremes": None,
                "console_report_lines": list_console_lines,
                "console_report_output": (
                    str(args.console_report_output) if args.console_report_output else None
                ),
            }
            _write_json_file(args.summary_output, list_summary_payload)
            print(f"Sequence list summary saved to {args.summary_output}")
        if args.console_report_output:
            report_path = args.console_report_output
            try:
                _write_console_report(report_path, list_console_lines)
            except OSError as exc:
                print(f"Failed to write console report to {report_path}: {exc}")
            else:
                print(f"Console summary saved to {report_path}")
        return 0

    if sequence_count == 0:
        print("No sequences remain after filtering/sampling; nothing to benchmark.")
        empty_completed_at = datetime.now()
        empty_duration = (empty_completed_at - benchmark_started_at).total_seconds()
        emit_manifest(
            "empty",
            {
                "reason": "no_sequences",
                "benchmark_completed_at": empty_completed_at.isoformat(timespec="seconds"),
                "duration_seconds": empty_duration,
            },
        )
        return 1

    available_providers = ort.get_available_providers()
    if args.cpu_only:
        providers = ["CPUExecutionProvider"]
    else:
        cuda_available = False
        try:
            import torch  # type: ignore

            cuda_available = torch.cuda.is_available()
        except Exception:
            cuda_available = False

        if cuda_available and "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

    print(f"ONNX Runtime providers: {', '.join(providers)}")

    def _load_model(provider_list):
        cfg = MattingModelConfig(
            model_path=args.model,
            providers=provider_list,
            input_size=input_size,
            downsample_ratio=args.downsample_ratio,
        )
        return create_matting_model(args.backend, cfg)

    active_providers = list(providers)
    try:
        model = _load_model(providers)
    except Exception as exc:  # pragma: no cover - defensive path for CUDA-less hosts
        if "CUDA" in str(exc) and "CUDAExecutionProvider" in providers:
            print("CUDA provider unavailable, retrying on CPU provider only...")
            fallback = ["CPUExecutionProvider"]
            model = _load_model(fallback)
            active_providers = fallback
        else:
            raise
    else:
        active_providers = list(providers)

    planned_label = "frame" if total_planned_frames == 1 else "frames"
    print(f"Found {sequence_count} sequences ({total_planned_frames} planned {planned_label})\n")
    benchmark_manifest_base = {
        "backend": args.backend,
        "providers": active_providers,
        "output_csv": str(args.output),
        "min_frames_required": min_frames_required,
        "dataset_validation": dataset_validation_payload,
        "dataset_validation_extensions": list(dataset_extensions),
        "dataset_validation_json": (
            str(dataset_check_json_path) if dataset_check_json_path else None
        ),
        "dataset_validation_skipped": args.skip_dataset_check,
        "sequence_stats": sequence_stats,
        "ema_decay": args.ema_decay,
        "edge_attention_enabled": args.edge_attention_enabled,
        "edge_attention_autogain": args.edge_attention_autogain,
        "edge_attention_base_alpha": args.edge_attention_base_alpha,
        "edge_attention_mix": args.edge_attention_mix,
        "edge_attention_gain_range": args.edge_attention_gain_range,
        "edge_attention_telemetry_jsonl": (
            str(args.edge_attention_telemetry_jsonl) if args.edge_attention_telemetry_jsonl else None
        ),
        "edge_attention_telemetry_append": args.edge_attention_telemetry_append,
        "edge_attention_telemetry_entries": 0,
        "benchmark_completed_at": None,
        "duration_seconds": 0.0,
        "overall_throughput_fps": None,
        "frames_processed": 0,
        "fail_on_skip": fail_on_skip_enabled,
        "fail_on_skip_reasons": fail_on_skip_reasons,
        "processed_sequences": 0,
        "processed_sequence_rate": 0.0,
        "processed_sequence_rate_percent": 0.0,
        "processed_available_frame_rate": 0.0,
        "processed_available_frame_rate_percent": 0.0,
        "skipped_sequence_count": 0,
        "skip_rate": 0.0,
        "skip_rate_percent": 0.0,
        "processed_frame_rate": 0.0,
        "processed_frame_rate_percent": 0.0,
        "skipped_frame_count": 0,
        "skipped_frame_rate": 0.0,
        "skipped_frame_rate_percent": 0.0,
        "skipped_available_frame_count": 0,
        "skipped_available_frame_rate": 0.0,
        "skipped_available_frame_rate_percent": 0.0,
        "skipped_planned_frame_count": 0,
        "skipped_planned_frame_rate": 0.0,
        "skipped_planned_frame_rate_percent": 0.0,
        "skipped_sequences": [],
        "per_sequence_rows": [],
        "per_sequence_rows_total": 0,
        "per_sequence_rows_included": 0,
        "per_sequence_rows_truncated": False,
        "per_sequence_rows_limit": args.limit_per_sequence_json,
        "sequence_runtimes": [],
        "aggregate_rows": [],
        "aggregate_summary": {},
        "method_extremes": None,
        "console_report_lines": [],
        "console_report_output": (
            str(args.console_report_output) if args.console_report_output else None
        ),
        "skip_reason_counts": {},
        "skip_reason_rates": {},
        "skip_reason_rates_percent": {},
        "skip_reason_frame_counts": {},
        "skip_reason_frame_rates": {},
        "skip_reason_frame_rates_percent": {},
        "skip_reason_available_frame_counts": {},
        "skip_reason_available_frame_rates": {},
        "skip_reason_available_frame_rates_percent": {},
        "skip_reason_planned_frame_counts": {},
        "skip_reason_planned_frame_rates": {},
        "skip_reason_planned_frame_rates_percent": {},
        "skip_reason_skipped_sequence_rates": {},
        "skip_reason_skipped_sequence_rates_percent": {},
        "skip_reason_skipped_frame_rates": {},
        "skip_reason_skipped_frame_rates_percent": {},
        "skip_reason_skipped_available_frame_rates": {},
        "skip_reason_skipped_available_frame_rates_percent": {},
        "skip_reason_skipped_planned_frame_rates": {},
        "skip_reason_skipped_planned_frame_rates_percent": {},
        "skip_reason_sequences": {},
        "skip_reason_sequence_details": {},
        "skip_reason_breakdown": {},
    }
    if subset_manifest_info:
        benchmark_manifest_base["subset_manifest"] = subset_manifest_info
    emit_manifest("benchmark", benchmark_manifest_base)
    per_sequence_rows: list[dict] = []
    all_rows: list[dict] = []
    aggregate: dict[str, dict[str, list[float]]] = {}
    total_frames = 0
    skipped_sequences: list[dict] = []
    skip_reason_counts: dict[str, int] = {}
    skip_reason_frame_counts: dict[str, int] = {}
    skip_reason_rates: dict[str, float] = {}
    skip_reason_frame_rates: dict[str, float] = {}
    skip_reason_available_frame_counts: dict[str, int] = {}
    skip_reason_planned_frame_counts: dict[str, int] = {}
    skip_reason_skipped_sequence_rates: dict[str, float] = {}
    skip_reason_skipped_frame_rates: dict[str, float] = {}
    skip_reason_skipped_available_frame_rates: dict[str, float] = {}
    skip_reason_skipped_planned_frame_rates: dict[str, float] = {}
    skip_reason_sequences: dict[str, list[str]] = {}
    skip_reason_sequence_details: dict[str, list[dict]] = {}
    sequence_runtimes: list[dict] = []
    observed_methods: list[str] = []
    report_lines: list[str] = []
    quick_schema_rows: list[dict] = []
    edge_attn_telemetry_handle = None
    edge_attn_telemetry_entries = 0
    edge_attn_telemetry_path = args.edge_attention_telemetry_jsonl
    if edge_attn_telemetry_path:
        telemetry_mode = "a" if args.edge_attention_telemetry_append else "w"
        edge_attn_telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        edge_attn_telemetry_handle = edge_attn_telemetry_path.open(
            telemetry_mode,
            encoding="utf-8",
        )
        print(
            "Edge-attention telemetry "
            f"{'appending' if args.edge_attention_telemetry_append else 'writing'} to "
            f"{edge_attn_telemetry_path}"
        )

    def report(line: str = "") -> None:
        print(line)
        report_lines.append(line)

    if auto_console_report_selected:
        report(f"Auto console report output: {args.console_report_output}")

    for sequence in dataset:
        seq_started_at = datetime.now()
        seq_stats, raw_metrics, frames_processed = evaluate_sequence(
            sequence,
            model,
            max_frames=max_frames,
            min_frames=min_frames_required,
            ema_decay=args.ema_decay,
            edge_attention_enabled=args.edge_attention_enabled,
            edge_attention_autogain=args.edge_attention_autogain,
            edge_attention_base_alpha=args.edge_attention_base_alpha,
            edge_attention_mix=args.edge_attention_mix,
            edge_attention_gain_range=args.edge_attention_gain_range,
            flow_cache_dir=args.flow_cache_dir,
            flow_cache_namespace=flow_cache_namespace,
            hair_metrics=args.enable_hair_metrics,
            hair_mask_mode=args.hair_mask_mode,
            hair_mask_threshold=args.hair_mask_threshold,
            hair_mask_min_pixels=args.hair_mask_min_pixels,
            hair_mask_blur=args.hair_mask_blur,
            band_metrics=args.enable_band_metrics,
            band_mask_mode=args.band_mask_mode,
            band_distance_pixels=args.band_distance_pixels,
            band_mask_min_pixels=args.band_mask_min_pixels,
            band_mask_blur=args.band_mask_blur,
        )
        seq_completed_at = datetime.now()
        seq_duration = (seq_completed_at - seq_started_at).total_seconds()
        throughput = (
            frames_processed / seq_duration if seq_duration and seq_duration > 0 else None
        )
        plan_entry = sequence_plan_lookup.get(sequence.name, {})
        planned_frames_for_sequence = int(plan_entry.get("planned_frames") or 0)
        frames_available_for_sequence = int(plan_entry.get("frame_count") or 0)
        skip_reason = None
        if not seq_stats:
            reason = (
                "insufficient_frames"
                if frames_processed < min_frames_required
                else "no_metrics"
            )
            skip_reason = reason
            skipped_sequences.append(
                {
                    "sequence": sequence.name,
                    "frames": frames_processed,
                    "reason": reason,
                    "frames_planned": planned_frames_for_sequence,
                    "frames_available": frames_available_for_sequence,
                    "min_frames_required": min_frames_required,
                }
            )
            skip_reason_counts[reason] = skip_reason_counts.get(reason, 0) + 1
            skip_reason_frame_counts[reason] = skip_reason_frame_counts.get(reason, 0) + int(
                frames_processed or 0
            )
            skip_reason_planned_frame_counts[reason] = (
                skip_reason_planned_frame_counts.get(reason, 0) + planned_frames_for_sequence
            )
            skip_reason_available_frame_counts[reason] = (
                skip_reason_available_frame_counts.get(reason, 0) + frames_available_for_sequence
            )
            skip_reason_sequences.setdefault(reason, []).append(sequence.name)
            skip_reason_sequence_details.setdefault(reason, []).append(
                {
                    "sequence": sequence.name,
                    "frames_attempted": int(frames_processed or 0),
                    "frames_planned": planned_frames_for_sequence,
                    "frames_available": frames_available_for_sequence,
                    "min_frames_required": min_frames_required,
                }
            )
            plural = "frame" if frames_processed == 1 else "frames"
            report(
                f"Skipping sequence '{sequence.name}' ({frames_processed} {plural}); "
                f"need at least {min_frames_required} frames for temporal deltas."
            )
        sequence_runtimes.append(
            {
                "sequence": sequence.name,
                "sequence_started_at": seq_started_at.isoformat(timespec="seconds"),
                "sequence_completed_at": seq_completed_at.isoformat(timespec="seconds"),
                "duration_seconds": seq_duration,
                "frames_available": frames_available_for_sequence,
                "frames_planned": planned_frames_for_sequence,
                "frames_processed": frames_processed,
                "throughput_fps": throughput,
                "skipped": skip_reason is not None,
                "reason": skip_reason,
                "min_frames_required": min_frames_required,
            }
        )
        if skip_reason:
            continue
        if edge_attn_telemetry_handle:
            ectss_row = next((row for row in seq_stats if row.get("method") == "ectss"), None)
            ectss_metrics = raw_metrics.get("ectss", {}) if raw_metrics else {}
            gain_trace = ectss_metrics.get("edge_attention_gain") or []
            if ectss_row:
                telemetry_entry = _build_edge_attention_telemetry_entry(
                    run_id=run_id,
                    dataset_label=dataset_label,
                    sequence_name=sequence.name,
                    sequence_index=sequence_index_lookup.get(sequence.name),
                    frames_processed=frames_processed,
                    frames_planned=planned_frames_for_sequence,
                    frames_available=frames_available_for_sequence,
                    throughput_fps=throughput,
                    metrics_row=ectss_row,
                    gain_trace=gain_trace,
                    config={
                        "enabled": args.edge_attention_enabled,
                        "autogain": args.edge_attention_autogain,
                        "base_alpha": args.edge_attention_base_alpha,
                        "mix": args.edge_attention_mix,
                        "gain_range": args.edge_attention_gain_range,
                    },
                )
                json.dump(telemetry_entry, edge_attn_telemetry_handle, sort_keys=True)
                edge_attn_telemetry_handle.write("\n")
                edge_attn_telemetry_handle.flush()
                edge_attn_telemetry_entries += 1
        total_frames += frames_processed
        for row in seq_stats:
            row["run_id"] = run_id
            row["notes"] = notes
            row["backend"] = args.backend
            row["providers"] = ", ".join(active_providers)
            row["dataset"] = dataset_label
            row["sequence_count"] = sequence_count
            row["frame_limit"] = frame_limit_label
            row["ema_decay"] = args.ema_decay
            row["edge_attention_enabled"] = args.edge_attention_enabled
            row["edge_attention_autogain"] = args.edge_attention_autogain
            row["edge_attention_base_alpha"] = args.edge_attention_base_alpha
            row["edge_attention_mix"] = args.edge_attention_mix
            row["edge_attention_gain_range"] = args.edge_attention_gain_range
            row["sample_count"] = args.sample_count
            row["sample_seed"] = args.sample_seed if args.sample_seed is not None else ""
            row["min_frames_required"] = min_frames_required
            frames_value = row.setdefault("frames", frames_processed)
            frames_planned = row.setdefault("frames_planned", planned_frames_for_sequence)
            frames_available = row.setdefault("frames_available", frames_available_for_sequence)
            if frames_value is None:
                frames_value = 0
            coverage_percent = ""
            try:
                if frames_planned and frames_planned > 0:
                    coverage_percent = 100.0 * (frames_value / frames_planned)
            except TypeError:
                coverage_percent = ""
            row.setdefault("coverage_percent", coverage_percent)
            row.update(subset_manifest_csv_fields)
            method_value = row.get("method")
            if (
                isinstance(method_value, str)
                and method_value
                and method_value not in observed_methods
            ):
                observed_methods.append(method_value)
            if args.quick_csv_output:
                sequence_name = row.get("sequence")
                sequence_index = sequence_index_lookup.get(sequence_name, "")
                frame_pairs = row.get("frame_pairs")
                if frame_pairs is None:
                    frame_pairs = row.get("deltas")
                frames_available = row.get("frames_available")
                frames_planned = row.get("frames_planned")
                coverage_percent = row.get("coverage_percent")
                quick_schema_rows.append(
                    {
                        "run_id": run_id,
                        "notes": notes,
                        "dataset": dataset_label,
                        "sequence": sequence_name,
                        "sequence_index": sequence_index,
                        "frames": row.get("frames"),
                        "frames_planned": frames_planned,
                        "frames_available": frames_available,
                        "coverage_percent": coverage_percent,
                        "sequence_count_total": sequence_count,
                        "frame_pairs": frame_pairs,
                        "model_type": args.backend,
                        "model_path": str(args.model),
                        "providers": ", ".join(active_providers) if active_providers else "n/a",
                        "input_size": input_size_label,
                        "downsample_ratio": args.downsample_ratio,
                        "method": row.get("method_label") or row.get("method"),
                        "ema_decay": args.ema_decay if row.get("method") == "ema" else "",
                        "fcd": row.get("FCD_mean"),
                        "hfte": row.get("HFTE_mean"),
                        "eoj": row.get("EOJ_mean"),
                        "fcd_p95": row.get("FCD_p95"),
                        "hfte_p95": row.get("HFTE_p95"),
                        "eoj_p95": row.get("EOJ_p95"),
                        "fcd_burst_ratio": row.get("FCD_burst_ratio"),
                        "hfte_burst_ratio": row.get("HFTE_burst_ratio"),
                        "eoj_burst_ratio": row.get("EOJ_burst_ratio"),
                        "phase": row.get("Phase_mean"),
                        "phase_p95": row.get("Phase_p95"),
                        "phase_burst_ratio": row.get("Phase_burst_ratio"),
                        "edge_fcd": row.get("EdgeFCD_mean"),
                        "edge_fcd_p95": row.get("EdgeFCD_p95"),
                        "edge_fcd_burst_ratio": row.get("EdgeFCD_burst_ratio"),
                        "edge_hfte": row.get("EdgeHFTE_mean"),
                        "edge_hfte_p95": row.get("EdgeHFTE_p95"),
                        "edge_hfte_burst_ratio": row.get("EdgeHFTE_burst_ratio"),
                        "occl_fcd": row.get("OcclFCD_mean"),
                        "occl_fcd_p95": row.get("OcclFCD_p95"),
                        "occl_fcd_burst_ratio": row.get("OcclFCD_burst_ratio"),
                        "occl_hfte": row.get("OcclHFTE_mean"),
                        "occl_hfte_p95": row.get("OcclHFTE_p95"),
                        "occl_hfte_burst_ratio": row.get("OcclHFTE_burst_ratio"),
                        "occl_eoj": row.get("OcclEOJ_mean"),
                        "occl_eoj_p95": row.get("OcclEOJ_p95"),
                        "occl_eoj_burst_ratio": row.get("OcclEOJ_burst_ratio"),
                        "occl_phase": row.get("OcclPhase_mean"),
                        "occl_phase_p95": row.get("OcclPhase_p95"),
                        "occl_phase_burst_ratio": row.get("OcclPhase_burst_ratio"),
                        "hair_fcd": row.get("HairFCD_mean"),
                        "hair_fcd_p95": row.get("HairFCD_p95"),
                        "hair_fcd_burst_ratio": row.get("HairFCD_burst_ratio"),
                        "hair_hfte": row.get("HairHFTE_mean"),
                        "hair_hfte_p95": row.get("HairHFTE_p95"),
                        "hair_hfte_burst_ratio": row.get("HairHFTE_burst_ratio"),
                        "hair_eoj": row.get("HairEOJ_mean"),
                        "hair_eoj_p95": row.get("HairEOJ_p95"),
                        "hair_eoj_burst_ratio": row.get("HairEOJ_burst_ratio"),
                        "hair_phase": row.get("HairPhase_mean"),
                        "hair_phase_p95": row.get("HairPhase_p95"),
                        "hair_phase_burst_ratio": row.get("HairPhase_burst_ratio"),
                        "band_fcd": row.get("BandFCD_mean"),
                        "band_fcd_p95": row.get("BandFCD_p95"),
                        "band_fcd_burst_ratio": row.get("BandFCD_burst_ratio"),
                        "band_hfte": row.get("BandHFTE_mean"),
                        "band_hfte_p95": row.get("BandHFTE_p95"),
                        "band_hfte_burst_ratio": row.get("BandHFTE_burst_ratio"),
                        "band_eoj": row.get("BandEOJ_mean"),
                        "band_eoj_p95": row.get("BandEOJ_p95"),
                        "band_eoj_burst_ratio": row.get("BandEOJ_burst_ratio"),
                        "band_phase": row.get("BandPhase_mean"),
                        "band_phase_p95": row.get("BandPhase_p95"),
                        "band_phase_burst_ratio": row.get("BandPhase_burst_ratio"),
                        "tail_gain_fcd_percent": row.get("TailGain_FCD_percent"),
                        "tail_gain_hfte_percent": row.get("TailGain_HFTE_percent"),
                        "tail_gain_eoj_percent": row.get("TailGain_EOJ_percent"),
                        "tail_gain_phase_percent": row.get("TailGain_Phase_percent"),
                        "tail_gain_edge_fcd_percent": row.get("TailGain_EdgeFCD_percent"),
                        "tail_gain_edge_hfte_percent": row.get("TailGain_EdgeHFTE_percent"),
                        "tail_gain_occl_fcd_percent": row.get("TailGain_OcclFCD_percent"),
                        "tail_gain_occl_hfte_percent": row.get("TailGain_OcclHFTE_percent"),
                        "tail_gain_occl_eoj_percent": row.get("TailGain_OcclEOJ_percent"),
                        "tail_gain_occl_phase_percent": row.get("TailGain_OcclPhase_percent"),
                        "tail_gain_hair_fcd_percent": row.get("TailGain_HairFCD_percent"),
                        "tail_gain_hair_hfte_percent": row.get("TailGain_HairHFTE_percent"),
                        "tail_gain_hair_eoj_percent": row.get("TailGain_HairEOJ_percent"),
                        "tail_gain_hair_phase_percent": row.get("TailGain_HairPhase_percent"),
                        "tail_gain_band_fcd_percent": row.get("TailGain_BandFCD_percent"),
                        "tail_gain_band_hfte_percent": row.get("TailGain_BandHFTE_percent"),
                        "tail_gain_band_eoj_percent": row.get("TailGain_BandEOJ_percent"),
                        "tail_gain_band_phase_percent": row.get("TailGain_BandPhase_percent"),
                        "edge_consistency_gain_percent": row.get("EdgeConsistencyGain_percent"),
                        "edge_attention_gain_mean": row.get("EdgeAttnGain_mean"),
                        "edge_attention_gain_std": row.get("EdgeAttnGain_std"),
                        "edge_attention_gain_min": row.get("EdgeAttnGain_min"),
                        "edge_attention_gain_max": row.get("EdgeAttnGain_max"),
                        "edge_attention_gain_last": row.get("EdgeAttnGain_last"),
                        "edge_attention_gain_dev_mean": row.get("EdgeAttnGain_dev_mean"),
                        "edge_attention_gain_dev_p95": row.get("EdgeAttnGain_dev_p95"),
                        "edge_attention_gain_active_rate": row.get(
                            "EdgeAttnGain_active_rate"
                        ),
                    }
                )
        per_sequence_rows.extend(seq_stats)
        all_rows.extend(seq_stats)
        for method_name, metrics in raw_metrics.items():
            bucket = aggregate.setdefault(
                method_name,
                {
                    "fcd": [],
                    "hfte": [],
                    "eoj": [],
                    "edge_fcd": [],
                    "edge_hfte": [],
                    "occl_fcd": [],
                    "occl_hfte": [],
                    "occl_eoj": [],
                    "hair_fcd": [],
                    "hair_hfte": [],
                    "hair_eoj": [],
                    "band_fcd": [],
                    "band_hfte": [],
                    "band_eoj": [],
                    "phase": [],
                    "occl_phase": [],
                    "hair_phase": [],
                    "band_phase": [],
                    "edge_attention_gain": [],
                },
            )
            bucket["fcd"].extend(metrics.get("fcd", []))
            bucket["hfte"].extend(metrics.get("hfte", []))
            bucket["eoj"].extend(metrics.get("eoj", []))
            bucket["edge_fcd"].extend(metrics.get("edge_fcd", []))
            bucket["edge_hfte"].extend(metrics.get("edge_hfte", []))
            bucket["occl_fcd"].extend(metrics.get("occl_fcd", []))
            bucket["occl_hfte"].extend(metrics.get("occl_hfte", []))
            bucket["occl_eoj"].extend(metrics.get("occl_eoj", []))
            bucket["hair_fcd"].extend(metrics.get("hair_fcd", []))
            bucket["hair_hfte"].extend(metrics.get("hair_hfte", []))
            bucket["hair_eoj"].extend(metrics.get("hair_eoj", []))
            bucket["band_fcd"].extend(metrics.get("band_fcd", []))
            bucket["band_hfte"].extend(metrics.get("band_hfte", []))
            bucket["band_eoj"].extend(metrics.get("band_eoj", []))
            bucket["phase"].extend(metrics.get("phase", []))
            bucket["occl_phase"].extend(metrics.get("occl_phase", []))
            bucket["hair_phase"].extend(metrics.get("hair_phase", []))
            bucket["band_phase"].extend(metrics.get("band_phase", []))
            bucket["edge_attention_gain"].extend(metrics.get("edge_attention_gain", []))

    if edge_attn_telemetry_handle:
        edge_attn_telemetry_handle.close()
        report(
            f"Edge-attention telemetry entries saved: {edge_attn_telemetry_entries} "
            f"-> {edge_attn_telemetry_path}"
        )

    skipped_sequence_count = len(skipped_sequences)
    if skipped_sequences:
        skipped_sequences = sorted(
            skipped_sequences,
            key=lambda entry: (
                entry.get("sequence") or "",
                entry.get("reason") or "",
                int(entry.get("frames") or 0),
            ),
        )
    skipped_frame_count = sum(int(entry.get("frames", 0) or 0) for entry in skipped_sequences)
    skipped_available_frame_count = sum(skip_reason_available_frame_counts.values())
    skipped_planned_frame_count = sum(skip_reason_planned_frame_counts.values())
    processed_sequences = sequence_count - skipped_sequence_count
    skip_rate = (
        skipped_sequence_count / sequence_count if sequence_count else 0.0
    )
    processed_sequence_rate = (
        processed_sequences / sequence_count if sequence_count else 0.0
    )
    processed_frame_rate = (
        total_frames / total_planned_frames if total_planned_frames else 0.0
    )
    processed_available_frame_rate = (
        total_frames / total_available_frames if total_available_frames else 0.0
    )
    skipped_frame_rate = (
        skipped_frame_count / total_planned_frames if total_planned_frames else 0.0
    )
    skipped_available_frame_rate = (
        skipped_available_frame_count / total_available_frames if total_available_frames else 0.0
    )
    skipped_planned_frame_rate = (
        skipped_planned_frame_count / total_planned_frames if total_planned_frames else 0.0
    )
    skip_rate_percent = skip_rate * 100.0
    processed_sequence_rate_percent = processed_sequence_rate * 100.0
    processed_frame_rate_percent = processed_frame_rate * 100.0
    processed_available_frame_rate_percent = processed_available_frame_rate * 100.0
    skipped_frame_rate_percent = skipped_frame_rate * 100.0
    skipped_available_frame_rate_percent = skipped_available_frame_rate * 100.0
    skipped_planned_frame_rate_percent = skipped_planned_frame_rate * 100.0
    providers_label = ", ".join(active_providers) if active_providers else "n/a"
    report("=== BENCHMARK SUMMARY ===")
    report(f"Run ID: {run_id}")
    report(f"Dataset: {dataset_label}")
    report(f"Model: {args.backend} ({args.model})")
    report(f"Providers: {providers_label}")
    report(
        f"Sequences processed: {processed_sequences}/{sequence_count} "
        f"(skipped {skipped_sequence_count}; skip rate: {skip_rate_percent:.1f}%)"
    )
    report(
        f"Processed-sequence coverage: {processed_sequence_rate_percent:.1f}% of requested sequences"
    )
    report(
        f"Frames processed: {total_frames}/{total_planned_frames} planned "
        f"(frame limit: {frame_limit_label}, min frames: {min_frames_required})"
    )
    if total_planned_frames:
        report(
            f"Processed-frame coverage: {processed_frame_rate_percent:.1f}% "
            "of planned frames executed"
        )
    if total_available_frames:
        report(
            "Processed-available coverage: "
            f"{processed_available_frame_rate_percent:.1f}% of available frames executed"
        )
    if total_planned_frames:
        report(
            "Frames skipped (below thresholds): "
            f"{skipped_frame_count} ({skipped_frame_rate_percent:.1f}% of planned frames)"
        )
    else:
        report(f"Frames skipped (below thresholds): {skipped_frame_count}")
    if skipped_planned_frame_count:
        if total_planned_frames:
            report(
                "Planned frames tied to skipped sequences: "
                f"{skipped_planned_frame_count} "
                f"({skipped_planned_frame_rate_percent:.1f}% of planned frames)"
            )
        else:
            report(
                "Planned frames tied to skipped sequences: "
                f"{skipped_planned_frame_count}"
            )
    if skipped_available_frame_count:
        if total_available_frames:
            report(
                "Available frames tied to skipped sequences: "
                f"{skipped_available_frame_count} "
                f"({skipped_available_frame_rate_percent:.1f}% of available frames)"
            )
        else:
            report(
                "Available frames tied to skipped sequences: "
                f"{skipped_available_frame_count}"
            )
    report(f"Benchmark started at: {benchmark_started_at_iso}")
    if fail_on_skip_enabled:
        if guard_monitors_filtered_reasons:
            guard_summary = f"enabled for reasons: {', '.join(fail_on_skip_reasons)}"
        elif guard_monitors_all_skips:
            guard_summary = "enabled (any skip)"
        else:
            guard_summary = "enabled"
        report(f"Fail-on-skip guard: {guard_summary}")
    report()
    report("=== AGGREGATE RESULTS ===")
    report()
    aggregate_rows: list[dict] = []
    ordered_aggregate_methods: list[str] = sorted(
        set(observed_methods) | set(aggregate.keys())
    )
    aggregate_per_frame_metrics = aggregate.get("per_frame") or {}
    aggregate_tail_reference = {
        "FCD_p95": _compute_percentile(aggregate_per_frame_metrics.get("fcd", []), 95.0),
        "HFTE_p95": _compute_percentile(aggregate_per_frame_metrics.get("hfte", []), 95.0),
        "EOJ_p95": _compute_percentile(aggregate_per_frame_metrics.get("eoj", []), 95.0),
        "EdgeFCD_p95": _compute_percentile(aggregate_per_frame_metrics.get("edge_fcd", []), 95.0),
        "EdgeHFTE_p95": _compute_percentile(aggregate_per_frame_metrics.get("edge_hfte", []), 95.0),
        "OcclFCD_p95": _compute_percentile(aggregate_per_frame_metrics.get("occl_fcd", []), 95.0),
        "OcclHFTE_p95": _compute_percentile(aggregate_per_frame_metrics.get("occl_hfte", []), 95.0),
        "OcclEOJ_p95": _compute_percentile(aggregate_per_frame_metrics.get("occl_eoj", []), 95.0),
        "Phase_p95": _compute_percentile(aggregate_per_frame_metrics.get("phase", []), 95.0),
        "OcclPhase_p95": _compute_percentile(aggregate_per_frame_metrics.get("occl_phase", []), 95.0),
    }
    if args.enable_hair_metrics:
        aggregate_tail_reference.update(
            {
                "HairFCD_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("hair_fcd", []),
                    95.0,
                ),
                "HairHFTE_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("hair_hfte", []),
                    95.0,
                ),
                "HairEOJ_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("hair_eoj", []),
                    95.0,
                ),
                "HairPhase_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("hair_phase", []),
                    95.0,
                ),
            }
        )
    if args.enable_band_metrics:
        aggregate_tail_reference.update(
            {
                "BandFCD_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("band_fcd", []),
                    95.0,
                ),
                "BandHFTE_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("band_hfte", []),
                    95.0,
                ),
                "BandEOJ_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("band_eoj", []),
                    95.0,
                ),
                "BandPhase_p95": _compute_percentile(
                    aggregate_per_frame_metrics.get("band_phase", []),
                    95.0,
                ),
            }
        )
    for method_name in ordered_aggregate_methods:
        method_metrics = aggregate.get(method_name)
        if not method_metrics:
            continue
        fcd_vals = method_metrics["fcd"]
        hfte_vals = method_metrics["hfte"]
        eoj_vals = method_metrics.get("eoj", [])
        edge_vals = method_metrics["edge_fcd"]
        edge_hfte_vals = method_metrics.get("edge_hfte", [])
        occl_fcd_vals = method_metrics.get("occl_fcd", [])
        occl_hfte_vals = method_metrics.get("occl_hfte", [])
        occl_eoj_vals = method_metrics.get("occl_eoj", [])
        phase_vals = method_metrics.get("phase", [])
        occl_phase_vals = method_metrics.get("occl_phase", [])
        hair_vals = method_metrics.get("hair_fcd", [])
        hair_hfte_vals = method_metrics.get("hair_hfte", [])
        hair_phase_vals = method_metrics.get("hair_phase", [])
        hair_eoj_vals = method_metrics.get("hair_eoj", [])
        band_vals = method_metrics.get("band_fcd", [])
        band_hfte_vals = method_metrics.get("band_hfte", [])
        band_phase_vals = method_metrics.get("band_phase", [])
        band_eoj_vals = method_metrics.get("band_eoj", [])
        edge_attn_gain_vals = method_metrics.get("edge_attention_gain", [])

        fcd_mean = np.mean(fcd_vals) if fcd_vals else float("nan")
        fcd_std = np.std(fcd_vals) if fcd_vals else float("nan")
        fcd_p95 = _compute_percentile(fcd_vals, 95.0)
        fcd_burst_ratio = _compute_burst_ratio(fcd_p95, fcd_mean)
        hfte_mean = np.mean(hfte_vals) if hfte_vals else float("nan")
        hfte_std = np.std(hfte_vals) if hfte_vals else float("nan")
        hfte_p95 = _compute_percentile(hfte_vals, 95.0)
        hfte_burst_ratio = _compute_burst_ratio(hfte_p95, hfte_mean)
        eoj_mean = np.mean(eoj_vals) if eoj_vals else float("nan")
        eoj_std = np.std(eoj_vals) if eoj_vals else float("nan")
        eoj_p95 = _compute_percentile(eoj_vals, 95.0)
        eoj_burst_ratio = _compute_burst_ratio(eoj_p95, eoj_mean)
        edge_mean = np.mean(edge_vals) if edge_vals else float("nan")
        edge_std = np.std(edge_vals) if edge_vals else float("nan")
        edge_p95 = _compute_percentile(edge_vals, 95.0)
        edge_burst_ratio = _compute_burst_ratio(edge_p95, edge_mean)
        edge_hfte_mean = np.mean(edge_hfte_vals) if edge_hfte_vals else float("nan")
        edge_hfte_std = np.std(edge_hfte_vals) if edge_hfte_vals else float("nan")
        edge_hfte_p95 = _compute_percentile(edge_hfte_vals, 95.0)
        edge_hfte_burst_ratio = _compute_burst_ratio(edge_hfte_p95, edge_hfte_mean)
        occl_fcd_mean = np.mean(occl_fcd_vals) if occl_fcd_vals else float("nan")
        occl_fcd_std = np.std(occl_fcd_vals) if occl_fcd_vals else float("nan")
        occl_fcd_p95 = _compute_percentile(occl_fcd_vals, 95.0)
        occl_fcd_burst_ratio = _compute_burst_ratio(occl_fcd_p95, occl_fcd_mean)
        occl_hfte_mean = np.mean(occl_hfte_vals) if occl_hfte_vals else float("nan")
        occl_hfte_std = np.std(occl_hfte_vals) if occl_hfte_vals else float("nan")
        occl_hfte_p95 = _compute_percentile(occl_hfte_vals, 95.0)
        occl_hfte_burst_ratio = _compute_burst_ratio(occl_hfte_p95, occl_hfte_mean)
        occl_eoj_mean = np.mean(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_std = np.std(occl_eoj_vals) if occl_eoj_vals else float("nan")
        occl_eoj_p95 = _compute_percentile(occl_eoj_vals, 95.0)
        occl_eoj_burst_ratio = _compute_burst_ratio(occl_eoj_p95, occl_eoj_mean)
        phase_mean = np.mean(phase_vals) if phase_vals else float("nan")
        phase_std = np.std(phase_vals) if phase_vals else float("nan")
        phase_p95 = _compute_percentile(phase_vals, 95.0)
        phase_burst_ratio = _compute_burst_ratio(phase_p95, phase_mean)
        occl_phase_mean = np.mean(occl_phase_vals) if occl_phase_vals else float("nan")
        occl_phase_std = np.std(occl_phase_vals) if occl_phase_vals else float("nan")
        occl_phase_p95 = _compute_percentile(occl_phase_vals, 95.0)
        occl_phase_burst_ratio = _compute_burst_ratio(occl_phase_p95, occl_phase_mean)
        if args.enable_hair_metrics:
            hair_mean = np.mean(hair_vals) if hair_vals else float("nan")
            hair_std = np.std(hair_vals) if hair_vals else float("nan")
            hair_p95 = _compute_percentile(hair_vals, 95.0)
            hair_burst_ratio = _compute_burst_ratio(hair_p95, hair_mean)
            hair_hfte_mean = np.mean(hair_hfte_vals) if hair_hfte_vals else float("nan")
            hair_hfte_std = np.std(hair_hfte_vals) if hair_hfte_vals else float("nan")
            hair_hfte_p95 = _compute_percentile(hair_hfte_vals, 95.0)
            hair_hfte_burst_ratio = _compute_burst_ratio(hair_hfte_p95, hair_hfte_mean)
            hair_eoj_mean = np.mean(hair_eoj_vals) if hair_eoj_vals else float("nan")
            hair_eoj_std = np.std(hair_eoj_vals) if hair_eoj_vals else float("nan")
            hair_eoj_p95 = _compute_percentile(hair_eoj_vals, 95.0)
            hair_eoj_burst_ratio = _compute_burst_ratio(hair_eoj_p95, hair_eoj_mean)
            hair_phase_mean = np.mean(hair_phase_vals) if hair_phase_vals else float("nan")
            hair_phase_std = np.std(hair_phase_vals) if hair_phase_vals else float("nan")
            hair_phase_p95 = _compute_percentile(hair_phase_vals, 95.0)
            hair_phase_burst_ratio = _compute_burst_ratio(hair_phase_p95, hair_phase_mean)
        else:
            hair_mean = float("nan")
            hair_std = float("nan")
            hair_p95 = float("nan")
            hair_burst_ratio = float("nan")
            hair_hfte_mean = float("nan")
            hair_hfte_std = float("nan")
            hair_hfte_p95 = float("nan")
            hair_hfte_burst_ratio = float("nan")
            hair_eoj_mean = float("nan")
            hair_eoj_std = float("nan")
            hair_eoj_p95 = float("nan")
            hair_eoj_burst_ratio = float("nan")
            hair_phase_mean = float("nan")
            hair_phase_std = float("nan")
            hair_phase_p95 = float("nan")
            hair_phase_burst_ratio = float("nan")
        if args.enable_band_metrics:
            band_mean = np.mean(band_vals) if band_vals else float("nan")
            band_std = np.std(band_vals) if band_vals else float("nan")
            band_p95 = _compute_percentile(band_vals, 95.0)
            band_burst_ratio = _compute_burst_ratio(band_p95, band_mean)
            band_hfte_mean = np.mean(band_hfte_vals) if band_hfte_vals else float("nan")
            band_hfte_std = np.std(band_hfte_vals) if band_hfte_vals else float("nan")
            band_hfte_p95 = _compute_percentile(band_hfte_vals, 95.0)
            band_hfte_burst_ratio = _compute_burst_ratio(band_hfte_p95, band_hfte_mean)
            band_eoj_mean = np.mean(band_eoj_vals) if band_eoj_vals else float("nan")
            band_eoj_std = np.std(band_eoj_vals) if band_eoj_vals else float("nan")
            band_eoj_p95 = _compute_percentile(band_eoj_vals, 95.0)
            band_eoj_burst_ratio = _compute_burst_ratio(band_eoj_p95, band_eoj_mean)
            band_phase_mean = np.mean(band_phase_vals) if band_phase_vals else float("nan")
            band_phase_std = np.std(band_phase_vals) if band_phase_vals else float("nan")
            band_phase_p95 = _compute_percentile(band_phase_vals, 95.0)
            band_phase_burst_ratio = _compute_burst_ratio(band_phase_p95, band_phase_mean)
        else:
            band_mean = float("nan")
            band_std = float("nan")
            band_p95 = float("nan")
            band_burst_ratio = float("nan")
            band_hfte_mean = float("nan")
            band_hfte_std = float("nan")
            band_hfte_p95 = float("nan")
            band_hfte_burst_ratio = float("nan")
            band_eoj_mean = float("nan")
            band_eoj_std = float("nan")
            band_eoj_p95 = float("nan")
            band_eoj_burst_ratio = float("nan")
            band_phase_mean = float("nan")
            band_phase_std = float("nan")
            band_phase_p95 = float("nan")
            band_phase_burst_ratio = float("nan")
        if edge_attn_gain_vals:
            edge_attn_gain_arr = np.asarray(edge_attn_gain_vals, dtype=np.float32)
            edge_attn_gain_mean = float(np.mean(edge_attn_gain_arr))
            edge_attn_gain_std = float(np.std(edge_attn_gain_arr))
            edge_attn_gain_min = float(np.min(edge_attn_gain_arr))
            edge_attn_gain_max = float(np.max(edge_attn_gain_arr))
            edge_attn_gain_last = float(edge_attn_gain_arr[-1])
            edge_attn_gain_abs_dev = np.abs(edge_attn_gain_arr - 1.0)
            edge_attn_gain_dev_mean = float(np.mean(edge_attn_gain_abs_dev))
            edge_attn_gain_dev_p95 = _compute_percentile(
                edge_attn_gain_abs_dev.tolist(),
                95.0,
            )
            edge_attn_gain_active_rate = float(
                np.mean(edge_attn_gain_abs_dev >= EDGE_ATTENTION_GAIN_ACTIVE_DELTA)
            )
        else:
            edge_attn_gain_mean = float("nan")
            edge_attn_gain_std = float("nan")
            edge_attn_gain_min = float("nan")
            edge_attn_gain_max = float("nan")
            edge_attn_gain_last = float("nan")
            edge_attn_gain_dev_mean = float("nan")
            edge_attn_gain_dev_p95 = float("nan")
            edge_attn_gain_active_rate = float("nan")

        frame_pairs = len(fcd_vals)
        if method_name == "per_frame":
            tail_gain_fcd = 0.0
            tail_gain_hfte = 0.0
            tail_gain_eoj = 0.0
            tail_gain_edge_fcd = 0.0
            tail_gain_edge_hfte = 0.0
            tail_gain_occl_fcd = 0.0
            tail_gain_occl_hfte = 0.0
            tail_gain_occl_eoj = 0.0
            tail_gain_phase = 0.0
            tail_gain_occl_phase = 0.0
            tail_gain_hair_fcd = 0.0 if args.enable_hair_metrics else float("nan")
            tail_gain_hair_hfte = 0.0 if args.enable_hair_metrics else float("nan")
            tail_gain_hair_eoj = 0.0 if args.enable_hair_metrics else float("nan")
            tail_gain_hair_phase = 0.0 if args.enable_hair_metrics else float("nan")
            tail_gain_band_fcd = 0.0 if args.enable_band_metrics else float("nan")
            tail_gain_band_hfte = 0.0 if args.enable_band_metrics else float("nan")
            tail_gain_band_eoj = 0.0 if args.enable_band_metrics else float("nan")
            tail_gain_band_phase = 0.0 if args.enable_band_metrics else float("nan")
        else:
            tail_gain_fcd = _compute_tail_gain_percent(
                aggregate_tail_reference["FCD_p95"],
                fcd_p95,
            )
            tail_gain_hfte = _compute_tail_gain_percent(
                aggregate_tail_reference["HFTE_p95"],
                hfte_p95,
            )
            tail_gain_eoj = _compute_tail_gain_percent(
                aggregate_tail_reference["EOJ_p95"],
                eoj_p95,
            )
            tail_gain_edge_fcd = _compute_tail_gain_percent(
                aggregate_tail_reference["EdgeFCD_p95"],
                edge_p95,
            )
            tail_gain_edge_hfte = _compute_tail_gain_percent(
                aggregate_tail_reference["EdgeHFTE_p95"],
                edge_hfte_p95,
            )
            tail_gain_occl_fcd = _compute_tail_gain_percent(
                aggregate_tail_reference["OcclFCD_p95"],
                occl_fcd_p95,
            )
            tail_gain_occl_hfte = _compute_tail_gain_percent(
                aggregate_tail_reference["OcclHFTE_p95"],
                occl_hfte_p95,
            )
            tail_gain_occl_eoj = _compute_tail_gain_percent(
                aggregate_tail_reference["OcclEOJ_p95"],
                occl_eoj_p95,
            )
            tail_gain_phase = _compute_tail_gain_percent(
                aggregate_tail_reference["Phase_p95"],
                phase_p95,
            )
            tail_gain_occl_phase = _compute_tail_gain_percent(
                aggregate_tail_reference["OcclPhase_p95"],
                occl_phase_p95,
            )
            if args.enable_hair_metrics:
                tail_gain_hair_fcd = _compute_tail_gain_percent(
                    aggregate_tail_reference["HairFCD_p95"],
                    hair_p95,
                )
                tail_gain_hair_hfte = _compute_tail_gain_percent(
                    aggregate_tail_reference["HairHFTE_p95"],
                    hair_hfte_p95,
                )
                tail_gain_hair_eoj = _compute_tail_gain_percent(
                    aggregate_tail_reference["HairEOJ_p95"],
                    hair_eoj_p95,
                )
                tail_gain_hair_phase = _compute_tail_gain_percent(
                    aggregate_tail_reference["HairPhase_p95"],
                    hair_phase_p95,
                )
            else:
                tail_gain_hair_fcd = float("nan")
                tail_gain_hair_hfte = float("nan")
                tail_gain_hair_eoj = float("nan")
                tail_gain_hair_phase = float("nan")
            if args.enable_band_metrics:
                tail_gain_band_fcd = _compute_tail_gain_percent(
                    aggregate_tail_reference["BandFCD_p95"],
                    band_p95,
                )
                tail_gain_band_hfte = _compute_tail_gain_percent(
                    aggregate_tail_reference["BandHFTE_p95"],
                    band_hfte_p95,
                )
                tail_gain_band_eoj = _compute_tail_gain_percent(
                    aggregate_tail_reference["BandEOJ_p95"],
                    band_eoj_p95,
                )
                tail_gain_band_phase = _compute_tail_gain_percent(
                    aggregate_tail_reference["BandPhase_p95"],
                    band_phase_p95,
                )
            else:
                tail_gain_band_fcd = float("nan")
                tail_gain_band_hfte = float("nan")
                tail_gain_band_eoj = float("nan")
                tail_gain_band_phase = float("nan")

        edge_consistency_gain = _mean_of_finite(
            [
                tail_gain_edge_fcd,
                tail_gain_edge_hfte,
                tail_gain_occl_fcd,
                tail_gain_occl_hfte,
            ]
        )

        label = _format_method_label(method_name, args.ema_decay)
        aggregate_row = {
            "run_id": run_id,
            "notes": notes,
            "backend": args.backend,
            "providers": ", ".join(active_providers),
            "dataset": dataset_label,
            "sequence_count": sequence_count,
            "frame_limit": frame_limit_label,
            "ema_decay": args.ema_decay,
            "edge_attention_enabled": args.edge_attention_enabled,
            "edge_attention_autogain": args.edge_attention_autogain,
            "edge_attention_base_alpha": args.edge_attention_base_alpha,
            "edge_attention_mix": args.edge_attention_mix,
            "edge_attention_gain_range": args.edge_attention_gain_range,
            "edge_attention_telemetry_jsonl": (
                str(args.edge_attention_telemetry_jsonl) if args.edge_attention_telemetry_jsonl else None
            ),
            "edge_attention_telemetry_append": args.edge_attention_telemetry_append,
            "edge_attention_telemetry_entries": edge_attn_telemetry_entries,
            "sample_count": args.sample_count,
            "sample_seed": args.sample_seed if args.sample_seed is not None else "",
            "min_frames_required": min_frames_required,
            "sequence": "ALL",
            "method": method_name,
            "method_label": label,
            "FCD_mean": fcd_mean,
            "FCD_std": fcd_std,
            "FCD_p95": fcd_p95,
                "FCD_burst_ratio": fcd_burst_ratio,
                "HFTE_mean": hfte_mean,
                "HFTE_std": hfte_std,
                "HFTE_p95": hfte_p95,
                "HFTE_burst_ratio": hfte_burst_ratio,
                "EOJ_mean": eoj_mean,
                "EOJ_std": eoj_std,
                "EOJ_p95": eoj_p95,
                "EOJ_burst_ratio": eoj_burst_ratio,
                "Phase_mean": phase_mean,
            "Phase_std": phase_std,
            "Phase_p95": phase_p95,
            "Phase_burst_ratio": phase_burst_ratio,
            "EdgeFCD_mean": edge_mean,
            "EdgeFCD_std": edge_std,
            "EdgeFCD_p95": edge_p95,
            "EdgeFCD_burst_ratio": edge_burst_ratio,
            "EdgeHFTE_mean": edge_hfte_mean,
            "EdgeHFTE_std": edge_hfte_std,
            "EdgeHFTE_p95": edge_hfte_p95,
            "EdgeHFTE_burst_ratio": edge_hfte_burst_ratio,
            "OcclFCD_mean": occl_fcd_mean,
            "OcclFCD_std": occl_fcd_std,
            "OcclFCD_p95": occl_fcd_p95,
            "OcclFCD_burst_ratio": occl_fcd_burst_ratio,
                "OcclHFTE_mean": occl_hfte_mean,
                "OcclHFTE_std": occl_hfte_std,
                "OcclHFTE_p95": occl_hfte_p95,
                "OcclHFTE_burst_ratio": occl_hfte_burst_ratio,
                "OcclEOJ_mean": occl_eoj_mean,
                "OcclEOJ_std": occl_eoj_std,
                "OcclEOJ_p95": occl_eoj_p95,
                "OcclEOJ_burst_ratio": occl_eoj_burst_ratio,
                "OcclPhase_mean": occl_phase_mean,
            "OcclPhase_std": occl_phase_std,
            "OcclPhase_p95": occl_phase_p95,
            "OcclPhase_burst_ratio": occl_phase_burst_ratio,
            "HairFCD_mean": hair_mean,
            "HairFCD_std": hair_std,
            "HairFCD_p95": hair_p95,
            "HairFCD_burst_ratio": hair_burst_ratio,
                "HairHFTE_mean": hair_hfte_mean,
                "HairHFTE_std": hair_hfte_std,
                "HairHFTE_p95": hair_hfte_p95,
                "HairHFTE_burst_ratio": hair_hfte_burst_ratio,
                "HairEOJ_mean": hair_eoj_mean,
                "HairEOJ_std": hair_eoj_std,
                "HairEOJ_p95": hair_eoj_p95,
                "HairEOJ_burst_ratio": hair_eoj_burst_ratio,
                "HairPhase_mean": hair_phase_mean,
            "HairPhase_std": hair_phase_std,
            "HairPhase_p95": hair_phase_p95,
            "HairPhase_burst_ratio": hair_phase_burst_ratio,
            "BandFCD_mean": band_mean,
            "BandFCD_std": band_std,
            "BandFCD_p95": band_p95,
            "BandFCD_burst_ratio": band_burst_ratio,
                "BandHFTE_mean": band_hfte_mean,
                "BandHFTE_std": band_hfte_std,
                "BandHFTE_p95": band_hfte_p95,
                "BandHFTE_burst_ratio": band_hfte_burst_ratio,
            "BandEOJ_mean": band_eoj_mean,
            "BandEOJ_std": band_eoj_std,
            "BandEOJ_p95": band_eoj_p95,
            "BandEOJ_burst_ratio": band_eoj_burst_ratio,
            "BandPhase_mean": band_phase_mean,
            "BandPhase_std": band_phase_std,
            "BandPhase_p95": band_phase_p95,
            "BandPhase_burst_ratio": band_phase_burst_ratio,
            "EdgeAttnGain_mean": edge_attn_gain_mean,
            "EdgeAttnGain_std": edge_attn_gain_std,
            "EdgeAttnGain_min": edge_attn_gain_min,
            "EdgeAttnGain_max": edge_attn_gain_max,
            "EdgeAttnGain_last": edge_attn_gain_last,
            "EdgeAttnGain_dev_mean": edge_attn_gain_dev_mean,
            "EdgeAttnGain_dev_p95": edge_attn_gain_dev_p95,
            "EdgeAttnGain_active_rate": edge_attn_gain_active_rate,
            "TailGain_FCD_percent": tail_gain_fcd,
            "TailGain_HFTE_percent": tail_gain_hfte,
            "TailGain_EOJ_percent": tail_gain_eoj,
                "TailGain_Phase_percent": tail_gain_phase,
                "TailGain_EdgeFCD_percent": tail_gain_edge_fcd,
                "TailGain_EdgeHFTE_percent": tail_gain_edge_hfte,
                "TailGain_OcclFCD_percent": tail_gain_occl_fcd,
                "TailGain_OcclHFTE_percent": tail_gain_occl_hfte,
                "TailGain_OcclEOJ_percent": tail_gain_occl_eoj,
                "TailGain_OcclPhase_percent": tail_gain_occl_phase,
                "TailGain_HairFCD_percent": tail_gain_hair_fcd,
                "TailGain_HairHFTE_percent": tail_gain_hair_hfte,
                "TailGain_HairEOJ_percent": tail_gain_hair_eoj,
                "TailGain_HairPhase_percent": tail_gain_hair_phase,
                "TailGain_BandFCD_percent": tail_gain_band_fcd,
                "TailGain_BandHFTE_percent": tail_gain_band_hfte,
                "TailGain_BandEOJ_percent": tail_gain_band_eoj,
                "TailGain_BandPhase_percent": tail_gain_band_phase,
                "EdgeConsistencyGain_percent": edge_consistency_gain,
            "frames": total_frames,
            "deltas": frame_pairs,
            "frame_pairs": frame_pairs,
        }
        aggregate_row.update(subset_manifest_csv_fields)
        aggregate_rows.append(aggregate_row)

        report(f"{label:12s}:")
        report(f"  FCD:  {fcd_mean:.6f} ± {fcd_std:.6f}  (lower is better)")
        report(f"  HFTE: {hfte_mean:.6f} ± {hfte_std:.6f}  (lower is better)")
        report(f"  EOJ:  {eoj_mean:.6f} ± {eoj_std:.6f}  (lower is better)")
        report(f"  Phase: {phase_mean:.6f} ± {phase_std:.6f}  (lower is better)")
        report(f"  EdgeFCD: {edge_mean:.6f} ± {edge_std:.6f}  (lower is better)")
        report(f"  EdgeHFTE: {edge_hfte_mean:.6f} ± {edge_hfte_std:.6f}  (lower is better)")
        report(f"  OcclFCD: {occl_fcd_mean:.6f} ± {occl_fcd_std:.6f}  (lower is better)")
        report(f"  OcclHFTE: {occl_hfte_mean:.6f} ± {occl_hfte_std:.6f}  (lower is better)")
        report(f"  OcclEOJ: {occl_eoj_mean:.6f} ± {occl_eoj_std:.6f}  (lower is better)")
        report(f"  OcclPhase: {occl_phase_mean:.6f} ± {occl_phase_std:.6f}  (lower is better)")
        if args.enable_hair_metrics:
            report(f"  HairFCD: {hair_mean:.6f} ± {hair_std:.6f}  (lower is better)")
            report(f"  HairHFTE: {hair_hfte_mean:.6f} ± {hair_hfte_std:.6f}  (lower is better)")
            report(f"  HairEOJ: {hair_eoj_mean:.6f} ± {hair_eoj_std:.6f}  (lower is better)")
            report(f"  HairPhase: {hair_phase_mean:.6f} ± {hair_phase_std:.6f}  (lower is better)")
        if args.enable_band_metrics:
            report(f"  BandFCD: {band_mean:.6f} ± {band_std:.6f}  (lower is better)")
            report(f"  BandHFTE: {band_hfte_mean:.6f} ± {band_hfte_std:.6f}  (lower is better)")
            report(f"  BandEOJ: {band_eoj_mean:.6f} ± {band_eoj_std:.6f}  (lower is better)")
            report(f"  BandPhase: {band_phase_mean:.6f} ± {band_phase_std:.6f}  (lower is better)")
        report(
            "    Tail95 FCD/HFTE/EOJ/Phase: "
            f"{fcd_p95:.6f} / {hfte_p95:.6f} / {eoj_p95:.6f} / {phase_p95:.6f} "
            f"(burst {fcd_burst_ratio:.2f}x / {hfte_burst_ratio:.2f}x / "
            f"{eoj_burst_ratio:.2f}x / {phase_burst_ratio:.2f}x)"
        )
        report(
            f"    Tail95 EdgeFCD: {edge_p95:.6f} (burst {edge_burst_ratio:.2f}x)"
        )
        report(
            f"    Tail95 EdgeHFTE: {edge_hfte_p95:.6f} (burst {edge_hfte_burst_ratio:.2f}x)"
        )
        report(
            "    Tail95 OcclFCD/OcclHFTE/OcclEOJ/OcclPhase: "
            f"{occl_fcd_p95:.6f} / {occl_hfte_p95:.6f} / {occl_eoj_p95:.6f} / {occl_phase_p95:.6f} "
            f"(burst {occl_fcd_burst_ratio:.2f}x / {occl_hfte_burst_ratio:.2f}x / "
            f"{occl_eoj_burst_ratio:.2f}x / {occl_phase_burst_ratio:.2f}x)"
        )
        if args.enable_hair_metrics:
            report(
                "    Tail95 HairFCD/HairHFTE/HairEOJ/HairPhase: "
                f"{hair_p95:.6f} / {hair_hfte_p95:.6f} / {hair_eoj_p95:.6f} / {hair_phase_p95:.6f} "
                f"(burst {hair_burst_ratio:.2f}x / {hair_hfte_burst_ratio:.2f}x / "
                f"{hair_eoj_burst_ratio:.2f}x / {hair_phase_burst_ratio:.2f}x)"
            )
        if args.enable_band_metrics:
            report(
                "    Tail95 BandFCD/BandHFTE/BandEOJ/BandPhase: "
                f"{band_p95:.6f} / {band_hfte_p95:.6f} / {band_eoj_p95:.6f} / {band_phase_p95:.6f} "
                f"(burst {band_burst_ratio:.2f}x / {band_hfte_burst_ratio:.2f}x / "
                f"{band_eoj_burst_ratio:.2f}x / {band_phase_burst_ratio:.2f}x)"
            )
        if method_name == "per_frame":
            report("    TailGain%: baseline reference")
        else:
            report(
                "    TailGain% (FCD/HFTE/EOJ/EdgeFCD/EdgeHFTE/"
                "OcclFCD/OcclHFTE/OcclEOJ/Phase/OcclPhase"
                + ("/HairFCD/HairHFTE/HairEOJ/HairPhase" if args.enable_hair_metrics else "")
                + ("/BandFCD/BandHFTE/BandEOJ/BandPhase" if args.enable_band_metrics else "")
                + "): "
                f"{tail_gain_fcd:+.2f} / "
                f"{tail_gain_hfte:+.2f} / "
                f"{tail_gain_eoj:+.2f} / "
                f"{tail_gain_edge_fcd:+.2f} / "
                f"{tail_gain_edge_hfte:+.2f} / "
                f"{tail_gain_occl_fcd:+.2f} / "
                f"{tail_gain_occl_hfte:+.2f} / "
                f"{tail_gain_occl_eoj:+.2f} / "
                f"{tail_gain_phase:+.2f} / "
                f"{tail_gain_occl_phase:+.2f}"
                + (
                    f" / {tail_gain_hair_fcd:+.2f} / {tail_gain_hair_hfte:+.2f} / "
                    f"{tail_gain_hair_eoj:+.2f} / {tail_gain_hair_phase:+.2f}"
                    if args.enable_hair_metrics
                    else ""
                )
                + (
                    f" / {tail_gain_band_fcd:+.2f} / {tail_gain_band_hfte:+.2f} / "
                    f"{tail_gain_band_eoj:+.2f} / {tail_gain_band_phase:+.2f}"
                    if args.enable_band_metrics
                    else ""
                )
            )
        report(f"    EdgeConsistencyGain%: {edge_consistency_gain:+.2f}")
        report()

    aggregate_summary = {
        row["method"]: {
            "FCD_mean": row["FCD_mean"],
            "FCD_std": row["FCD_std"],
            "FCD_p95": row.get("FCD_p95"),
            "FCD_burst_ratio": row.get("FCD_burst_ratio"),
            "HFTE_mean": row["HFTE_mean"],
            "HFTE_std": row["HFTE_std"],
            "HFTE_p95": row.get("HFTE_p95"),
            "HFTE_burst_ratio": row.get("HFTE_burst_ratio"),
            "Phase_mean": row.get("Phase_mean"),
            "Phase_std": row.get("Phase_std"),
            "Phase_p95": row.get("Phase_p95"),
            "Phase_burst_ratio": row.get("Phase_burst_ratio"),
            "EdgeFCD_mean": row.get("EdgeFCD_mean"),
            "EdgeFCD_std": row.get("EdgeFCD_std"),
            "EdgeFCD_p95": row.get("EdgeFCD_p95"),
            "EdgeFCD_burst_ratio": row.get("EdgeFCD_burst_ratio"),
            "EdgeHFTE_mean": row.get("EdgeHFTE_mean"),
            "EdgeHFTE_std": row.get("EdgeHFTE_std"),
            "EdgeHFTE_p95": row.get("EdgeHFTE_p95"),
            "EdgeHFTE_burst_ratio": row.get("EdgeHFTE_burst_ratio"),
            "OcclFCD_mean": row.get("OcclFCD_mean"),
            "OcclFCD_std": row.get("OcclFCD_std"),
            "OcclFCD_p95": row.get("OcclFCD_p95"),
            "OcclFCD_burst_ratio": row.get("OcclFCD_burst_ratio"),
            "OcclHFTE_mean": row.get("OcclHFTE_mean"),
            "OcclHFTE_std": row.get("OcclHFTE_std"),
            "OcclHFTE_p95": row.get("OcclHFTE_p95"),
            "OcclHFTE_burst_ratio": row.get("OcclHFTE_burst_ratio"),
            "OcclPhase_mean": row.get("OcclPhase_mean"),
            "OcclPhase_std": row.get("OcclPhase_std"),
            "OcclPhase_p95": row.get("OcclPhase_p95"),
            "OcclPhase_burst_ratio": row.get("OcclPhase_burst_ratio"),
            "HairFCD_mean": row.get("HairFCD_mean"),
            "HairFCD_std": row.get("HairFCD_std"),
            "HairFCD_p95": row.get("HairFCD_p95"),
            "HairFCD_burst_ratio": row.get("HairFCD_burst_ratio"),
            "HairHFTE_mean": row.get("HairHFTE_mean"),
            "HairHFTE_std": row.get("HairHFTE_std"),
            "HairHFTE_p95": row.get("HairHFTE_p95"),
            "HairHFTE_burst_ratio": row.get("HairHFTE_burst_ratio"),
            "HairPhase_mean": row.get("HairPhase_mean"),
            "HairPhase_std": row.get("HairPhase_std"),
            "HairPhase_p95": row.get("HairPhase_p95"),
            "HairPhase_burst_ratio": row.get("HairPhase_burst_ratio"),
            "BandFCD_mean": row.get("BandFCD_mean"),
            "BandFCD_std": row.get("BandFCD_std"),
            "BandFCD_p95": row.get("BandFCD_p95"),
            "BandFCD_burst_ratio": row.get("BandFCD_burst_ratio"),
            "BandHFTE_mean": row.get("BandHFTE_mean"),
            "BandHFTE_std": row.get("BandHFTE_std"),
            "BandHFTE_p95": row.get("BandHFTE_p95"),
            "BandHFTE_burst_ratio": row.get("BandHFTE_burst_ratio"),
            "BandPhase_mean": row.get("BandPhase_mean"),
            "BandPhase_std": row.get("BandPhase_std"),
            "BandPhase_p95": row.get("BandPhase_p95"),
            "BandPhase_burst_ratio": row.get("BandPhase_burst_ratio"),
            "TailGain_FCD_percent": row.get("TailGain_FCD_percent"),
            "TailGain_HFTE_percent": row.get("TailGain_HFTE_percent"),
            "TailGain_Phase_percent": row.get("TailGain_Phase_percent"),
            "TailGain_EdgeFCD_percent": row.get("TailGain_EdgeFCD_percent"),
            "TailGain_EdgeHFTE_percent": row.get("TailGain_EdgeHFTE_percent"),
            "TailGain_OcclFCD_percent": row.get("TailGain_OcclFCD_percent"),
            "TailGain_OcclHFTE_percent": row.get("TailGain_OcclHFTE_percent"),
            "TailGain_OcclPhase_percent": row.get("TailGain_OcclPhase_percent"),
            "TailGain_HairFCD_percent": row.get("TailGain_HairFCD_percent"),
            "TailGain_HairHFTE_percent": row.get("TailGain_HairHFTE_percent"),
            "TailGain_HairPhase_percent": row.get("TailGain_HairPhase_percent"),
            "TailGain_BandFCD_percent": row.get("TailGain_BandFCD_percent"),
            "TailGain_BandHFTE_percent": row.get("TailGain_BandHFTE_percent"),
            "TailGain_BandPhase_percent": row.get("TailGain_BandPhase_percent"),
            "EdgeConsistencyGain_percent": row.get("EdgeConsistencyGain_percent"),
            "frames": row["frames"],
            "deltas": row["deltas"],
            "frame_pairs_total": row.get("frame_pairs") or row["deltas"],
            "method_label": row.get("method_label"),
        }
        for row in aggregate_rows
    }

    benchmark_completed_at = datetime.now()
    benchmark_completed_at_iso = benchmark_completed_at.isoformat(timespec="seconds")
    duration_seconds = (benchmark_completed_at - benchmark_started_at).total_seconds()
    overall_throughput_fps = (
        total_frames / duration_seconds if duration_seconds and duration_seconds > 0 else None
    )
    if sequence_runtimes:
        sequence_runtimes = sorted(
            sequence_runtimes,
            key=lambda entry: (
                entry.get("sequence") or "",
                entry.get("sequence_started_at") or "",
                entry.get("sequence_completed_at") or "",
            ),
        )

    skip_reason_counts = dict(sorted(skip_reason_counts.items()))
    skip_reason_frame_counts = {
        reason: skip_reason_frame_counts.get(reason, 0) for reason in skip_reason_counts.keys()
    }
    skip_reason_available_frame_counts = {
        reason: skip_reason_available_frame_counts.get(reason, 0)
        for reason in skip_reason_counts.keys()
    }
    skip_reason_planned_frame_counts = {
        reason: skip_reason_planned_frame_counts.get(reason, 0)
        for reason in skip_reason_counts.keys()
    }
    skip_reason_sequence_map = {
        reason: sorted(skip_reason_sequences.get(reason, []))
        for reason in skip_reason_counts.keys()
    }
    skip_reason_sequence_detail_map = {
        reason: sorted(
            skip_reason_sequence_details.get(reason, []),
            key=lambda entry: (
                entry.get("sequence") or "",
                entry.get("frames_planned") or 0,
                entry.get("frames_available") or 0,
            ),
        )
        for reason in skip_reason_counts.keys()
    }
    skip_reason_rates = {}
    if sequence_count:
        skip_reason_rates = {
            reason: count / sequence_count for reason, count in skip_reason_counts.items()
        }
    skip_reason_frame_rates = {}
    if total_planned_frames:
        skip_reason_frame_rates = {
            reason: skip_reason_frame_counts.get(reason, 0) / total_planned_frames
            for reason in skip_reason_counts.keys()
        }
        skip_reason_planned_frame_rates = {
            reason: skip_reason_planned_frame_counts.get(reason, 0) / total_planned_frames
            for reason in skip_reason_counts.keys()
        }
    else:
        skip_reason_planned_frame_rates = {
            reason: 0.0 for reason in skip_reason_counts.keys()
        }
    skip_reason_available_frame_rates = {}
    if total_available_frames:
        skip_reason_available_frame_rates = {
            reason: skip_reason_available_frame_counts.get(reason, 0) / total_available_frames
            for reason in skip_reason_counts.keys()
        }
    else:
        skip_reason_available_frame_rates = {
            reason: 0.0 for reason in skip_reason_counts.keys()
        }
    skip_reason_skipped_sequence_rates = {}
    if skipped_sequence_count:
        skip_reason_skipped_sequence_rates = {
            reason: count / skipped_sequence_count
            for reason, count in skip_reason_counts.items()
        }
    skip_reason_skipped_frame_rates = {}
    if skipped_frame_count:
        skip_reason_skipped_frame_rates = {
            reason: skip_reason_frame_counts.get(reason, 0) / skipped_frame_count
            for reason in skip_reason_counts.keys()
        }
    skip_reason_skipped_planned_frame_rates = {}
    if skipped_planned_frame_count:
        skip_reason_skipped_planned_frame_rates = {
            reason: skip_reason_planned_frame_counts.get(reason, 0)
            / skipped_planned_frame_count
            for reason in skip_reason_counts.keys()
        }
    skip_reason_skipped_available_frame_rates = {}
    if skipped_available_frame_count:
        skip_reason_skipped_available_frame_rates = {
            reason: skip_reason_available_frame_counts.get(reason, 0)
            / skipped_available_frame_count
            for reason in skip_reason_counts.keys()
        }
    skip_reason_rates_percent = {
        reason: skip_reason_rates.get(reason, 0.0) * 100.0 for reason in skip_reason_counts.keys()
    }
    skip_reason_frame_rates_percent = {
        reason: skip_reason_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_available_frame_rates_percent = {
        reason: skip_reason_available_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_planned_frame_rates_percent = {
        reason: skip_reason_planned_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_skipped_sequence_rates_percent = {
        reason: skip_reason_skipped_sequence_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_skipped_frame_rates_percent = {
        reason: skip_reason_skipped_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_skipped_available_frame_rates_percent = {
        reason: skip_reason_skipped_available_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_skipped_planned_frame_rates_percent = {
        reason: skip_reason_skipped_planned_frame_rates.get(reason, 0.0) * 100.0
        for reason in skip_reason_counts.keys()
    }
    skip_reason_breakdown: dict[str, dict] = {}
    for reason in skip_reason_counts.keys():
        sequence_rate = skip_reason_rates.get(reason, 0.0)
        skipped_sequence_rate = skip_reason_skipped_sequence_rates.get(reason, 0.0)
        frame_rate = skip_reason_frame_rates.get(reason, 0.0)
        skipped_frame_rate = skip_reason_skipped_frame_rates.get(reason, 0.0)
        available_frame_rate = skip_reason_available_frame_rates.get(reason, 0.0)
        skipped_available_frame_rate = skip_reason_skipped_available_frame_rates.get(reason, 0.0)
        planned_frame_rate = skip_reason_planned_frame_rates.get(reason, 0.0)
        skipped_planned_frame_rate = skip_reason_skipped_planned_frame_rates.get(reason, 0.0)
        skip_reason_breakdown[reason] = {
            "sequence_count": skip_reason_counts.get(reason, 0),
            "sequence_rate": sequence_rate,
            "sequence_rate_percent": sequence_rate * 100.0,
            "skipped_sequence_rate": skipped_sequence_rate,
            "skipped_sequence_rate_percent": skipped_sequence_rate * 100.0,
            "frame_count": skip_reason_frame_counts.get(reason, 0),
            "frame_rate": frame_rate,
            "frame_rate_percent": frame_rate * 100.0,
            "skipped_frame_rate": skipped_frame_rate,
            "skipped_frame_rate_percent": skipped_frame_rate * 100.0,
            "available_frame_count": skip_reason_available_frame_counts.get(reason, 0),
            "available_frame_rate": available_frame_rate,
            "available_frame_rate_percent": available_frame_rate * 100.0,
            "skipped_available_frame_rate": skipped_available_frame_rate,
            "skipped_available_frame_rate_percent": skipped_available_frame_rate * 100.0,
            "planned_frame_count": skip_reason_planned_frame_counts.get(reason, 0),
            "planned_frame_rate": planned_frame_rate,
            "planned_frame_rate_percent": planned_frame_rate * 100.0,
            "skipped_planned_frame_rate": skipped_planned_frame_rate,
            "skipped_planned_frame_rate_percent": skipped_planned_frame_rate * 100.0,
            "sequences": skip_reason_sequence_map.get(reason, []),
            "sequence_details": skip_reason_sequence_detail_map.get(reason, []),
        }
    skip_reason_set: set[str] = set()
    if skipped_sequences:
        skip_reason_set = {
            entry["reason"] if entry.get("reason") else "unknown" for entry in skipped_sequences
        }
        report("Skipped sequences:")
        for entry in skipped_sequences:
            plural = "frame" if entry["frames"] == 1 else "frames"
            planned_frames_entry = int(entry.get("frames_planned") or 0)
            planned_suffix = (
                "frame" if planned_frames_entry == 1 else "frames"
            ) if planned_frames_entry else ""
            planned_clause = (
                f"; planned {planned_frames_entry} {planned_suffix}"
                if planned_frames_entry
                else ""
            )
            report(
                f"- {entry['sequence']}: {entry['frames']} {plural} "
                f"(reason: {entry['reason']}{planned_clause})"
            )
        if skip_reason_counts:
            report("Skip reason counts:")
            for reason, count in sorted(skip_reason_counts.items()):
                suffix = "sequence" if count == 1 else "sequences"
                rate = skip_reason_rates.get(reason, 0.0)
                frame_total = skip_reason_frame_counts.get(reason, 0)
                frame_suffix = "frame" if frame_total == 1 else "frames"
                frame_clause = ""
                if frame_total:
                    frame_rate = skip_reason_frame_rates.get(reason, 0.0) * 100.0
                    frame_clause = (
                        f"; {frame_total} {frame_suffix} skipped "
                        f"({frame_rate:.1f}% of planned frames)"
                        if total_planned_frames
                        else f"; {frame_total} {frame_suffix} skipped"
                    )
                skip_share_clause = ""
                if skipped_sequence_count:
                    skip_share = skip_reason_skipped_sequence_rates.get(reason, 0.0) * 100.0
                    skip_share_clause = f"; {skip_share:.1f}% of skipped sequences"
                planned_clause = ""
                planned_total = skip_reason_planned_frame_counts.get(reason, 0)
                if planned_total:
                    planned_rate = skip_reason_planned_frame_rates.get(reason, 0.0) * 100.0
                    planned_share_clause = ""
                    if skipped_planned_frame_count:
                        planned_share = (
                            skip_reason_skipped_planned_frame_rates.get(reason, 0.0) * 100.0
                        )
                        planned_share_clause = f", {planned_share:.1f}% of skipped plan"
                    planned_clause = (
                        f"; {planned_total} planned frames impacted "
                        f"({planned_rate:.1f}% of plan{planned_share_clause})"
                    )
                available_clause = ""
                available_total = skip_reason_available_frame_counts.get(reason, 0)
                if available_total:
                    available_rate = skip_reason_available_frame_rates.get(reason, 0.0) * 100.0
                    available_share_clause = ""
                    if skipped_available_frame_count:
                        available_share = (
                            skip_reason_skipped_available_frame_rates.get(reason, 0.0) * 100.0
                        )
                        available_share_clause = f", {available_share:.1f}% of skipped available"
                    available_suffix = "frame" if available_total == 1 else "frames"
                    available_clause = (
                        f"; {available_total} available {available_suffix} impacted "
                        f"({available_rate:.1f}% of available{available_share_clause})"
                        if total_available_frames
                        else f"; {available_total} available {available_suffix} impacted"
                    )
                report(
                    f"- {reason}: {count} {suffix} "
                    f"({rate * 100.0:.1f}% of sequences){skip_share_clause}"
                    f"{frame_clause}{planned_clause}{available_clause}"
                )
                detail_entries = skip_reason_sequence_detail_map.get(reason, [])
                if detail_entries:
                    max_detail_entries = 5
                    detail_rows = []
                    for detail in detail_entries[:max_detail_entries]:
                        seq_name = detail.get("sequence", "unknown")
                        attempted = detail.get("frames_attempted")
                        planned = detail.get("frames_planned")
                        min_required_val = detail.get("min_frames_required")
                        attempted_label = (
                            str(int(attempted)) if isinstance(attempted, (int, float)) else "n/a"
                        )
                        planned_label = (
                            str(int(planned)) if isinstance(planned, (int, float)) else "n/a"
                        )
                        min_required_label = (
                            str(int(min_required_val))
                            if isinstance(min_required_val, (int, float))
                            else "n/a"
                        )
                        detail_rows.append(
                            f"{seq_name} (attempted {attempted_label}/{planned_label} planned; "
                            f"min {min_required_label})"
                        )
                    report(f"  sequences: {', '.join(detail_rows)}")
                    remaining = len(detail_entries) - max_detail_entries
                    if remaining > 0:
                        remaining_suffix = "sequence" if remaining == 1 else "sequences"
                        report(
                            f"  ... {remaining} more {remaining_suffix}; "
                            "see summary JSON or manifest for the full list"
                        )
        report()
    fail_on_skip_triggered_reasons: list[str] = []
    fail_on_skip_triggered = False
    if skipped_sequences and fail_on_skip_enabled:
        if guard_monitors_filtered_reasons:
            matched = [
                reason for reason in fail_on_skip_reasons if reason in skip_reason_set
            ]
            fail_on_skip_triggered = bool(matched)
            fail_on_skip_triggered_reasons = matched
        elif guard_monitors_all_skips:
            fail_on_skip_triggered = True
            fail_on_skip_triggered_reasons = sorted(skip_reason_set)
    if fail_on_skip_triggered:
        reason_suffix = ""
        if fail_on_skip_triggered_reasons:
            reason_suffix = f" (matched reasons: {', '.join(fail_on_skip_triggered_reasons)})"
        report(
            "Fail-on-skip guard triggered: run will exit with status 2"
            f"{reason_suffix}."
        )
        report()
    elif fail_on_skip_enabled:
        if guard_monitors_all_skips:
            config_suffix = " (monitoring every skip)"
            status_detail = "no sequences were skipped."
        else:
            config_suffix = f" (monitored reasons: {', '.join(fail_on_skip_reasons)})"
            status_detail = (
                "no sequences were skipped."
                if not skipped_sequences
                else "skipped sequences did not match the monitored reasons."
            )
        report(
            "Fail-on-skip guard enabled but not triggered "
            f"({status_detail}){config_suffix}"
        )
        report()

    def _serialize_extreme_row(row: dict) -> dict:
        return {
            "sequence": row.get("sequence"),
            "method": row.get("method"),
            "method_label": row.get("method_label"),
            "FCD_mean": row.get("FCD_mean"),
            "FCD_std": row.get("FCD_std"),
            "HFTE_mean": row.get("HFTE_mean"),
            "HFTE_std": row.get("HFTE_std"),
            "EdgeFCD_mean": row.get("EdgeFCD_mean"),
            "EdgeFCD_std": row.get("EdgeFCD_std"),
            "EdgeHFTE_mean": row.get("EdgeHFTE_mean"),
            "EdgeHFTE_std": row.get("EdgeHFTE_std"),
            "OcclFCD_mean": row.get("OcclFCD_mean"),
            "OcclFCD_std": row.get("OcclFCD_std"),
            "OcclHFTE_mean": row.get("OcclHFTE_mean"),
            "OcclHFTE_std": row.get("OcclHFTE_std"),
            "frames": row.get("frames"),
            "deltas": row.get("deltas"),
        }

    def _select_extreme(rows: list[dict], key: str, reverse: bool) -> dict | None:
        candidates: list[tuple[float, dict]] = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float)) and not math.isnan(value):
                candidates.append((float(value), row))
        if not candidates:
            return None
        selected = max(candidates, key=lambda item: item[0]) if reverse else min(
            candidates, key=lambda item: item[0]
        )
        return _serialize_extreme_row(selected[1])

    method_extremes: dict[str, dict[str, dict | None]] = {}
    if per_sequence_rows:
        for method_name in ordered_aggregate_methods:
            method_rows = [row for row in per_sequence_rows if row.get("method") == method_name]
            method_extremes[method_name] = {
                "lowest_fcd": _select_extreme(method_rows, "FCD_mean", reverse=False),
                "highest_fcd": _select_extreme(method_rows, "FCD_mean", reverse=True),
                "lowest_hfte": _select_extreme(method_rows, "HFTE_mean", reverse=False),
                "highest_hfte": _select_extreme(method_rows, "HFTE_mean", reverse=True),
                "lowest_eoj": _select_extreme(method_rows, "EOJ_mean", reverse=False),
                "highest_eoj": _select_extreme(method_rows, "EOJ_mean", reverse=True),
                "lowest_phase": _select_extreme(method_rows, "Phase_mean", reverse=False),
                "highest_phase": _select_extreme(method_rows, "Phase_mean", reverse=True),
                "lowest_edge_fcd": _select_extreme(method_rows, "EdgeFCD_mean", reverse=False),
                "highest_edge_fcd": _select_extreme(method_rows, "EdgeFCD_mean", reverse=True),
                "lowest_edge_hfte": _select_extreme(method_rows, "EdgeHFTE_mean", reverse=False),
                "highest_edge_hfte": _select_extreme(method_rows, "EdgeHFTE_mean", reverse=True),
                "lowest_occl_fcd": _select_extreme(method_rows, "OcclFCD_mean", reverse=False),
                "highest_occl_fcd": _select_extreme(method_rows, "OcclFCD_mean", reverse=True),
                "lowest_occl_hfte": _select_extreme(method_rows, "OcclHFTE_mean", reverse=False),
                "highest_occl_hfte": _select_extreme(method_rows, "OcclHFTE_mean", reverse=True),
                "lowest_occl_eoj": _select_extreme(method_rows, "OcclEOJ_mean", reverse=False),
                "highest_occl_eoj": _select_extreme(method_rows, "OcclEOJ_mean", reverse=True),
                "lowest_occl_phase": _select_extreme(method_rows, "OcclPhase_mean", reverse=False),
                "highest_occl_phase": _select_extreme(method_rows, "OcclPhase_mean", reverse=True),
            }

    if method_extremes:
        def _format_extreme(entry: dict | None, metric_key: str) -> str:
            if not entry:
                return "n/a"
            value = entry.get(metric_key)
            if isinstance(value, (int, float)):
                if math.isnan(value):
                    metric_display = "n/a"
                else:
                    metric_display = f"{value:.6f}"
            else:
                metric_display = str(value) if value is not None else "n/a"
            sequence_name = entry.get("sequence", "unknown")
            return f"{sequence_name} ({metric_display})"

        report("Per-method extremes (FCD/HFTE/EOJ/EdgeFCD/EdgeHFTE/Occl):")
        for method_name, extremes in method_extremes.items():
            label = _format_method_label(method_name, args.ema_decay)
            report(f"{label}:")
            report(f"  Lowest FCD:  {_format_extreme(extremes.get('lowest_fcd'), 'FCD_mean')}")
            report(f"  Highest FCD: {_format_extreme(extremes.get('highest_fcd'), 'FCD_mean')}")
            report(f"  Lowest HFTE: {_format_extreme(extremes.get('lowest_hfte'), 'HFTE_mean')}")
            report(f"  Highest HFTE: {_format_extreme(extremes.get('highest_hfte'), 'HFTE_mean')}")
            report(f"  Lowest EOJ:  {_format_extreme(extremes.get('lowest_eoj'), 'EOJ_mean')}")
            report(f"  Highest EOJ: {_format_extreme(extremes.get('highest_eoj'), 'EOJ_mean')}")
            report(f"  Lowest Phase: {_format_extreme(extremes.get('lowest_phase'), 'Phase_mean')}")
            report(f"  Highest Phase: {_format_extreme(extremes.get('highest_phase'), 'Phase_mean')}")
            report(
                f"  Lowest EdgeFCD: {_format_extreme(extremes.get('lowest_edge_fcd'), 'EdgeFCD_mean')}"
            )
            report(
                f"  Highest EdgeFCD: {_format_extreme(extremes.get('highest_edge_fcd'), 'EdgeFCD_mean')}"
            )
            report(
                f"  Lowest EdgeHFTE: {_format_extreme(extremes.get('lowest_edge_hfte'), 'EdgeHFTE_mean')}"
            )
            report(
                f"  Highest EdgeHFTE: {_format_extreme(extremes.get('highest_edge_hfte'), 'EdgeHFTE_mean')}"
            )
            report(
                f"  Lowest OcclFCD: {_format_extreme(extremes.get('lowest_occl_fcd'), 'OcclFCD_mean')}"
            )
            report(
                f"  Highest OcclFCD: {_format_extreme(extremes.get('highest_occl_fcd'), 'OcclFCD_mean')}"
            )
            report(
                f"  Lowest OcclHFTE: {_format_extreme(extremes.get('lowest_occl_hfte'), 'OcclHFTE_mean')}"
            )
            report(
                f"  Highest OcclHFTE: {_format_extreme(extremes.get('highest_occl_hfte'), 'OcclHFTE_mean')}"
            )
            report(
                f"  Lowest OcclEOJ: {_format_extreme(extremes.get('lowest_occl_eoj'), 'OcclEOJ_mean')}"
            )
            report(
                f"  Highest OcclEOJ: {_format_extreme(extremes.get('highest_occl_eoj'), 'OcclEOJ_mean')}"
            )
            report(
                f"  Lowest OcclPhase: {_format_extreme(extremes.get('lowest_occl_phase'), 'OcclPhase_mean')}"
            )
            report(
                f"  Highest OcclPhase: {_format_extreme(extremes.get('highest_occl_phase'), 'OcclPhase_mean')}"
            )
        report()

    if duration_seconds:
        if overall_throughput_fps is not None:
            report(
                f"Processed {total_frames} frames in {duration_seconds:.2f}s "
                f"({overall_throughput_fps:.2f} FPS)."
            )
        else:
            report(f"Processed {total_frames} frames in {duration_seconds:.2f}s.")

    if args.console_report_output:
        report_path = args.console_report_output
        try:
            _write_console_report(report_path, report_lines)
        except OSError as exc:
            print(f"Failed to write console report to {report_path}: {exc}")
        else:
            print(f"Console summary saved to {report_path}")

    if per_sequence_rows:
        per_sequence_rows = sorted(
            per_sequence_rows,
            key=lambda row: (
                row.get("sequence") or "",
                row.get("method") or "",
                row.get("frames") or 0,
                row.get("deltas") or 0,
            ),
        )

    per_sequence_rows_total = len(per_sequence_rows)
    per_sequence_rows_for_json = per_sequence_rows
    per_sequence_rows_included = per_sequence_rows_total
    per_sequence_rows_truncated = False
    if args.limit_per_sequence_json is not None:
        limit = args.limit_per_sequence_json
        if limit <= 0:
            per_sequence_rows_for_json = []
            per_sequence_rows_included = 0
            per_sequence_rows_truncated = per_sequence_rows_total > 0
            print("Omitting per-sequence rows from JSON artifacts (--limit-per-sequence-json=0).")
        elif limit < per_sequence_rows_total:
            per_sequence_rows_for_json = per_sequence_rows[:limit]
            per_sequence_rows_included = limit
            per_sequence_rows_truncated = True
            print(
                f"Limiting per-sequence JSON rows to {per_sequence_rows_included}/"
                f"{per_sequence_rows_total}."
            )
        else:
            per_sequence_rows_included = per_sequence_rows_total
            print(
                f"--limit-per-sequence-json={limit} >= available rows "
                f"({per_sequence_rows_total}); including all rows."
            )

    if args.summary_output:
        summary_generated_at = datetime.now().isoformat(timespec="seconds")
        summary_payload = {
            "generated_at": summary_generated_at,
            "run_id": run_id,
            "notes": notes,
            "dataset": dataset_label,
            "model": str(args.model),
            "backend": args.backend,
            "providers": active_providers,
            "cpu_only": args.cpu_only,
            "output_csv": str(args.output),
            "benchmark_started_at": benchmark_started_at_iso,
            "benchmark_completed_at": benchmark_completed_at_iso,
            "duration_seconds": duration_seconds,
            "versions": version_info,
            "sequence_count": sequence_count,
            "processed_sequences": processed_sequences,
            "skipped_sequence_count": skipped_sequence_count,
            "skip_rate": skip_rate,
            "processed_sequence_rate": processed_sequence_rate,
            "skip_rate_percent": skip_rate_percent,
            "processed_sequence_rate_percent": processed_sequence_rate_percent,
            "processed_frame_rate": processed_frame_rate,
            "processed_frame_rate_percent": processed_frame_rate_percent,
            "processed_available_frame_rate": processed_available_frame_rate,
            "processed_available_frame_rate_percent": processed_available_frame_rate_percent,
            "skipped_frame_count": skipped_frame_count,
            "skipped_frame_rate": skipped_frame_rate,
            "skipped_frame_rate_percent": skipped_frame_rate_percent,
            "skipped_available_frame_count": skipped_available_frame_count,
            "skipped_available_frame_rate": skipped_available_frame_rate,
            "skipped_available_frame_rate_percent": skipped_available_frame_rate_percent,
            "skipped_planned_frame_count": skipped_planned_frame_count,
            "skipped_planned_frame_rate": skipped_planned_frame_rate,
            "skipped_planned_frame_rate_percent": skipped_planned_frame_rate_percent,
            "frame_limit": frame_limit_label,
            "ema_decay": args.ema_decay,
            "edge_attention_enabled": args.edge_attention_enabled,
            "edge_attention_autogain": args.edge_attention_autogain,
            "edge_attention_base_alpha": args.edge_attention_base_alpha,
            "edge_attention_mix": args.edge_attention_mix,
            "edge_attention_gain_range": args.edge_attention_gain_range,
            "sample_count": args.sample_count,
            "sample_seed": args.sample_seed if args.sample_seed is not None else "",
            "requested_sequences": args.sequence or [],
            "sequence_manifest": str(args.sequence_manifest)
            if args.sequence_manifest
            else None,
            "sequence_patterns": args.sequence_patterns or [],
            "subset_manifest": subset_manifest_info,
            "dataset_validation": dataset_validation_payload,
            "dataset_validation_extensions": list(dataset_extensions),
            "dataset_validation_json": (
                str(dataset_check_json_path) if dataset_check_json_path else None
            ),
            "dataset_validation_skipped": args.skip_dataset_check,
            "selectors": selector_metadata,
            "allow_missing_alpha": args.allow_missing_alpha,
            "image_dir": args.image_dir,
            "alpha_dir": args.alpha_dir,
            "input_size": list(input_size) if input_size else None,
            "max_frames": max_frames,
            "min_frames_required": min_frames_required,
            "total_available_frames": total_available_frames,
            "total_planned_frames": total_planned_frames,
            "frames_processed": total_frames,
            "overall_throughput_fps": overall_throughput_fps,
            "fail_on_skip": fail_on_skip_enabled,
            "fail_on_skip_reasons": fail_on_skip_reasons,
            "fail_on_skip_triggered": fail_on_skip_triggered,
            "fail_on_skip_triggered_reasons": fail_on_skip_triggered_reasons,
            "aggregate_rows": aggregate_rows,
            "aggregate_summary": aggregate_summary,
            "per_sequence_rows": per_sequence_rows_for_json,
            "per_sequence_rows_total": per_sequence_rows_total,
            "per_sequence_rows_included": per_sequence_rows_included,
            "per_sequence_rows_truncated": per_sequence_rows_truncated,
            "per_sequence_rows_limit": args.limit_per_sequence_json,
            "sequence_stats": sequence_stats,
            "skipped_sequences": skipped_sequences,
            "skip_reason_counts": skip_reason_counts,
            "skip_reason_rates": skip_reason_rates,
            "skip_reason_rates_percent": skip_reason_rates_percent,
            "skip_reason_frame_counts": skip_reason_frame_counts,
            "skip_reason_frame_rates": skip_reason_frame_rates,
            "skip_reason_frame_rates_percent": skip_reason_frame_rates_percent,
            "skip_reason_available_frame_counts": skip_reason_available_frame_counts,
            "skip_reason_available_frame_rates": skip_reason_available_frame_rates,
            "skip_reason_available_frame_rates_percent": skip_reason_available_frame_rates_percent,
            "skip_reason_planned_frame_counts": skip_reason_planned_frame_counts,
            "skip_reason_planned_frame_rates": skip_reason_planned_frame_rates,
            "skip_reason_planned_frame_rates_percent": skip_reason_planned_frame_rates_percent,
            "skip_reason_skipped_sequence_rates": skip_reason_skipped_sequence_rates,
            "skip_reason_skipped_frame_rates": skip_reason_skipped_frame_rates,
            "skip_reason_skipped_available_frame_rates": skip_reason_skipped_available_frame_rates,
            "skip_reason_skipped_planned_frame_rates": skip_reason_skipped_planned_frame_rates,
            "skip_reason_skipped_sequence_rates_percent": skip_reason_skipped_sequence_rates_percent,
            "skip_reason_skipped_frame_rates_percent": skip_reason_skipped_frame_rates_percent,
            "skip_reason_skipped_available_frame_rates_percent": skip_reason_skipped_available_frame_rates_percent,
            "skip_reason_skipped_planned_frame_rates_percent": skip_reason_skipped_planned_frame_rates_percent,
            "skip_reason_sequences": skip_reason_sequence_map,
            "skip_reason_sequence_details": skip_reason_sequence_detail_map,
            "skip_reason_breakdown": skip_reason_breakdown,
            "sequence_runtimes": sequence_runtimes,
            "method_extremes": method_extremes or None,
            "console_report_lines": list(report_lines),
            "console_report_output": (
                str(args.console_report_output) if args.console_report_output else None
            ),
        }
        _write_json_file(args.summary_output, summary_payload)
        print(f"✓ Aggregate summary saved to {args.summary_output}")

    emit_manifest(
        "benchmark",
        {
            **benchmark_manifest_base,
            "benchmark_completed_at": benchmark_completed_at_iso,
            "duration_seconds": duration_seconds,
            "overall_throughput_fps": overall_throughput_fps,
            "frames_processed": total_frames,
            "processed_sequences": processed_sequences,
            "processed_sequence_rate": processed_sequence_rate,
            "processed_sequence_rate_percent": processed_sequence_rate_percent,
            "skipped_sequence_count": skipped_sequence_count,
            "skip_rate": skip_rate,
            "skip_rate_percent": skip_rate_percent,
            "processed_frame_rate": processed_frame_rate,
            "processed_frame_rate_percent": processed_frame_rate_percent,
            "processed_available_frame_rate": processed_available_frame_rate,
            "processed_available_frame_rate_percent": processed_available_frame_rate_percent,
            "skipped_frame_count": skipped_frame_count,
            "skipped_frame_rate": skipped_frame_rate,
            "skipped_frame_rate_percent": skipped_frame_rate_percent,
            "skipped_available_frame_count": skipped_available_frame_count,
            "skipped_available_frame_rate": skipped_available_frame_rate,
            "skipped_available_frame_rate_percent": skipped_available_frame_rate_percent,
            "skipped_planned_frame_count": skipped_planned_frame_count,
            "skipped_planned_frame_rate": skipped_planned_frame_rate,
            "skipped_planned_frame_rate_percent": skipped_planned_frame_rate_percent,
            "skipped_sequences": skipped_sequences,
            "skip_reason_counts": skip_reason_counts,
            "skip_reason_rates": skip_reason_rates,
            "skip_reason_rates_percent": skip_reason_rates_percent,
            "skip_reason_frame_counts": skip_reason_frame_counts,
            "skip_reason_frame_rates": skip_reason_frame_rates,
            "skip_reason_frame_rates_percent": skip_reason_frame_rates_percent,
            "skip_reason_available_frame_counts": skip_reason_available_frame_counts,
            "skip_reason_available_frame_rates": skip_reason_available_frame_rates,
            "skip_reason_available_frame_rates_percent": skip_reason_available_frame_rates_percent,
            "skip_reason_planned_frame_counts": skip_reason_planned_frame_counts,
            "skip_reason_planned_frame_rates": skip_reason_planned_frame_rates,
            "skip_reason_planned_frame_rates_percent": skip_reason_planned_frame_rates_percent,
            "skip_reason_skipped_sequence_rates": skip_reason_skipped_sequence_rates,
            "skip_reason_skipped_frame_rates": skip_reason_skipped_frame_rates,
            "skip_reason_skipped_available_frame_rates": skip_reason_skipped_available_frame_rates,
            "skip_reason_skipped_planned_frame_rates": skip_reason_skipped_planned_frame_rates,
            "skip_reason_skipped_sequence_rates_percent": skip_reason_skipped_sequence_rates_percent,
            "skip_reason_skipped_frame_rates_percent": skip_reason_skipped_frame_rates_percent,
            "skip_reason_skipped_available_frame_rates_percent": skip_reason_skipped_available_frame_rates_percent,
            "skip_reason_skipped_planned_frame_rates_percent": skip_reason_skipped_planned_frame_rates_percent,
            "skip_reason_sequences": skip_reason_sequence_map,
            "skip_reason_sequence_details": skip_reason_sequence_detail_map,
            "skip_reason_breakdown": skip_reason_breakdown,
            "sequence_runtimes": sequence_runtimes,
            "edge_attention_telemetry_entries": edge_attn_telemetry_entries,
            "per_sequence_rows": per_sequence_rows_for_json,
            "per_sequence_rows_total": per_sequence_rows_total,
            "per_sequence_rows_included": per_sequence_rows_included,
            "per_sequence_rows_truncated": per_sequence_rows_truncated,
            "per_sequence_rows_limit": args.limit_per_sequence_json,
            "aggregate_rows": aggregate_rows,
            "aggregate_summary": aggregate_summary,
            "method_extremes": method_extremes or None,
            "console_report_lines": list(report_lines),
            "console_report_output": (
                str(args.console_report_output) if args.console_report_output else None
            ),
            "fail_on_skip_triggered": fail_on_skip_triggered,
            "fail_on_skip_reasons": fail_on_skip_reasons,
            "fail_on_skip_triggered_reasons": fail_on_skip_triggered_reasons,
        },
    )

    all_rows.extend(aggregate_rows)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    append_mode = args.append
    mode = "a" if append_mode else "w"
    write_header = True
    if append_mode and args.output.exists():
        write_header = args.output.stat().st_size == 0

    with args.output.open(mode, newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "notes",
                "backend",
                "providers",
                "dataset",
                "sequence_count",
                "frame_limit",
                "ema_decay",
                "edge_attention_enabled",
                "edge_attention_autogain",
                "edge_attention_base_alpha",
                "edge_attention_mix",
                "edge_attention_gain_range",
                "sample_count",
                "sample_seed",
                "subset_manifest_path",
                "subset_manifest_uid",
                "subset_manifest_destination",
                "subset_manifest_source",
                "subset_manifest_entry_count",
                "subset_manifest_hash_files",
                "subset_manifest_hash_algorithm",
                "subset_manifest_copy_mode",
                "subset_manifest_max_sequences",
                "subset_manifest_max_frames",
                "subset_manifest_shuffle_sequences",
                "subset_manifest_random_frames",
                "subset_manifest_even_frames",
                "subset_manifest_seed",
                "subset_manifest_verified",
                "subset_manifest_verified_at",
                "subset_manifest_verification_skip_hash",
                "subset_manifest_image_dir",
                "subset_manifest_alpha_dir",
                "subset_manifest_extensions",
                "subset_manifest_created_at",
                "subset_manifest_command",
                "subset_manifest_tool",
                "subset_manifest_hostname",
                "subset_manifest_user",
                "subset_manifest_python_version",
                "subset_manifest_platform",
                "subset_manifest_git_commit",
                "subset_manifest_git_branch",
                "subset_manifest_git_describe",
                "subset_manifest_git_dirty",
                "subset_manifest_git_root",
                "min_frames_required",
                "sequence",
                "method",
                "method_label",
                "FCD_mean",
                "FCD_std",
                "FCD_p95",
                "FCD_burst_ratio",
                "HFTE_mean",
                "HFTE_std",
                "HFTE_p95",
                "HFTE_burst_ratio",
                "EOJ_mean",
                "EOJ_std",
                "EOJ_p95",
                "EOJ_burst_ratio",
                "Phase_mean",
                "Phase_std",
                "Phase_p95",
                "Phase_burst_ratio",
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
                "OcclEOJ_mean",
                "OcclEOJ_std",
                "OcclEOJ_p95",
                "OcclEOJ_burst_ratio",
                "OcclPhase_mean",
                "OcclPhase_std",
                "OcclPhase_p95",
                "OcclPhase_burst_ratio",
                "HairFCD_mean",
                "HairFCD_std",
                "HairFCD_p95",
                "HairFCD_burst_ratio",
                "HairHFTE_mean",
                "HairHFTE_std",
                "HairHFTE_p95",
                "HairHFTE_burst_ratio",
                "HairEOJ_mean",
                "HairEOJ_std",
                "HairEOJ_p95",
                "HairEOJ_burst_ratio",
                "HairPhase_mean",
                "HairPhase_std",
                "HairPhase_p95",
                "HairPhase_burst_ratio",
                "BandFCD_mean",
                "BandFCD_std",
                "BandFCD_p95",
                "BandFCD_burst_ratio",
                "BandHFTE_mean",
                "BandHFTE_std",
                "BandHFTE_p95",
                "BandHFTE_burst_ratio",
                "BandEOJ_mean",
                "BandEOJ_std",
                "BandEOJ_p95",
                "BandEOJ_burst_ratio",
                "BandPhase_mean",
                "BandPhase_std",
                "BandPhase_p95",
                "BandPhase_burst_ratio",
                "EdgeAttnGain_mean",
                "EdgeAttnGain_std",
                "EdgeAttnGain_min",
                "EdgeAttnGain_max",
                "EdgeAttnGain_last",
                "EdgeAttnGain_dev_mean",
                "EdgeAttnGain_dev_p95",
                "EdgeAttnGain_active_rate",
                "TailGain_FCD_percent",
                "TailGain_HFTE_percent",
                "TailGain_EOJ_percent",
                "TailGain_Phase_percent",
                "TailGain_EdgeFCD_percent",
                "TailGain_EdgeHFTE_percent",
                "TailGain_OcclFCD_percent",
                "TailGain_OcclHFTE_percent",
                "TailGain_OcclEOJ_percent",
                "TailGain_OcclPhase_percent",
                "TailGain_HairFCD_percent",
                "TailGain_HairHFTE_percent",
                "TailGain_HairEOJ_percent",
                "TailGain_HairPhase_percent",
                "TailGain_BandFCD_percent",
                "TailGain_BandHFTE_percent",
                "TailGain_BandEOJ_percent",
                "TailGain_BandPhase_percent",
                "EdgeConsistencyGain_percent",
                "frames",
                "frames_planned",
                "frames_available",
                "coverage_percent",
                "frame_pairs",
                "deltas",
                "edge_attention_telemetry_jsonl",
                "edge_attention_telemetry_entries",
                "edge_attention_telemetry_append",
            ],
        )
        if not append_mode or write_header:
            writer.writeheader()
        writer.writerows(all_rows)

    print(f"✓ Results saved to {args.output}")
    if args.output_digest:
        try:
            digest_value = _write_file_sha256(args.output, args.output_digest)
        except OSError as exc:
            print(
                f"Failed to write SHA256 digest for {args.output} -> {args.output_digest}: {exc}"
            )
        else:
            print(
                f"SHA256({args.output.name})={digest_value} saved to {args.output_digest}"
            )
    if args.quick_csv_output:
        args.quick_csv_output.parent.mkdir(exist_ok=True, parents=True)
        quick_append_mode = args.quick_csv_append
        quick_mode = "a" if quick_append_mode else "w"
        quick_write_header = True
        quick_fieldnames = [
            "run_id",
            "notes",
            "dataset",
            "sequence",
            "sequence_index",
            "frames",
            "frames_planned",
            "frames_available",
            "coverage_percent",
            "sequence_count_total",
            "frame_pairs",
            "model_type",
            "model_path",
            "providers",
            "input_size",
            "downsample_ratio",
            "method",
            "ema_decay",
            "fcd",
            "hfte",
            "eoj",
            "fcd_p95",
            "hfte_p95",
            "eoj_p95",
            "fcd_burst_ratio",
            "hfte_burst_ratio",
            "eoj_burst_ratio",
            "edge_fcd",
            "edge_fcd_p95",
            "edge_fcd_burst_ratio",
            "edge_hfte",
            "edge_hfte_p95",
            "edge_hfte_burst_ratio",
            "occl_fcd",
            "occl_fcd_p95",
            "occl_fcd_burst_ratio",
            "occl_hfte",
            "occl_hfte_p95",
            "occl_hfte_burst_ratio",
            "occl_eoj",
            "occl_eoj_p95",
            "occl_eoj_burst_ratio",
            "hair_fcd",
            "hair_fcd_p95",
            "hair_fcd_burst_ratio",
            "hair_hfte",
            "hair_hfte_p95",
            "hair_hfte_burst_ratio",
            "hair_eoj",
            "hair_eoj_p95",
            "hair_eoj_burst_ratio",
            "band_fcd",
            "band_fcd_p95",
            "band_fcd_burst_ratio",
            "band_hfte",
            "band_hfte_p95",
            "band_hfte_burst_ratio",
            "band_eoj",
            "band_eoj_p95",
            "band_eoj_burst_ratio",
            "phase",
            "phase_p95",
            "phase_burst_ratio",
            "occl_phase",
            "occl_phase_p95",
            "occl_phase_burst_ratio",
            "hair_phase",
            "hair_phase_p95",
            "hair_phase_burst_ratio",
            "band_phase",
            "band_phase_p95",
            "band_phase_burst_ratio",
            "tail_gain_fcd_percent",
            "tail_gain_hfte_percent",
            "tail_gain_eoj_percent",
            "tail_gain_phase_percent",
            "tail_gain_edge_fcd_percent",
            "tail_gain_edge_hfte_percent",
            "tail_gain_occl_fcd_percent",
            "tail_gain_occl_hfte_percent",
            "tail_gain_occl_eoj_percent",
            "tail_gain_occl_phase_percent",
            "tail_gain_hair_fcd_percent",
            "tail_gain_hair_hfte_percent",
            "tail_gain_hair_eoj_percent",
            "tail_gain_hair_phase_percent",
            "tail_gain_band_fcd_percent",
            "tail_gain_band_hfte_percent",
            "tail_gain_band_eoj_percent",
            "tail_gain_band_phase_percent",
            "edge_consistency_gain_percent",
            "edge_attention_gain_mean",
            "edge_attention_gain_std",
            "edge_attention_gain_min",
            "edge_attention_gain_max",
            "edge_attention_gain_last",
            "edge_attention_gain_dev_mean",
            "edge_attention_gain_dev_p95",
            "edge_attention_gain_active_rate",
        ]
        if quick_append_mode and args.quick_csv_output.exists():
            if args.quick_csv_output.stat().st_size == 0:
                quick_write_header = True
            else:
                with args.quick_csv_output.open("r", newline="") as existing_file:
                    reader = csv.reader(existing_file)
                    existing_header = next(reader, None)
                if existing_header == quick_fieldnames:
                    quick_write_header = False
                else:
                    print(
                        "[run_temporal_benchmark] Existing quick-schema CSV header mismatch; "
                        "overwriting with the latest schema."
                    )
                    quick_append_mode = False
                    quick_mode = "w"
                    quick_write_header = True
        with args.quick_csv_output.open(quick_mode, newline="") as quick_file:
            quick_writer = csv.DictWriter(quick_file, fieldnames=quick_fieldnames)
            if not quick_append_mode or quick_write_header:
                quick_writer.writeheader()
            if quick_schema_rows:
                quick_writer.writerows(quick_schema_rows)
        if quick_schema_rows:
            print(f"Quick-schema metrics saved to {args.quick_csv_output}")
        else:
            print(
                "Quick-schema CSV requested but no per-sequence rows were recorded; header only."
            )
        if args.quick_csv_digest:
            try:
                digest_value = _write_file_sha256(
                    args.quick_csv_output, args.quick_csv_digest
                )
            except OSError as exc:
                print(
                    "Failed to write SHA256 digest for "
                    f"{args.quick_csv_output} -> {args.quick_csv_digest}: {exc}"
                )
            else:
                print(
                    "SHA256("
                    f"{args.quick_csv_output.name})={digest_value} saved to {args.quick_csv_digest}"
                )
    print(f"Benchmark duration: {duration_seconds:.1f}s")
    print("\n=== INTERPRETATION ===")
    print("Lower FCD/HFTE = better temporal stability")
    print("Expected: Per-frame > EMA > EC-TSS (higher flicker for per-frame)")
    exit_code = 0
    if fail_on_skip_triggered:
        reason_suffix = ""
        if fail_on_skip_triggered_reasons:
            reason_suffix = f" (reasons: {', '.join(fail_on_skip_triggered_reasons)})"
        print(
            "Fail-on-skip guard triggered; exiting with status code 2."
            f"{reason_suffix}"
        )
        exit_code = 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
