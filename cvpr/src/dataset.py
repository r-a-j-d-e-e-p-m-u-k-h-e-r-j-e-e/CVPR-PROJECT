"""Dataset helpers for image matting evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Array = np.ndarray


def load_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> Array:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Failed to load image: {path}")
    return image


def load_alpha(path: Path) -> Array:
    alpha = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if alpha is None:
        raise FileNotFoundError(f"Failed to load alpha matte: {path}")
    if alpha.ndim == 3:
        alpha = cv2.cvtColor(alpha, cv2.COLOR_BGR2GRAY)
    return alpha


def load_image_pair_paths(
    dataset_root: Path,
    image_dir: str = "images",
    alpha_dir: str = "alpha",
    extensions: Sequence[str] = (".png", ".jpg", ".jpeg"),
) -> List[Tuple[Path, Path]]:
    """Return matched (image, alpha) path tuples."""

    dataset_root = Path(dataset_root)
    image_root = dataset_root / image_dir
    alpha_root = dataset_root / alpha_dir
    if not image_root.exists() or not alpha_root.exists():
        raise FileNotFoundError("Dataset directories are missing")

    matches: List[Tuple[Path, Path]] = []
    for image_path in sorted(image_root.rglob("*")):
        if image_path.suffix.lower() not in extensions:
            continue
        relative = image_path.relative_to(image_root)
        alpha_path = alpha_root / relative.with_suffix(".png")
        if not alpha_path.exists():
            continue
        matches.append((image_path, alpha_path))
    if not matches:
        raise FileNotFoundError("No image/alpha pairs found in dataset")
    return matches


def load_frame_paths(
    dataset_root: Path,
    image_dir: str = "images",
    extensions: Sequence[str] = (".png", ".jpg", ".jpeg"),
) -> List[Path]:
    """Return ordered image paths for sequences that lack ground-truth mattes."""

    dataset_root = Path(dataset_root)
    image_root = dataset_root / image_dir
    if not image_root.exists():
        raise FileNotFoundError(f"Image directory not found: {image_root}")

    frames = [
        path
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ]
    frames = sorted(frames)
    if not frames:
        raise FileNotFoundError(f"No frames with extensions {extensions} found under {image_root}")
    return frames


@dataclass
class MattingSample:
    image_path: Path
    alpha_path: Optional[Path]
    image: Array
    alpha: Optional[Array]


@dataclass
class MattingDataset:
    """In-memory dataset for evaluation loops."""

    pairs: List[Tuple[Path, Path]]
    image_root: Path
    alpha_root: Path

    @classmethod
    def from_root(
        cls,
        dataset_root: Path,
        image_dir: str = "images",
        alpha_dir: str = "alpha",
        extensions: Sequence[str] = (".png", ".jpg", ".jpeg"),
    ) -> "MattingDataset":
        dataset_root = Path(dataset_root)
        image_root = dataset_root / image_dir
        alpha_root = dataset_root / alpha_dir
        pairs = load_image_pair_paths(dataset_root, image_dir, alpha_dir, extensions)
        return cls(pairs=pairs, image_root=image_root, alpha_root=alpha_root)

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self) -> Iterator[MattingSample]:
        for image_path, alpha_path in self.pairs:
            yield MattingSample(
                image_path=image_path,
                alpha_path=alpha_path,
                image=load_image(image_path),
                alpha=load_alpha(alpha_path),
            )

    def __getitem__(self, idx: int) -> MattingSample:
        image_path, alpha_path = self.pairs[idx]
        return MattingSample(
            image_path=image_path,
            alpha_path=alpha_path,
            image=load_image(image_path),
            alpha=load_alpha(alpha_path),
        )


__all__ = [
    "MattingDataset",
    "MattingSample",
    "load_image_pair_paths",
    "load_frame_paths",
    "load_image",
    "load_alpha",
]
