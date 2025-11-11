"""Utilities for filtering video sequences from the CLI."""
from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


def load_sequence_patterns(
    cli_patterns: Optional[Sequence[str]] = None,
    list_path: Optional[Path] = None,
) -> List[str]:
    """Collect unique, non-empty sequence patterns from CLI args and files."""

    patterns: List[str] = []
    if cli_patterns:
        for pattern in cli_patterns:
            if not pattern:
                continue
            normalized = pattern.strip()
            if normalized:
                patterns.append(normalized)
    if list_path:
        with Path(list_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                patterns.append(line)
    return patterns


def _match_any(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def filter_items_by_sequence(
    items: Iterable[T],
    patterns: Sequence[str],
    key: Callable[[T], str],
) -> Tuple[List[T], List[str]]:
    """Filter ``items`` by glob-style ``patterns`` using the provided ``key``."""

    items_list = list(items)
    if not patterns:
        return items_list, []

    filtered = [item for item in items_list if _match_any(key(item), patterns)]

    unmatched: List[str] = []
    names = [key(item) for item in items_list]
    for pattern in patterns:
        if not _match_any_list(names, pattern):
            unmatched.append(pattern)
    return filtered, unmatched


def _match_any_list(names: Sequence[str], pattern: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for name in names)


__all__ = ["load_sequence_patterns", "filter_items_by_sequence"]
