"""Utility helpers for Walsh-Hadamard transforms (WHT)."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _next_power_of_two(value: int) -> int:
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()


def _pad_to_power_of_two(array: np.ndarray) -> Tuple[np.ndarray, int]:
    original_length = array.size
    if _is_power_of_two(original_length):
        return array.copy(), original_length
    padded_length = _next_power_of_two(original_length)
    padded = np.zeros(padded_length, dtype=array.dtype)
    padded[:original_length] = array
    return padded, original_length


def _fwht_inplace(data: np.ndarray) -> None:
    length = data.shape[0]
    if not _is_power_of_two(length):
        raise ValueError("FWHT requires a power-of-two length")
    h = 1
    while h < length:
        step = h * 2
        for start in range(0, length, step):
            for i in range(start, start + h):
                x = data[i]
                y = data[i + h]
                data[i] = x + y
                data[i + h] = x - y
        h = step


def fwht(
    seq: Iterable[float],
    *,
    pad_to_power_of_two: bool = True,
    normalize: bool = False,
) -> np.ndarray:
    """Fast Walsh-Hadamard transform with optional padding & normalization."""
    data = np.asarray(list(seq), dtype=float)
    if data.ndim != 1:
        raise ValueError("fwht expects a 1-D sequence")
    if pad_to_power_of_two:
        data, _ = _pad_to_power_of_two(data)
    else:
        if not _is_power_of_two(data.size):
            raise ValueError("fwht requires pad_to_power_of_two=True or a power-of-two length input")
        data = data.copy()
    _fwht_inplace(data)
    if normalize:
        data /= np.sqrt(data.size)
    return data


def ifwht(
    coeffs: Iterable[float],
    *,
    assume_normalized: bool = False,
    trim_length: int | None = None,
) -> np.ndarray:
    """Inverse fast Walsh-Hadamard transform."""
    data = np.asarray(list(coeffs), dtype=float)
    if data.ndim != 1:
        raise ValueError("ifwht expects a 1-D sequence")
    if not _is_power_of_two(data.size):
        raise ValueError("ifwht requires coefficients with power-of-two length")
    data = data.copy()
    _fwht_inplace(data)
    if assume_normalized:
        data /= np.sqrt(data.size)
    else:
        data /= data.size
    if trim_length is not None:
        data = data[:trim_length]
    return data


def _pad2d_to_power_of_two(array: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    rows, cols = array.shape
    target_rows = rows if _is_power_of_two(rows) else _next_power_of_two(rows)
    target_cols = cols if _is_power_of_two(cols) else _next_power_of_two(cols)
    if target_rows == rows and target_cols == cols:
        return array.copy(), (rows, cols)
    padded = np.zeros((target_rows, target_cols), dtype=array.dtype)
    padded[:rows, :cols] = array
    return padded, (rows, cols)


def _fwht_rows_and_cols_inplace(matrix: np.ndarray) -> None:
    # First across rows
    for row in matrix:
        _fwht_inplace(row)
    # Then down columns
    for col in range(matrix.shape[1]):
        _fwht_inplace(matrix[:, col])


def fwht2d(
    matrix: Iterable[Iterable[float]],
    *,
    pad_to_power_of_two: bool = True,
    normalize: bool = False,
) -> np.ndarray:
    """2D Walsh-Hadamard transform with optional padding."""
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2:
        raise ValueError("fwht2d expects a 2-D matrix")
    if pad_to_power_of_two:
        data, _ = _pad2d_to_power_of_two(data)
    else:
        rows, cols = data.shape
        if not (_is_power_of_two(rows) and _is_power_of_two(cols)):
            raise ValueError("fwht2d requires pad_to_power_of_two=True or power-of-two rows/cols")
        data = data.copy()
    _fwht_rows_and_cols_inplace(data)
    if normalize:
        data /= np.sqrt(data.size)
    return data


def ifwht2d(
    coeffs: Iterable[Iterable[float]],
    *,
    assume_normalized: bool = False,
    trim_shape: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Inverse 2D Walsh-Hadamard transform."""
    data = np.asarray(coeffs, dtype=float)
    if data.ndim != 2:
        raise ValueError("ifwht2d expects a 2-D matrix")
    rows, cols = data.shape
    if not (_is_power_of_two(rows) and _is_power_of_two(cols)):
        raise ValueError("ifwht2d requires power-of-two rows/cols")
    data = data.copy()
    _fwht_rows_and_cols_inplace(data)
    if assume_normalized:
        data /= np.sqrt(data.size)
    else:
        data /= data.size
    if trim_shape is not None:
        trim_rows, trim_cols = trim_shape
        data = data[:trim_rows, :trim_cols]
    return data


__all__ = ["fwht", "ifwht", "fwht2d", "ifwht2d"]
