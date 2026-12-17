"""Shared checks at the boundaries of the numerical API."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def vector(data: ArrayLike, name: str, *, size: int | None = None) -> Vector:
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 1 or not a.size:
        raise ValueError(f"{name} must be a nonempty vector, got shape {a.shape}")
    if size is not None and a.size != size:
        raise ValueError(f"{name} must have length {size}, got {a.size}")
    if not np.all(np.isfinite(a)):
        raise FloatingPointError(f"{name} contains a nonfinite value")
    return a


def matrix(data: ArrayLike) -> NDArray[np.float64]:
    a = np.array(data, dtype=np.float64, copy=True)
    if a.ndim != 2 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("matrix must be a nonempty, finite 2-D array")
    return a
