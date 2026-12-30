"""Uncertainty ranges for metrics computed on daily, overlapping data.

Neighboring days share most of their outcome window, so treating them as independent would make
ranges far too narrow. We resample whole blocks of consecutive days instead. With only a few blocks
the ranges are still rough, and usually too narrow.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt

import numpy as np

BLOCK_DAYS = 60          # three times the 20-day outcome window
N_RESAMPLES = 2000
SEED = 0


def block_indices(
    n: int, block: int = BLOCK_DAYS, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> np.ndarray:
    """Row positions for circular block resampling, shape ``(n_resamples, n)``.

    Use the same indices for every model, so that differences between models are paired.
    """
    if n < 1 or block < 1:
        raise ValueError("n and block must be >= 1")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_resamples, -(-n // block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_resamples, -1)[:, :n]


def interval(
    stat: Callable[[np.ndarray], float], idx: np.ndarray, level: float = 0.95
) -> tuple[float, float]:
    """Percentile range of ``stat(rows)`` over the resamples. NaN if most resamples are undefined."""
    values = np.array([stat(rows) for rows in idx], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < len(idx) / 2:
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    lo, hi = np.quantile(values, [tail, 1 - tail])
    return float(lo), float(hi)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a success rate from a handful of separate events."""
    if n == 0:
        return float("nan"), float("nan")
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, mid - half), min(1.0, mid + half)
