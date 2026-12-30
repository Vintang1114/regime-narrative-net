"""Uncertainty ranges for metrics computed on daily, overlapping data.

Neighboring days share most of their outcome window, so treating them as independent would make
ranges far too narrow. We resample whole blocks of consecutive days instead. With only a few blocks
the ranges are still rough, and usually too narrow.

Holdout looks (about 250 days, ~4 blocks) use :func:`holdout_interval` instead of :func:`interval`: the
same paired 60-day block resamples, studentized (bootstrap-t). Its coverage was measured with
``python -m regime_net.coverage --candidates`` before any look; see the Reading rule in
``docs/HOLDOUT_LOG.md``. Development-period ranges keep :func:`interval`.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt
from typing import Any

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


HOLDOUT_METHOD = "studentized paired 60-day block bootstrap (bootstrap-t), 2000 resamples, seed 0"


def resample_counts(idx: np.ndarray, n: int) -> np.ndarray:
    """How often each of ``n`` rows appears in each resample of ``idx``, shape ``(len(idx), n)``."""
    r = idx.shape[0]
    flat = (np.arange(r)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=r * n).reshape(r, n).astype(np.float64)


def auc_parts(counts: np.ndarray, y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted AUC per row of ``counts`` and each row's linearized share of it.

    ``y`` is 1/0 with NaN where unknown (those rows are dropped); ties count one half, so a row of
    ones gives ``evaluate._auc``. Returns ``(auc, psi)``: ``auc`` shape ``(R,)`` (NaN without both
    classes) and ``psi`` shape ``(R, n)``, where one copy of row ``i`` moves the AUC by about
    ``psi[:, i]`` (a positive: share of negatives below it minus the AUC, over the positive count; a
    negative: share of positives above it minus the AUC, over the negative count; 0 if unknown).
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    r, n = counts.shape
    known = np.flatnonzero(np.isfinite(y))
    pos, neg = known[y[known] > 0.5], known[y[known] <= 0.5]
    psi = np.zeros((r, n))
    if not len(pos) or not len(neg):
        return np.full(r, np.nan), psi

    def cum(rows):
        rows = rows[np.argsort(s[rows], kind="stable")]
        c = np.cumsum(counts[:, rows], axis=1)
        return s[rows], np.concatenate([np.zeros((r, 1)), c], axis=1)

    s_neg, c_neg = cum(neg)
    s_pos, c_pos = cum(pos)
    wn, wp = c_neg[:, -1], c_pos[:, -1]
    lo, hi = np.searchsorted(s_neg, s[pos], "left"), np.searchsorted(s_neg, s[pos], "right")
    below = (c_neg[:, lo] + c_neg[:, hi]) / 2                  # negatives below, ties one half
    lo, hi = np.searchsorted(s_pos, s[neg], "left"), np.searchsorted(s_pos, s[neg], "right")
    above = wp[:, None] - (c_pos[:, lo] + c_pos[:, hi]) / 2    # positives above, ties one half
    with np.errstate(invalid="ignore", divide="ignore"):
        f, g = below / wn[:, None], above / wp[:, None]
        auc = np.where((wp > 0) & (wn > 0), (counts[:, pos] * f).sum(axis=1) / wp, np.nan)
        psi[:, pos] = (f - auc[:, None]) / wp[:, None]
        psi[:, neg] = (g - auc[:, None]) / wn[:, None]
    return auc, np.nan_to_num(psi)


def _block_se(psi: np.ndarray, rows: np.ndarray, block: int) -> np.ndarray:
    """Standard error from sums of ``psi`` over consecutive runs of ``block`` positions of ``rows``."""
    vals = np.take_along_axis(psi, rows, axis=1)
    n_blocks = -(-rows.shape[1] // block)
    padded = np.zeros((len(vals), n_blocks * block))
    padded[:, :rows.shape[1]] = vals
    return np.sqrt((padded.reshape(len(vals), n_blocks, block).sum(axis=2) ** 2).sum(axis=1))


def holdout_interval(
    y: Any, score: Any, base: Any, level: float = 0.95, *,
    block: int = BLOCK_DAYS, n_resamples: int = N_RESAMPLES, seed: int = SEED,
) -> tuple[float, float]:
    """Range at ``level`` for AUC(``score``) minus AUC(``base``) on one holdout look (bootstrap-t).

    ``y`` is the 1/0 target per day (NaN unknown, dropped); the three arrays cover the same days in
    order. Resamples are :func:`block_indices` (paired: the same rows for both scores). Each
    resample's difference is studentized by its own block standard error (sums of the linearized
    AUC shares over its ``block``-day blocks); the range is the observed difference minus the
    t quantiles times the observed sample's standard error (non-overlapping ``block``-day blocks).
    NaN if the difference or its standard error is undefined, or most resamples are.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    nan = (float("nan"), float("nan"))
    if n == 0:
        return nan
    one = np.ones((1, n))
    a0, pa0 = auc_parts(one, y, score)
    b0, pb0 = auc_parts(one, y, base)
    d0 = float(a0[0] - b0[0])
    se0 = float(_block_se(pa0 - pb0, np.arange(n)[None, :], block)[0])
    if not np.isfinite(d0) or not se0 > 0:
        return nan
    idx = block_indices(n, block, n_resamples, seed)
    counts = resample_counts(idx, n)
    a, pa = auc_parts(counts, y, score)
    b, pb = auc_parts(counts, y, base)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (a - b - d0) / _block_se(pa - pb, idx, block)
    t = t[np.isfinite(t)]
    if len(t) < n_resamples / 2:
        return nan
    tail = (1 - level) / 2
    q_lo, q_hi = np.quantile(t, [tail, 1 - tail])
    return d0 - float(q_hi) * se0, d0 - float(q_lo) * se0


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a success rate from a handful of separate events."""
    if n == 0:
        return float("nan"), float("nan")
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, mid - half), min(1.0, mid + half)
