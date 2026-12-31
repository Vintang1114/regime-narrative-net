"""Synthetic power check of the paired 60-day block range for an AUC gain (idea 82).

The add-on tests (:mod:`regime_net.incremental`, :mod:`regime_net.crossasset`) compare an add-on with the
volatility baseline on about 1772 scored days that hold only about 6 onsets (about 120 positive days in
the 20-day windows). This check asks how large a true AUC gain the paired 95% range could even detect
there. Synthetic data only (no market data is read):

* Each trial places exactly ``n_onsets`` onsets at random in ``n_days`` days, each followed by a stress
  spell and a calm cooldown (the generator rules of :mod:`regime_net.coverage`), and builds the same
  20-day forward target (NaN on stress days and in the last 20 rows), so each onset gives 20 positive days.
* Baseline and add-on scores are a shift on target days plus the persistent AR(1) noise of
  :func:`coverage.ar_noise` (correlated between the two). The shift of each is solved per trial so its
  **expected AUC given the target path** is exactly the requested value: a positive day ``i`` and a
  negative day ``j`` are ordered correctly with probability ``Phi(d / sqrt(2 (1 - phi^|i - j|)))``.
  The baseline AUC is :data:`BASELINE_AUC`; the add-on's is the baseline plus the true gain.
* The range is built as :func:`evaluate.add_ranges` builds ``auc_gain``: :func:`uncertainty.block_indices`
  (60-day blocks, 2000 resamples, seed 0) for both scores, percentile range at 95%, NaN when most
  resamples are undefined. Power is the share of trials whose range lies wholly above 0 (an undefined
  range counts as not detected). The gain-0 row is the false-positive rate (nominal 2.5%).

All gains share each trial's target path and noise (common random numbers), so in every trial the
range's lower end can only rise with the gain and power is non-decreasing in the gain.
Run with ``python -m regime_net.power``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

from regime_net import uncertainty
from regime_net.coverage import (
    COOLDOWN,
    HORIZON,
    PHI,
    STRESS_DAYS,
    ar_noise,
    onset_target,
    percentile_range,
    resample_counts,
    resampled_auc,
)

BASELINE_AUC = 0.79                         # raw volatility AUC in the results table, about 0.791
GAINS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15)
DESIGNS: tuple[tuple[int, int], ...] = ((6, 1772), (11, 4000))   # (onsets, days): development; from 2005
N_TRIALS = 300
SEED = 82
LEVEL = 0.95
LABEL = "SYNTHETIC ONLY: no market data; power of the paired 60-day block range for a true AUC gain."


def place_onsets(n_days: int, n_onsets: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Exactly ``n_onsets`` onsets, uniform over the valid placements: ``(onset, stress)`` flags.

    Each onset is at least ``HORIZON`` days in and at most ``n_days - HORIZON - 1``, and follows the
    previous stress spell by at least ``COOLDOWN`` calm days, so all its 20 target days are scored.
    """
    lengths = rng.integers(STRESS_DAYS[0], STRESS_DAYS[1] + 1, size=n_onsets)
    first, last = HORIZON, n_days - HORIZON - 1
    min_gaps = lengths[:-1] + COOLDOWN
    slack = last - first - int(min_gaps.sum())
    if slack < 0:
        raise ValueError(f"{n_onsets} onsets do not fit in {n_days} days")
    extra = np.sort(rng.integers(0, slack + 1, size=n_onsets))
    starts = first + extra + np.concatenate([[0], np.cumsum(min_gaps)])
    onset = np.zeros(n_days, dtype=bool)
    stress = np.zeros(n_days, dtype=bool)
    onset[starts] = True
    for s, length in zip(starts, lengths, strict=True):
        stress[s: s + length] = True
    return onset, stress


def lag_weights(y: np.ndarray, phi: float = PHI) -> tuple[np.ndarray, np.ndarray]:
    """``(pair counts, noise sd of the score difference)`` per positive-negative lag ``|i - j| >= 1``."""
    n = len(y)
    pos = (y > 0.5).astype(np.float64)
    neg = (y <= 0.5).astype(np.float64)        # NaN compares False: unknown days are neither
    full = np.correlate(neg, pos, mode="full")  # full[k + n - 1]: pairs with neg index - pos index = k
    counts = full[n:] + full[: n - 1][::-1]   # lags 1..n-1, both directions
    lags = np.arange(1, n)
    keep = counts > 0.5
    return counts[keep], np.sqrt(2 * (1 - phi ** lags[keep]))


def expected_auc(shift: float, weights: np.ndarray, sd: np.ndarray) -> float:
    """Expected AUC given the target path for a score ``shift * y + AR(1) noise``."""
    return float(np.dot(weights, ndtr(shift / sd)) / weights.sum())


def solve_shift(target_auc: float, weights: np.ndarray, sd: np.ndarray, hi: float = 50.0) -> float:
    """The shift whose :func:`expected_auc` equals ``target_auc`` (bisection; AUC rises with the shift)."""
    if not 0.5 <= target_auc < 1:
        raise ValueError("target AUC must be in [0.5, 1)")
    lo = 0.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if expected_auc(mid, weights, sd) < target_auc:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(n_days: int, n_onsets: int, rng: np.random.Generator, baseline_auc: float = BASELINE_AUC,
             gains: Sequence[float] = GAINS) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """One trial: ``(y, baseline score, {gain: add-on score})`` sharing one target path and noise."""
    onset, stress = place_onsets(n_days, n_onsets, rng)
    y = onset_target(onset, stress)
    noise = ar_noise(n_days, rng)
    w, sd = lag_weights(y)
    y01 = np.nan_to_num(y)
    base = solve_shift(baseline_auc, w, sd) * y01 + noise[:, 0]
    addon = {g: solve_shift(baseline_auc + g, w, sd) * y01 + noise[:, 1] for g in gains}
    return y, base, addon


def run_power(designs: Sequence[tuple[int, int]] = DESIGNS, gains: Sequence[float] = GAINS,
              n_trials: int = N_TRIALS, seed: int = SEED, baseline_auc: float = BASELINE_AUC,
              level: float = LEVEL) -> pd.DataFrame:
    """One row per (onsets, days, gain): power, undefined ranges and the mean sample AUCs."""
    rows = []
    for n_onsets, n_days in designs:
        rng = np.random.default_rng([seed, n_onsets, n_days])
        counts = resample_counts(n_days)
        above = dict.fromkeys(gains, 0)
        undefined = dict.fromkeys(gains, 0)
        auc_a: list[float] = []
        auc_b: dict[float, list[float]] = {g: [] for g in gains}
        for _ in range(n_trials):
            y, base, addon = simulate(n_days, n_onsets, rng, baseline_auc, gains)
            ra = resampled_auc(counts, y, base)
            auc_a.append(_auc(y, base))
            for g in gains:
                lo, _ = percentile_range(resampled_auc(counts, y, addon[g]) - ra, level)
                auc_b[g].append(_auc(y, addon[g]))
                if not np.isfinite(lo):
                    undefined[g] += 1
                elif lo > 0:
                    above[g] += 1
        for g in gains:
            rows.append({
                "n_onsets": n_onsets, "n_days": n_days, "true_gain": g, "n_trials": n_trials,
                "n_undefined": undefined[g], "power": above[g] / n_trials,
                "mean_auc_base": float(np.mean(auc_a)), "mean_auc_addon": float(np.mean(auc_b[g])),
            })
    return pd.DataFrame(rows).set_index(["n_onsets", "n_days", "true_gain"])


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    """Sample AUC on the known rows (scores untied), as ``evaluate._auc``."""
    return float(resampled_auc(np.ones((1, len(y))), y, s)[0])


def reading(table: pd.DataFrame) -> list[str]:
    """One plain line per design, e.g. 'With 6 onsets, a gain of 0.10 is detected 40% of the time'."""
    lines = []
    for (n_onsets, n_days), part in table.groupby(level=["n_onsets", "n_days"], sort=False):
        power = part["power"].droplevel(["n_onsets", "n_days"])
        gains = [g for g in power.index if g > 0]
        detected = ", ".join(f"a gain of {g:.2f} is detected {power[g]:.0%} of the time" for g in gains)
        fp = f"; false positives at gain 0: {power[0.0]:.0%} (nominal 2.5%)" if 0.0 in power.index else ""
        lines.append(f"With {n_onsets} onsets ({n_days} days), {detected}{fp}.")
    return lines


def _design(text: str) -> tuple[int, int]:
    onsets, days = text.split(":")
    return int(onsets), int(days)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m regime_net.power",
                                     description="Synthetic power of the paired 60-day block AUC range")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gains", type=float, nargs="+", default=list(GAINS))
    parser.add_argument("--designs", type=_design, nargs="+", default=list(DESIGNS),
                        metavar="ONSETS:DAYS", help="e.g. 6:1772 11:4000")
    parser.add_argument("--baseline-auc", type=float, default=BASELINE_AUC)
    args = parser.parse_args(argv)
    table = run_power(args.designs, args.gains, args.trials, args.seed, args.baseline_auc)
    print(LABEL)
    print(f"Paired block range ({uncertainty.BLOCK_DAYS}-day blocks, {uncertainty.N_RESAMPLES} resamples, "
          f"95%), baseline AUC {args.baseline_auc}, {args.trials} trials per design, seed {args.seed}. "
          "power = share of trials whose range is wholly above 0.")
    print(table.round(4).to_string())
    print()
    for line in reading(table):
        print(line)


if __name__ == "__main__":
    main()
