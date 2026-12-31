"""Synthetic coverage check of the paired 60-day block range for an AUC difference.

The holdout year has about 250 trading days, only about 4 blocks of :data:`uncertainty.BLOCK_DAYS`.
Block-bootstrap ranges built from so few blocks are often too narrow, so the reading rule could call
luck a success. This check measures that on synthetic data only (no market data is read):

* Each trial simulates ``n`` days with clustered onsets (a stress spell after each onset, a 21-day
  calm cooldown before the next) and the 20-day forward target of :mod:`regime_net.labels` (NaN on stress
  days and in the last 20 rows). Two models get exchangeable scores: the same signal on target days plus
  persistent AR(1) noise, correlated between the models. The **true AUC difference is 0** by symmetry.
* The range is built exactly as :func:`evaluate.add_ranges` builds ``auc_gain``: the same
  :func:`uncertainty.block_indices` (60-day blocks, 2000 resamples, seed 0) for both models, percentile
  range, NaN when most resamples are undefined.
* Reported per sample size and level (95% and the holdout's corrected level at K=6,
  :func:`holdout.corrected_level`): how often the range lies wholly above 0 and wholly below 0. Each side
  should be near ``(1 - level) / 2``.

Pre-declared action (idea 42 in the ideas list): if one side exceeds 5% at n=250 (nominal 2.5% for the
95% range), the reading rule should say, before any look, that a 2026-only range is inconclusive. Block
length and resamples are not changed after seeing results. Run with ``python -m regime_net.coverage``.

Holdout-look method (idea 66): the action triggered (one side 12.6% at n=250), so candidate methods are
compared on the same simulation (:func:`run_candidates`, ``--candidates``): shorter percentile blocks,
stationary bootstrap, studentized (bootstrap-t) blocks, and a circular-shift test of the difference
against 0 (a p-value, no range). A miss is a range that excludes the true value 0 (or a shift test that
rejects it). The adopted one, :func:`uncertainty.holdout_interval`, is run through that very function.
The declared action still applies (amendment 2026-12-30): a holdout range claim from fewer than
:data:`evaluate.MIN_HOLDOUT_DAYS_FOR_RANGE` (500) holdout days is inconclusive; the adopted range is
reported for information only.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from regime_net import uncertainty
from regime_net.holdout import corrected_level

SIZES: tuple[int, ...] = (250, 2137)   # holdout-sized sample; the 2015-2025 out-of-sample length
N_TRIALS = 1000
SEED = 42
K = 6
HORIZON = 20
COOLDOWN = 21
ONSET_PROB = 0.012         # chance of an onset on an eligible calm day (~2-3 onsets in 250 days)
STRESS_DAYS = (5, 40)      # stress spell length after an onset, uniform, inclusive
PHI = 0.97                 # AR(1) persistence of the score noise
RHO = 0.5                  # correlation of the two models' noise
SIGNAL = 0.6               # score shift on target days, in noise standard deviations
TRIGGER = 0.05             # pre-declared: one side above this at n=250 triggers the action
LABEL = "SYNTHETIC ONLY: no market data; true AUC difference is 0."


def simulate(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One synthetic dataset: ``(y, score_a, score_b)``. ``y`` is 1/0, NaN where unknown."""
    stress = np.zeros(n, dtype=bool)
    onset = np.zeros(n, dtype=bool)
    calm_run, t = COOLDOWN, 0
    while t < n:
        if calm_run >= COOLDOWN and rng.random() < ONSET_PROB:
            onset[t] = True
            length = int(rng.integers(STRESS_DAYS[0], STRESS_DAYS[1] + 1))
            stress[t: t + length] = True
            t += length
            calm_run = 0
            continue
        calm_run += 1
        t += 1
    y = onset_target(onset, stress)
    noise = ar_noise(n, rng)
    signal = SIGNAL * np.nan_to_num(y)
    return y, signal + noise[:, 0], signal + noise[:, 1]


def onset_target(onset: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """The 20-day forward onset target: 1 if an onset falls in the next ``HORIZON`` days, NaN on stress
    days and in the last ``HORIZON`` rows."""
    n = len(onset)
    y = np.full(n, np.nan)
    for i in range(n - HORIZON):
        y[i] = float(onset[i + 1: i + 1 + HORIZON].any())
    y[stress] = np.nan
    return y


def ar_noise(n: int, rng: np.random.Generator, phi: float = PHI, rho: float = RHO) -> np.ndarray:
    """Two AR(1) noise series, shape ``(n, 2)``, unit stationary variance, shocks correlated ``rho``."""
    shocks = rng.standard_normal((n, 2))
    shocks[:, 1] = rho * shocks[:, 0] + np.sqrt(1 - rho * rho) * shocks[:, 1]
    noise = np.empty_like(shocks)
    noise[0] = shocks[0]
    scale = np.sqrt(1 - phi * phi)
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + scale * shocks[i]
    return noise


def resample_counts(n: int) -> np.ndarray:
    """How often each row appears in each of the evaluate resamples, shape ``(N_RESAMPLES, n)``."""
    idx = uncertainty.block_indices(n)
    r = idx.shape[0]
    flat = (np.arange(r)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=r * n).reshape(r, n).astype(np.float64)


def resampled_auc(counts: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """AUC on every resample at once, equal to ``evaluate._auc`` on the resampled rows (scores untied).

    Rows with unknown ``y`` are dropped, as in :func:`evaluate.add_ranges`. NaN without both classes.
    """
    known = np.flatnonzero(np.isfinite(y))
    pos, neg = known[y[known] > 0.5], known[y[known] <= 0.5]
    neg = neg[np.argsort(s[neg], kind="stable")]
    cn = np.cumsum(counts[:, neg], axis=1)          # resampled negatives up to each sorted negative
    cn = np.concatenate([np.zeros((len(counts), 1), dtype=cn.dtype), cn], axis=1)
    j = np.searchsorted(s[neg], s[pos], side="left")   # negatives with a strictly lower score
    cp = counts[:, pos]
    wp, wn = cp.sum(axis=1), cn[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((wp > 0) & (wn > 0), (cp * cn[:, j]).sum(axis=1) / (wp * wn), np.nan)


def percentile_range(values: np.ndarray, level: float) -> tuple[float, float]:
    """The same range as :func:`uncertainty.interval` from precomputed resample values."""
    finite = values[np.isfinite(values)]
    if len(finite) < len(values) / 2:
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    lo, hi = np.quantile(finite, [tail, 1 - tail])
    return float(lo), float(hi)


def run_coverage(sizes: Sequence[int] = SIZES, n_trials: int = N_TRIALS, seed: int = SEED,
                 k: int = K) -> pd.DataFrame:
    """One row per (n, level): trials, undefined ranges, share above 0, share below 0, coverage of 0."""
    levels = {"95%": 0.95, f"corrected K={k}": corrected_level(k)}
    rows = []
    for n in sizes:
        rng = np.random.default_rng([seed, n])
        counts = resample_counts(n)
        hits = {name: {"above": 0, "below": 0, "undefined": 0} for name in levels}
        for _ in range(n_trials):
            y, sa, sb = simulate(n, rng)
            diff = resampled_auc(counts, y, sa) - resampled_auc(counts, y, sb)
            for name, level in levels.items():
                lo, hi = percentile_range(diff, level)
                h = hits[name]
                if not np.isfinite(lo):
                    h["undefined"] += 1
                elif lo > 0:
                    h["above"] += 1
                elif hi < 0:
                    h["below"] += 1
        for name, level in levels.items():
            h = hits[name]
            judged = n_trials - h["undefined"]
            rows.append({
                "n": n, "level": name, "nominal_each_side": (1 - level) / 2, "n_trials": n_trials,
                "n_undefined": h["undefined"],
                "above_0": h["above"] / judged if judged else float("nan"),
                "below_0": h["below"] / judged if judged else float("nan"),
                "covers_0": 1 - (h["above"] + h["below"]) / judged if judged else float("nan"),
            })
    return pd.DataFrame(rows).set_index(["n", "level"])


# --------------------------------------------------------------------------- candidate methods

ADOPTED = "t_block60"
SHIFT_MIN = 20     # circular-shift test: shifts of the target from SHIFT_MIN to n - SHIFT_MIN days


def stationary_indices(n: int, mean_block: float, n_resamples: int = uncertainty.N_RESAMPLES,
                       seed: int = uncertainty.SEED) -> np.ndarray:
    """Stationary-bootstrap rows (geometric block lengths with mean ``mean_block``, circular)."""
    rng = np.random.default_rng(seed)
    new = rng.random((n_resamples, n)) < 1 / mean_block
    new[:, 0] = True
    starts = rng.integers(0, n, size=(n_resamples, n))
    out = np.empty((n_resamples, n), dtype=np.int64)
    cur = starts[:, 0]
    for t in range(n):
        cur = np.where(new[:, t], starts[:, t], (cur + 1) % n)
        out[:, t] = cur
    return out


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(uncertainty.auc_parts(np.ones((1, len(y))), y, s)[0][0])


def shift_pvalue(y: np.ndarray, sa: np.ndarray, sb: np.ndarray, min_shift: int = SHIFT_MIN
                 ) -> tuple[float, float]:
    """Circular-shift test of AUC(a) - AUC(b) = 0: ``(observed difference, two-sided p)``.

    The target (with its unknown days) is rotated against both scores by every shift from
    ``min_shift`` to ``n - min_shift``; p counts shifted differences at least as large in size.
    """
    obs = _auc(y, sa) - _auc(y, sb)
    null = np.array([_auc(r, sa) - _auc(r, sb)
                     for r in (np.roll(y, k) for k in range(min_shift, len(y) - min_shift + 1))])
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or not len(null):
        return float("nan"), float("nan")
    return float(obs), float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))


def candidates(n: int) -> dict[str, Any]:
    """Name -> method ``(y, sa, sb, level) -> (lo, hi)`` or, for the shift test, a p-value rule.

    Percentile methods share precomputed resample counts; ``t_block*`` is
    :func:`uncertainty.holdout_interval` at that block length.
    """
    def percentile(idx):
        counts = uncertainty.resample_counts(idx, n)
        return lambda y, sa, sb, level: percentile_range(
            resampled_auc(counts, y, sa) - resampled_auc(counts, y, sb), level)

    def studentized(block):
        return lambda y, sa, sb, level: uncertainty.holdout_interval(y, sa, sb, level, block=block)

    out: dict[str, Any] = {f"pct_block{b}": percentile(uncertainty.block_indices(n, b)) for b in (60, 20, 10)}
    out |= {f"stationary{b}": percentile(stationary_indices(n, b)) for b in (20, 10)}
    out |= {f"t_block{b}": studentized(b) for b in (60, 40, 30, 20, 10)}
    out["shift_test"] = "shift"
    return out


def run_candidates(n: int = 250, n_trials: int = N_TRIALS, seed: int = SEED, k: int = K,
                   names: Sequence[str] | None = None) -> pd.DataFrame:
    """Miss rates of every candidate on the same simulated trials (seed as :func:`run_coverage`).

    One row per (method, level): nominal miss rate, observed miss rate (share of judged trials whose
    range excludes 0), each side, and undefined trials (inconclusive, not counted as misses).
    """
    levels = {"95%": 0.95, f"corrected K={k}": corrected_level(k)}
    methods = candidates(n)
    names = list(names) if names is not None else list(methods)
    hits = {(m, lv): {"above": 0, "below": 0, "undefined": 0} for m in names for lv in levels}
    rng = np.random.default_rng([seed, n])
    for _ in range(n_trials):
        y, sa, sb = simulate(n, rng)
        for m in names:
            method = methods[m]
            shift = shift_pvalue(y, sa, sb) if method == "shift" else None
            for lv, level in levels.items():
                h = hits[(m, lv)]
                if shift is not None:
                    d, p = shift
                    if not np.isfinite(p):
                        h["undefined"] += 1
                    elif p < 1 - level:
                        h["above" if d > 0 else "below"] += 1
                    continue
                lo, hi = method(y, sa, sb, level)
                if not np.isfinite(lo):
                    h["undefined"] += 1
                elif lo > 0:
                    h["above"] += 1
                elif hi < 0:
                    h["below"] += 1
    rows = []
    for (m, lv), h in hits.items():
        judged = n_trials - h["undefined"]
        miss, above, below = (c / judged if judged else float("nan")
                              for c in (h["above"] + h["below"], h["above"], h["below"]))
        rows.append({"method": m, "level": lv, "nominal_miss": 1 - levels[lv], "n_trials": n_trials,
                     "n_undefined": h["undefined"], "miss": miss, "above_0": above, "below_0": below})
    return pd.DataFrame(rows).set_index(["method", "level"])


def qualifies(table: pd.DataFrame, tol: float = 0.01) -> list[str]:
    """Methods whose miss rate is within ``tol`` of nominal at every level (idea 66's bar)."""
    ok = (table["miss"] - table["nominal_miss"]).abs() <= tol
    return [m for m, good in ok.groupby(level="method", sort=False).all().items() if good]


def action_triggered(table: pd.DataFrame, n: int = 250, trigger: float = TRIGGER) -> bool | None:
    """Pre-declared check: does one side of the 95% range exceed ``trigger`` at ``n``? None if not run."""
    if (n, "95%") not in table.index:
        return None
    row = table.loc[(n, "95%")]
    return bool(max(row["above_0"], row["below_0"]) > trigger)


def summary(table: pd.DataFrame) -> dict[str, Any]:
    return {"table": table.reset_index().to_dict(orient="records"),
            "action_triggered": action_triggered(table)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m regime_net.coverage",
                                     description="Synthetic coverage of the paired 60-day block AUC range")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--k", type=int, default=K, help="family size for the corrected level")
    parser.add_argument("--candidates", action="store_true",
                        help="compare the holdout-look candidate methods at the first --sizes value")
    args = parser.parse_args(argv)
    if args.candidates:
        table = run_candidates(args.sizes[0], args.trials, args.seed, args.k)
        print(LABEL)
        print(f"Holdout-look candidates at n={args.sizes[0]}, {args.trials} trials, seed {args.seed}. "
              "miss should be near nominal_miss.")
        print(table.round(4).to_string())
        good = qualifies(table)
        print(f"\nWithin 1 point of nominal at both levels: {', '.join(good) or 'none'}. "
              f"Adopted for holdout looks: {ADOPTED} ({uncertainty.HOLDOUT_METHOD}).")
        return
    table = run_coverage(args.sizes, args.trials, args.seed, args.k)
    print(LABEL)
    print(f"Paired block range ({uncertainty.BLOCK_DAYS}-day blocks, {uncertainty.N_RESAMPLES} resamples) "
          f"of an AUC difference, {args.trials} trials per size, seed {args.seed}. Each side should be "
          "near nominal_each_side; covers_0 near the level.")
    print(table.round(4).to_string())
    triggered = action_triggered(table)
    if triggered is None:
        print("\nPre-declared check not run (n=250 not in --sizes).")
    elif triggered:
        print(f"\nPre-declared action TRIGGERED: one side of the 95% range exceeds {TRIGGER:.0%} at n=250. "
              "A 2026-only range should be read as inconclusive "
              "(add this to the reading rule before any look).")
    else:
        print(f"\nPre-declared action not triggered: both sides of the 95% range are at most {TRIGGER:.0%} "
              "at n=250.")


if __name__ == "__main__":
    main()
