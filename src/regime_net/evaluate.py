"""Walk-forward evaluation: does a score warn of regime-shift onsets out of sample?

Protocol (the same for every model):

* Each model produces one causal daily **score** (higher = more alarm). The score at ``t`` uses
  only returns ``<= t``; the causality tests check this.
* **Expanding window.** For a fold starting at row ``i``, the model learns an alert threshold
  (the one that maximizes F1) from the training rows, then flags the next ``step`` rows as alerts.
* **Same days.** Scores are first cut to the dates every model has (:func:`align_scores`), so all
  models share the same training rows, folds and test days despite different warm-up lengths.
* **Purge.** A target ``y_t`` looks ``horizon`` days ahead, so it is first known at
  ``t + horizon``. Training therefore uses only rows ``< i - horizon``. Without this purge,
  the last ``horizon`` training labels would leak the test period.
* **Test start.** With ``EVAL_START_DATE`` set, test folds begin there. Use a date after the
  LLM's training cutoff so the math and narrative models are compared on the same period.
* **Holdout.** Only days up to ``--end`` (default 2025-12-31) are used; returns after it are dropped
  before labels and scores are built. Reaching the locked holdout needs ``--holdout-look IDEA_ID``
  (see :mod:`regime_net.holdout` and ``docs/HOLDOUT_LOG.md``). A look is read on the holdout days
  only, with the range at level ``1 - 0.05 / K`` deciding (:func:`look_result`). Only ids in
  :data:`LOOK_MODELS`, whose declared metric this run computes, can be looked at.
* **Episodes.** After the metrics, :func:`episode_table` shows, for each fixed past stress episode in
  :data:`EPISODES`, the labelled onset and whether each model's out-of-sample alerts warned of it.
* **Vol regimes (exploratory).** :func:`regime_breakdown` splits the out-of-sample days into terciles
  of 20-day SPY realized vol, with cut points fixed from the pre-test days only, and compares AUCs per
  bucket. Not pre-registered: every bucket is shown and none should be traded on its own.
* **Chance check.** :func:`chance_recall` asks whether event recall and daily precision beat chance:
  each model's out-of-sample alert path is circularly shifted (alert count kept, onsets fixed) and the
  real values are compared with the shifted ones. One-sided p-values, not adjusted across models.
* Every model's walk-forward run is logged in the ``runs`` table, along with the label spec fingerprint.

Models:
* ``vol_spike_20d``: trivial baseline, the causal robust z-score of 20-day realized volatility.
* ``vol_spike_persist3``: variant of ``vol_spike_20d`` (holdout log idea ``vol_spike_persist3``). It
  alerts on ``t`` only when the ``vol_spike_20d`` rule fired on each of the ``k = 3`` consecutive
  trading days ``t-2 .. t``, all judged against the threshold ``vol_spike_20d`` learned for the fold
  that holds ``t``. Its score is the minimum ``vol_spike_20d`` score over those days, so the alert is
  exactly ``score > threshold``. ``k`` is fixed in advance and nothing else is fitted.
* ``hankel_dmd_shift``: :func:`regime_net.dmd.shift_score`.
* ``dmd_recon_error``: causal robust z-score of the Hankel-DMD one-step reconstruction error. High
  means the recent dynamics are fitted unusually badly. Defined before it was scored; nothing tuned.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from regime_net import db, dmd, holdout, labels, uncertainty
from regime_net.config import Settings
from regime_net.holdout import DEFAULT_END, check_holdout

log = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("vol_spike_20d", "hankel_dmd_shift", "dmd_recon_error")

# Variant built from vol_spike_20d's walk-forward fit (no threshold of its own).
# Declared in docs/HOLDOUT_LOG.md (idea vol_spike_persist3) before it was run; k is never varied.
PERSIST_K = 3
PERSIST_BASE = "vol_spike_20d"
PERSIST_MODEL = "vol_spike_persist3"
# Every row run_evaluation reports, in order: the variant sits next to its base model.
REPORTED: tuple[str, ...] = (PERSIST_BASE, PERSIST_MODEL, "hankel_dmd_shift", "dmd_recon_error")

# Holdout ids whose declared metric (auc_gain vs vol_spike_20d) this run computes, and the model
# that carries it. Every other id is refused: its one look would be read without its corrected range.
LOOK_MODELS: dict[str, str] = {"vol_spike_persist3": PERSIST_MODEL}
# Range claims of a holdout look need at least this many scored holdout days. The coverage action
# declared in advance (regime_net.coverage, idea 42: "if one side exceeds 5% at n=250, a 2026-only range
# is read as inconclusive") triggered at 12.6%, so a look on fewer days is "inconclusive" whatever its
# range shows (docs/HOLDOUT_LOG.md, amendment 2026-12-30). The range is still reported.
MIN_HOLDOUT_DAYS_FOR_RANGE = 500

# Past stress episodes (first day, last day) for the alert table.
# Fixed 2026-12-30, never moved after results are seen.
EPISODES: tuple[tuple[str, str], ...] = (
    ("2018-02-01", "2018-02-28"),
    ("2018-10-01", "2018-12-31"),
    ("2020-02-15", "2020-04-30"),
    ("2022-01-01", "2022-10-31"),
)
EPISODE_LOOKBACK = 20   # trading days before the onset (plus the onset day) that count as a warning

REGIME_MIN_POSITIVES = 10   # buckets with fewer positive days get "too few events" and no AUC
REGIME_PAIR = ("hankel_dmd_shift", "vol_spike_20d")   # paired AUC difference: first minus second
CHANCE_SHIFTS = 2000
CHANCE_MARGIN = 63   # shifts are drawn from [margin, n - margin] so no shift is close to zero
CHANCE_NOTE = "one-sided, not adjusted across models; min p = 1/(n_shifts+1)"

REGIME_LABEL = ("EXPLORATORY: not pre-registered; every bucket is shown; "
                "do not build a strategy from one bucket.")


@dataclass(frozen=True)
class WalkForwardConfig:
    min_train: int = 504          # ~2 trading years before the first test fold
    step: int = 63                # ~1 quarter per test fold
    test_start: date | None = None
    dmd_window: int = 60
    dmd_delays: int = 5
    score_lookback: int = 252
    score_min_periods: int = 60
    vol_window: int = 20


# --------------------------------------------------------------------------- scores


def vol_spike_score(
    ref_returns: pd.Series, window: int = 20, lookback: int = 252, min_periods: int = 60
) -> pd.Series:
    """Trivial baseline: how unusual today's 20-day realized vol is compared with the past year."""
    rv = labels.realized_vol(ref_returns, window)
    return dmd.causal_robust_z(rv, lookback, min_periods).rename("vol_spike_20d")


def persistence_score(score: pd.Series, k: int = PERSIST_K) -> pd.Series:
    """Minimum of ``score`` over the ``k`` trading days ending at ``t`` (NaN until ``k`` days exist).

    ``persistence_score > thr`` on ``t`` exactly when ``score > thr`` on each of those ``k`` days.
    Uses only scores ``<= t``.
    """
    return score.rolling(k, min_periods=k).min().rename(PERSIST_MODEL)


def persistence_predictions(
    base_score: pd.Series, base_preds: pd.DataFrame, k: int = PERSIST_K
) -> pd.DataFrame:
    """Out-of-sample predictions for :data:`PERSIST_MODEL` from the base model's walk-forward.

    ``base_score`` is the base score on every trading day (not only the aligned ones), so "consecutive"
    means consecutive trading days. Each test day keeps the base model's fold threshold; the alert is
    the base rule having fired on all of the last ``k`` days against that threshold.
    """
    s = persistence_score(base_score, k).reindex(base_preds.index)
    if s.isna().any():
        raise ValueError(f"persistence score missing on some test days (need {k} prior base scores)")
    return base_preds.assign(score=s, alert=s > base_preds["threshold"])


def dmd_shift_score(feats: pd.DataFrame, cfg: WalkForwardConfig) -> pd.Series:
    score = dmd.shift_score(feats, cfg.score_lookback, cfg.score_min_periods)["shift_score"]
    return score.rename("hankel_dmd_shift")


def recon_error_score(feats: pd.DataFrame, cfg: WalkForwardConfig) -> pd.Series:
    """How unusual today's DMD reconstruction error is compared with the past year."""
    z = dmd.causal_robust_z(feats["recon_error"], cfg.score_lookback, cfg.score_min_periods)
    return z.rename("dmd_recon_error")


def model_scores(
    returns: pd.DataFrame, cfg: WalkForwardConfig, reference_symbol: str = "SPY"
) -> dict[str, pd.Series]:
    """Every model's daily score, cut to the days all of them cover. Keys match ``MODELS``."""
    feats = dmd.baseline_features(returns, cfg.dmd_window, cfg.dmd_delays)
    return align_scores({
        "vol_spike_20d": vol_spike_score(
            returns[reference_symbol], cfg.vol_window, cfg.score_lookback, cfg.score_min_periods),
        "hankel_dmd_shift": dmd_shift_score(feats, cfg),
        "dmd_recon_error": recon_error_score(feats, cfg),
    })


def align_scores(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Keep only the dates on which every model has a score."""
    common = pd.concat(scores, axis=1, join="inner").dropna().index
    return {name: s.loc[common] for name, s in scores.items()}


# --------------------------------------------------------------------------- walk-forward core


def _f1(alert: np.ndarray, y: np.ndarray) -> float:
    tp = np.sum(alert & y)
    denom = 2 * tp + np.sum(alert & ~y) + np.sum(~alert & y)
    return float(2 * tp / denom) if denom else 0.0


def fit_threshold(scores: pd.Series, target: pd.Series) -> float:
    """Pick the alert threshold that maximizes F1 on the training data (ties go to the higher one).

    With no positive labels in training, it falls back to the 95th percentile of training scores.
    """
    s_all = scores.dropna().to_numpy(dtype=float)
    if s_all.size == 0:
        return float("inf")
    m = target.notna() & scores.notna()
    s, y = scores[m].to_numpy(dtype=float), target[m].to_numpy(dtype=float) > 0.5
    if not y.any():
        return float(np.quantile(s_all, 0.95))
    best_thr, best_f1 = float(np.quantile(s, 0.95)), -1.0
    for thr in np.unique(np.quantile(s, np.linspace(0.50, 0.99, 50))):
        f1 = _f1(s > thr, y)
        if f1 >= best_f1:
            best_thr, best_f1 = float(thr), f1
    return best_thr


def walk_forward(
    score: pd.Series,
    target: pd.Series,
    horizon: int,
    min_train: int = 504,
    step: int = 63,
    test_start: date | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Expanding-window, purged walk-forward. Returns ``(oos_predictions, fold_records)``.

    ``oos_predictions`` has columns ``score, y, threshold, alert, fold``; every row is out of sample.
    """
    df = pd.DataFrame({"score": score, "y": target.reindex(score.index)}).dropna(subset=["score"])
    first = min_train
    if test_start is not None:
        first = max(first, int(df.index.searchsorted(pd.Timestamp(test_start))))
    preds, folds = [], []
    for k, i in enumerate(range(first, len(df), step)):
        train = df.iloc[: max(i - horizon, 0)]          # purge rows whose target is unknown at i-1
        test = df.iloc[i: i + step]
        thr = fit_threshold(train["score"], train["y"])
        preds.append(test.assign(threshold=thr, alert=test["score"] > thr, fold=k))
        folds.append({
            "fold": k, "train_end": df.index[i - 1], "test_start": test.index[0],
            "test_end": test.index[-1], "n_train": len(train),
            "n_train_pos": int((train["y"] > 0.5).sum()), "threshold": thr,
        })
    if not preds:
        empty = pd.DataFrame(columns=["score", "y", "threshold", "alert", "fold"])
        return empty, folds
    return pd.concat(preds), folds


# --------------------------------------------------------------------------- metrics


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_predictions(
    preds: pd.DataFrame, onsets: pd.Series, horizon: int
) -> dict[str, float]:
    """Out-of-sample metrics, both per day and per event.

    The event metrics count onsets whose full ``horizon``-day warning window lies inside the
    out-of-sample period. An onset is *caught* if any day in that window raised an alert.
    ``lead_days`` is the gap between the first such alert and the onset.
    """
    m = preds["y"].notna()
    y = preds.loc[m, "y"].to_numpy(dtype=float) > 0.5
    a = preds.loc[m, "alert"].to_numpy(dtype=bool)
    s = preds.loc[m, "score"].to_numpy(dtype=float)
    tp, fp, fn = int(np.sum(a & y)), int(np.sum(a & ~y)), int(np.sum(~a & y))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")

    alerts = preds["alert"].astype(bool)
    idx = onsets.index
    caught, leads, n_events = 0, [], 0
    for pos in np.flatnonzero(onsets.to_numpy(dtype=bool)):
        if pos < horizon:
            continue
        window = idx[pos - horizon: pos]
        if not window.isin(preds.index).all():
            continue
        n_events += 1
        hits = np.flatnonzero(alerts.reindex(window).to_numpy(dtype=bool))
        if hits.size:
            caught += 1
            leads.append(horizon - int(hits[0]))
    return {
        "n_test_days": int(len(preds)),
        "n_scored_days": int(m.sum()),
        "base_rate": float(y.mean()) if y.size else float("nan"),
        "alert_rate": float(alerts.mean()) if len(alerts) else float("nan"),
        "precision": precision,
        "recall": recall,
        "f1": _f1(a, y) if y.size else float("nan"),
        "auc": _auc(y, s),
        "n_events": n_events,
        "event_recall": caught / n_events if n_events else float("nan"),
        "mean_lead_days": float(np.mean(leads)) if leads else float("nan"),
    }


def add_ranges(preds: dict[str, pd.DataFrame], metrics: dict[str, dict[str, Any]]) -> None:
    """Add 95% ranges (``<metric>_lo`` / ``_hi``) in place. All models must cover identical days.

    Daily metrics use paired block resampling. ``auc_gain`` is AUC minus the first model's AUC.
    """
    first = next(iter(preds.values()))
    if first.empty:
        return
    idx = uncertainty.block_indices(len(first))
    known = first["y"].notna().to_numpy()
    y = first["y"].to_numpy(dtype=float) > 0.5
    base = first["score"].to_numpy(dtype=float)
    nan = float("nan")

    for name, p in preds.items():
        if not p.index.equals(first.index):
            raise ValueError("models must be scored on identical days")
        s, a = p["score"].to_numpy(dtype=float), p["alert"].to_numpy(dtype=bool)

        def auc(rows, s=s):
            rows = rows[known[rows]]
            return _auc(y[rows], s[rows])

        def auc_gain(rows, auc=auc):
            return auc(rows) - auc(rows, base)

        def precision(rows, a=a):
            rows = rows[known[rows] & a[rows]]
            return y[rows].mean() if rows.size else nan

        def recall(rows, a=a):
            rows = rows[known[rows] & y[rows]]
            return a[rows].mean() if rows.size else nan

        m = metrics[name]
        m["auc_gain"] = auc_gain(np.arange(len(first)))
        for key, stat in {"auc": auc, "auc_gain": auc_gain, "precision": precision,
                          "recall": recall}.items():
            m[f"{key}_lo"], m[f"{key}_hi"] = uncertainty.interval(stat, idx)
        n = m["n_events"]
        caught = round(m["event_recall"] * n) if n else 0
        m["event_recall_lo"], m["event_recall_hi"] = uncertainty.wilson(caught, n)


# --------------------------------------------------------------------------- episodes


def episode_table(
    preds: dict[str, pd.DataFrame],
    onsets: pd.Series,
    episodes: Sequence[tuple[str, str]] = EPISODES,
    lookback: int = EPISODE_LOOKBACK,
) -> pd.DataFrame:
    """One row per episode: the first labelled onset inside it and, per model, whether an
    out-of-sample alert fired in the ``lookback`` trading days before or at the onset ("warned"),
    and the first alert from the start of that span to the episode's end ("first alert").
    Episodes not fully inside the out-of-sample period are marked "not in test period".
    """
    first = next(iter(preds.values()), pd.DataFrame())
    test_lo = first.index.min() if not first.empty else None
    test_hi = first.index.max() if not first.empty else None
    on = onsets.astype(bool)
    alerts = {m: p["alert"].astype(bool) for m, p in preds.items()}
    rows = []
    for start, stop in episodes:
        lo, hi = pd.Timestamp(start), pd.Timestamp(stop)
        row: dict[str, Any] = {"episode": f"{start} to {stop}"}
        if test_lo is None or lo < test_lo or hi > test_hi:
            row["onset"] = "not in test period"
            for m in preds:
                row[f"{m} warned"] = row[f"{m} first alert"] = "-"
            rows.append(row)
            continue
        inside = on.index[(on.index >= lo) & (on.index <= hi) & on.to_numpy()]
        onset = inside[0] if len(inside) else None
        row["onset"] = onset.date().isoformat() if onset is not None else "none"
        warn_lo = span_lo = lo
        if onset is not None:
            warn_lo = onsets.index[max(int(onsets.index.get_loc(onset)) - lookback, 0)]
            span_lo = min(lo, warn_lo)
        for m, a in alerts.items():
            hits = a.index[a.to_numpy() & (a.index >= span_lo) & (a.index <= hi)]
            warned = ((hits >= warn_lo) & (hits <= onset)).any() if onset is not None else None
            row[f"{m} warned"] = "-" if warned is None else ("yes" if warned else "no")
            row[f"{m} first alert"] = hits[0].date().isoformat() if len(hits) else "none"
        rows.append(row)
    return pd.DataFrame(rows).set_index("episode")


# --------------------------------------------------------------------------- vol regimes


def regime_breakdown(
    preds: dict[str, pd.DataFrame],
    target: pd.Series,
    vol: pd.Series,
    end: date = DEFAULT_END,
    min_positives: int = REGIME_MIN_POSITIVES,
    pair: tuple[str, str] = REGIME_PAIR,
) -> pd.DataFrame:
    """EXPLORATORY: AUC per model inside low / mid / high terciles of 20-day realized vol.

    ``vol`` is the causal realized vol known at ``t``. The two tercile cut points come only from
    ``vol`` on days before the first out-of-sample day (the training period) and never move.
    Only days up to ``end`` are used. Ranges reuse one set of block resamples over the whole test
    period, restricted to each bucket's days, so they keep the day-to-day dependence and are paired
    across models. ``diff`` is ``pair[0]`` AUC minus ``pair[1]`` AUC on the same days.
    """
    last = pd.Timestamp(end)
    first = next(iter(preds.values()))
    days = first.index[first.index <= last]
    for p in preds.values():
        if not p.index[p.index <= last].equals(days):
            raise ValueError("models must be scored on identical days")
    if days.empty:
        raise ValueError("no out-of-sample days up to end")
    train_vol = vol.loc[vol.index < days[0]].dropna()
    if train_vol.empty:
        raise ValueError("no training-period vol to set the tercile cut points")
    c1, c2 = (float(c) for c in np.quantile(train_vol.to_numpy(dtype=float), [1 / 3, 2 / 3]))
    v = vol.reindex(days).to_numpy(dtype=float)
    if np.isnan(v).any():
        raise ValueError("realized vol missing on some out-of-sample days")
    bucket = np.where(v <= c1, 0, np.where(v <= c2, 1, 2))

    yv = target.reindex(days).to_numpy(dtype=float)
    known, y = ~np.isnan(yv), yv > 0.5
    scores = {m: p.loc[days, "score"].to_numpy(dtype=float) for m, p in preds.items()}
    idx = uncertainty.block_indices(len(days))
    nan = float("nan")
    names = (f"low vol (<= {c1:.3f})", f"mid vol ({c1:.3f} to {c2:.3f}]", f"high vol (> {c2:.3f})")
    rows = []
    for b, name in enumerate(names):
        in_b = (bucket == b) & known
        row: dict[str, Any] = {"bucket": name, "n_days": int((bucket == b).sum()),
                               "n_pos": int((in_b & y).sum())}

        def auc(rows_, s, in_b=in_b):
            rows_ = rows_[in_b[rows_]]
            return _auc(y[rows_], s[rows_])

        enough = row["n_pos"] >= min_positives and int((in_b & ~y).sum()) > 0
        row["note"] = "" if enough else "too few events"
        all_rows = np.arange(len(days))
        for m, s in scores.items():
            def stat(r, s=s):
                return auc(r, s)

            row[f"{m} auc"] = stat(all_rows) if enough else nan
            row[f"{m} auc_lo"], row[f"{m} auc_hi"] = uncertainty.interval(stat, idx) if enough else (nan, nan)
        if pair[0] in scores and pair[1] in scores:
            a, c = scores[pair[0]], scores[pair[1]]

            def diff(r, a=a, c=c):
                return auc(r, a) - auc(r, c)

            row["diff"] = diff(all_rows) if enough else nan
            row["diff_lo"], row["diff_hi"] = uncertainty.interval(diff, idx) if enough else (nan, nan)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("bucket")
    out.attrs["cuts"] = (c1, c2)
    return out


def format_regimes(table: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Printable version of :func:`regime_breakdown`: ``value [lo, hi]`` strings."""
    def cell(r, k):
        return "-" if pd.isna(r[k]) else f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"

    out = {}
    for name, r in table.iterrows():
        row = {"days": int(r["n_days"]), "positives": int(r["n_pos"])}
        if r["note"]:
            row.update({f"{m} AUC": r["note"] for m in models})
        else:
            row.update({f"{m} AUC": cell(r, f"{m} auc") for m in models})
        if "diff" in r:
            row[f"{REGIME_PAIR[0]} - {REGIME_PAIR[1]}"] = r["note"] or cell(r, "diff")
        out[name] = row
    return pd.DataFrame(out).T


# --------------------------------------------------------------------------- chance check


def circular_shifts(
    alert: np.ndarray, n_shifts: int = CHANCE_SHIFTS, seed: int = uncertainty.SEED,
    margin: int = CHANCE_MARGIN,
) -> np.ndarray:
    """``(n_shifts, n)`` copies of ``alert``, each rolled by an offset drawn uniformly from
    ``[margin, n - margin]``. Rolling keeps the alert count and the length of every alert run."""
    a = np.asarray(alert, dtype=bool)
    n = a.size
    if n - margin < margin:
        raise ValueError(f"need at least {2 * margin} days for shifts of at least {margin}")
    k = np.random.default_rng(seed).integers(margin, n - margin, size=n_shifts, endpoint=True)
    return a[(np.arange(n)[None, :] - k[:, None]) % n]


def chance_recall(
    preds: dict[str, pd.DataFrame],
    target: pd.Series,
    onsets: pd.Series,
    n_shifts: int = CHANCE_SHIFTS,
    seed: int = uncertainty.SEED,
    horizon: int = EPISODE_LOOKBACK,
    end: date = DEFAULT_END,
    margin: int = CHANCE_MARGIN,
) -> pd.DataFrame:
    """Are event recall and daily precision better than an alert path with the same timing pattern
    placed at random? One row per model.

    Only out-of-sample days up to ``end`` count. An onset counts (as in :func:`score_predictions`)
    when its full ``horizon``-day window before it lies in those days; it is caught if any day in the
    window alerted. The placebo circularly shifts the alert path (see :func:`circular_shifts`) while
    the target and onsets stay put. ``p = (1 + #(placebo >= real)) / (n_shifts + 1)``.
    """
    last = pd.Timestamp(end)
    rows = []
    for name, p in preds.items():
        p = p.loc[p.index <= last]
        days = p.index
        n = len(days)
        a = p["alert"].to_numpy(dtype=bool)
        yv = target.reindex(days).to_numpy(dtype=float)
        known, y = ~np.isnan(yv), yv > 0.5

        windows = []
        idx = onsets.index
        for pos in np.flatnonzero(onsets.to_numpy(dtype=bool)):
            if pos < horizon:
                continue
            w = idx[pos - horizon: pos]
            if w.isin(days).all():
                windows.append(days.get_indexer(w))
        win = np.array(windows, dtype=int).reshape(-1, horizon)

        def stats(paths, win=win, known=known, y=y):
            hit = paths[:, win].any(axis=-1) if win.size else np.zeros((len(paths), 0), dtype=bool)
            recall = hit.mean(axis=1) if win.size else np.full(len(paths), np.nan)
            on = paths & known
            n_on = on.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                prec = np.where(n_on > 0, (on & y).sum(axis=1) / n_on, np.nan)
            return recall, prec

        real_r, real_p = (float(v[0]) for v in stats(a[None, :]))
        shifted = circular_shifts(a, n_shifts, seed, margin) if n else np.zeros((0, 0), dtype=bool)
        plac_r, plac_p = stats(shifted)

        def pval(real, placebo):
            if np.isnan(real):
                return float("nan")
            return float((1 + np.sum(placebo >= real - 1e-12)) / (len(placebo) + 1))

        rows.append({
            "model": name, "n_days": n, "alert_rate": float(a.mean()) if n else float("nan"),
            "n_events": len(win),
            "event_recall": real_r, "event_recall_placebo": float(np.nanmean(plac_r)) if win.size
            else float("nan"), "event_recall_p": pval(real_r, plac_r),
            "precision": real_p,
            "precision_placebo": float(np.nanmean(plac_p)) if np.isfinite(plac_p).any() else float("nan"),
            "precision_p": pval(real_p, plac_p),
        })
    out = pd.DataFrame(rows).set_index("model")
    out.attrs.update(n_shifts=n_shifts, seed=seed, note=CHANCE_NOTE)
    return out


# --------------------------------------------------------------------------- holdout look


def check_look(end: date, holdout_look: str | None) -> str | None:
    """:func:`holdout.check_holdout`, then refuse an id this run cannot read (see :data:`LOOK_MODELS`)."""
    notice = check_holdout(end, holdout_look, holdout.HOLDOUT_LOG)
    if holdout_look and holdout_look not in LOOK_MODELS:
        raise ValueError(f"regime-evaluate does not compute the metric of holdout idea {holdout_look!r}, so "
                         "it cannot give its corrected range; the look is refused and stays unused.")
    return notice


def look_result(
    preds: pd.DataFrame, base: pd.DataFrame, onsets: pd.Series, horizon: int, idea_id: str
) -> dict[str, Any]:
    """The one holdout look: ``auc_gain`` of ``preds`` over ``base`` on the holdout days only.

    The 95% range and the range at :func:`holdout.corrected_level` both come from
    :func:`uncertainty.holdout_interval` (studentized paired 60-day blocks, the same resamples); the
    corrected one decides the verdict. With fewer than :data:`MIN_HOLDOUT_DAYS_FOR_RANGE` scored holdout
    days the verdict is "inconclusive" whatever the range shows (the coverage action declared in
    advance); both ranges and the method are still reported. Development-period ranges
    (:func:`add_ranges`) are unchanged.
    """
    log_path = holdout.HOLDOUT_LOG
    start = pd.Timestamp(holdout.HOLDOUT_START)
    p, b = preds.loc[preds.index >= start], base.loc[base.index >= start]
    if not p.index.equals(b.index):
        raise ValueError("models must be scored on identical days")
    known = p["y"].notna().to_numpy()
    y = p["y"].to_numpy(dtype=float) > 0.5
    s, s0 = p["score"].to_numpy(dtype=float), b["score"].to_numpy(dtype=float)

    def gain(rows):
        rows = rows[known[rows]]
        return _auc(y[rows], s[rows]) - _auc(y[rows], s0[rows])

    k = holdout.family_size(log_path)
    level = holdout.corrected_level(max(k, 1))
    nan = float("nan")
    value, ranged, corrected = nan, (nan, nan), (nan, nan)
    if len(p):
        value = gain(np.arange(len(p)))
        yf = p["y"].to_numpy(dtype=float)
        ranged, corrected = (uncertainty.holdout_interval(yf, s, s0, lv) for lv in (0.95, level))
    descriptive = (holdout.added_after_first_look(idea_id, log_path)
                   or holdout.logged_ideas(log_path)[idea_id]["rules"].upper().startswith("EXPLORATORY"))
    events = score_predictions(p, onsets, horizon)
    n = events["n_events"]
    caught = round(events["event_recall"] * n) if n else 0
    n_days = int(known.sum())
    short = n_days < MIN_HOLDOUT_DAYS_FOR_RANGE
    verdict = holdout.verdict(*ranged, corrected=corrected, descriptive=descriptive)
    if short and verdict != "descriptive":
        verdict = "inconclusive"
    return {
        "idea": idea_id, "n_days": n_days, "n_onsets": n, "auc_gain": value,
        "auc_gain_lo": ranged[0], "auc_gain_hi": ranged[1], "k": k, "level": level,
        "corrected_lo": corrected[0], "corrected_hi": corrected[1], "method": uncertainty.HOLDOUT_METHOD,
        "event_recall": events["event_recall"], "event_recall_range": uncertainty.wilson(caught, n),
        "event_claims": "inconclusive" if n < holdout.MIN_ONSETS else "scored",
        "range_claim": (f"inconclusive (<{MIN_HOLDOUT_DAYS_FOR_RANGE} holdout days)" if short
                        else "scored"),
        "verdict": verdict,
    }


def format_look(look: dict[str, Any]) -> str:
    lo, hi = look["event_recall_range"]
    return (f"Holdout look {look['idea']!r}, holdout days only: {look['n_days']} scored days, "
            f"{look['n_onsets']} scored onsets\n"
            f"auc_gain {look['auc_gain']:.3f}\n"
            f"  95% range [{look['auc_gain_lo']:.3f}, {look['auc_gain_hi']:.3f}]\n"
            f"  corrected range at level {look['level']:.4f} (K={look['k']}) "
            f"[{look['corrected_lo']:.3f}, {look['corrected_hi']:.3f}]  (decides)\n"
            f"  ranges: {look.get('method', uncertainty.HOLDOUT_METHOD)}; range claim "
            f"{look.get('range_claim', 'scored')} (inconclusive under {MIN_HOLDOUT_DAYS_FOR_RANGE} days)\n"
            f"event recall {look['event_recall']:.3f} [{lo:.3f}, {hi:.3f}], event claims "
            f"{look['event_claims']}\n"
            f"Verdict: {look['verdict']}")


# --------------------------------------------------------------------------- orchestration


def run_evaluation(
    con,
    returns: pd.DataFrame,
    cfg: WalkForwardConfig = WalkForwardConfig(),
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
    holdout_look: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Score every model with walk-forward and log one ``runs`` row for each. Returns metrics by model.

    Only returns up to ``end`` are used; an ``end`` in the locked holdout needs ``holdout_look``.
    Each model's metrics also carry the shared :func:`episode_table` under ``"episodes"`` and the
    exploratory :func:`regime_breakdown` under ``"regimes"`` and :func:`chance_recall` under
    ``"chance"`` (none of them is logged). With ``holdout_look``, the looked-at model's metrics also
    carry (and log) :func:`look_result` under ``"look"``.
    """
    check_look(end, holdout_look)
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    ref = returns[spec.reference_symbol]
    lab = labels.build_labels(ref, spec)

    run_ids: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    try:
        for name in REPORTED:
            config = {
                "model": name, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                "label_fingerprint": spec.fingerprint(), "universe": list(returns.columns),
                "aligned_scores": True, "end": end.isoformat(), "holdout_look": holdout_look,
                "first_data_date": returns.index.min().date().isoformat(),
            }
            if name == PERSIST_MODEL:
                config.update(base_model=PERSIST_BASE, persist_k=PERSIST_K)
            run_ids[name] = db.start_run(con, "walk_forward", config, test_start=cfg.test_start)

        scores = model_scores(returns, cfg, spec.reference_symbol)
        preds: dict[str, pd.DataFrame] = {}
        folds_by_model: dict[str, list[dict[str, Any]]] = {}
        scored: dict[str, dict[str, Any]] = {}
        for name, score in scores.items():
            preds[name], folds_by_model[name] = walk_forward(
                score, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start
            )
            scored[name] = score_predictions(preds[name], lab["onset"], spec.horizon)
            if name == PERSIST_BASE:
                raw = vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
                preds[PERSIST_MODEL] = persistence_predictions(raw, preds[name])
                folds_by_model[PERSIST_MODEL] = folds_by_model[name]
                scored[PERSIST_MODEL] = score_predictions(preds[PERSIST_MODEL], lab["onset"], spec.horizon)
        add_ranges(preds, scored)
        if holdout_look:
            model = LOOK_MODELS[holdout_look]
            scored[model]["look"] = look_result(
                preds[model], preds[PERSIST_BASE], lab["onset"], spec.horizon, holdout_look)
        for name, metrics in scored.items():
            folds = folds_by_model[name]
            metrics.update(model=name, run_id=run_ids[name], n_folds=len(folds), folds=folds)
            db.finish_run(
                con, run_ids[name], metrics,
                # Initial information cutoff; per-fold cutoffs are in metrics["folds"].
                train_end=folds[0]["train_end"] if folds else None,
                test_start=folds[0]["test_start"] if folds else None,
            )
            results[name] = metrics
        episodes = episode_table(preds, lab["onset"])
        regimes = regime_breakdown(preds, lab["target"], labels.realized_vol(ref, cfg.vol_window), end=end)
        chance = chance_recall(preds, lab["target"], lab["onset"], horizon=spec.horizon, end=end)
        for r in results.values():
            r["episodes"] = episodes
            r["regimes"] = regimes
            r["chance"] = chance
    except Exception:
        for name, run_id in run_ids.items():
            if name not in results:
                db.finish_run(con, run_id, {"model": name}, status="failed")
        raise
    return results


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-evaluate")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END,
                        help=f"last day used (default {DEFAULT_END}); later days are the locked holdout")
    parser.add_argument("--holdout-look", metavar="IDEA_ID", default=None,
                        help="the one recorded holdout look for an idea listed in docs/HOLDOUT_LOG.md")
    args = parser.parse_args(argv)
    try:
        notice = check_look(args.end, args.holdout_look)
    except ValueError as e:
        parser.error(str(e))
    if notice:
        print(notice)
    if args.test_start is None:
        log.warning("EVAL_START_DATE not set: test folds start right after min_train. "
                    "Set it past the LLM's training cutoff before comparing with narrative models.")

    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=holdout.look_start(con, args.holdout_look)
                                      if args.holdout_look else settings.data_start)
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        results = run_evaluation(con, returns, cfg, end=args.end, holdout_look=args.holdout_look)
        returns = returns.loc[returns.index <= pd.Timestamp(args.end)]
        from regime_net import volatility  # imported here because it builds on this module

        vol = volatility.run_evaluation(con, returns, cfg)
    finally:
        con.close()

    if args.holdout_look:
        print(format_look(results[LOOK_MODELS[args.holdout_look]]["look"]) + "\n")

    print("Target 1: does a regime shift start within 20 trading days?")
    keys = ["auc", "precision", "recall", "f1", "alert_rate", "n_events", "event_recall",
            "mean_lead_days", "n_folds"]
    print(pd.DataFrame({m: {k: r[k] for k in keys} for m, r in results.items()}).round(3).to_string())
    print("\n95% ranges")
    ranged = ["auc", "auc_gain", "precision", "recall", "event_recall"]
    print(pd.DataFrame({m: {k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]" for k in ranged}
                        for m, r in results.items()}).to_string())
    print(f"\nPast stress episodes: alert in the {EPISODE_LOOKBACK} trading days up to the onset "
          "(out-of-sample only; first alert date)")
    print(next(iter(results.values()))["episodes"].to_string())
    print(f"\n{REGIME_LABEL}")
    print("Out-of-sample AUC by 20-day SPY realized vol tercile (cut points from training days only)")
    print(format_regimes(next(iter(results.values()))["regimes"], list(results)).to_string())
    chance = next(iter(results.values()))["chance"]
    print(f"\nBetter than chance? Alerts circularly shifted {chance.attrs['n_shifts']} times "
          f"(p: {CHANCE_NOTE})")
    print(chance.round(3).to_string())

    print("\nTarget 2: SPY volatility over the next 20 trading days (lower loss is better)")
    if not vol:
        print("Not enough history yet.")
        return
    print(pd.DataFrame({m: {
        "loss (QLIKE)": f"{r['qlike']:.3f}",
        "% better than HAR": f"{r['gain_pct']:.1f} [{r['gain_pct_lo']:.1f}, {r['gain_pct_hi']:.1f}]",
        "correlation with HAR errors": "{corr:.2f} [{corr_lo:.2f}, {corr_hi:.2f}]".format(**r["signal_test"])
        if "signal_test" in r else "-",
        "days / separate windows": f"{r['n_days']} / {r['n_separate_windows']}",
    } for m, r in vol.items()}).T.to_string())


if __name__ == "__main__":
    main()
