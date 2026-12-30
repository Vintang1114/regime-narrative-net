"""Fit-free rank average: does an add-on score help the raw vol_spike_20d ranking? (post-hoc)

Follow-up to the same-row check in :mod:`regime_net.incremental`, which showed that the per-fold
logistic fit alone weakens the volatility baseline. This test fits nothing. Spec, declared in
``docs/HOLDOUT_LOG.md`` (section "Post-hoc tests", id ``rank-addon``) before it was run:

* Every score is turned into its causal percentile (:func:`causal_percentile`): the mid-rank of day
  ``t``'s value among that score's own values on the trailing 252 aligned days up to and including
  ``t``, divided by 252.
* ``A`` = the vol_spike_20d percentile. ``B`` = the mean of the vol_spike_20d percentile and the add-on
  percentile, the add-on oriented so that higher means more warning (:data:`SIGNS`).
* Two add-ons (:data:`ADDONS`): hankel_dmd_shift, and two cross-asset features of
  :mod:`regime_net.crossasset` (:data:`CROSS_ADDON`; spy_tlt_corr_60d is left out because its stress
  direction is ambiguous), whose percentiles are averaged into one add-on percentile first.
* Rows: exactly the out-of-sample rows :func:`incremental.run_incremental` scores (for cross-asset,
  those where every feature percentile exists). Metric: pooled AUC of ``B`` minus ``A`` with the
  paired 60-day block range of :func:`incremental.compare`.
* Sanity gate (:data:`GATE_TOL`): ``A``'s AUC must be within 0.01 of the raw vol_spike_20d AUC on the
  same rows, or that comparison reports "gate failed" and no ``B`` verdict.
* Reading rule: success if the whole 95% range of ``B - A`` is above 0, worse if wholly below,
  otherwise inconclusive. No other variant is run. Only days up to :data:`holdout.DEFAULT_END`.

Run with ``python -m regime_net.rankaddon``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, labels
from regime_net.config import Settings
from regime_net.crossasset import SYMBOLS, cross_asset_features
from regime_net.evaluate import WalkForwardConfig, _auc, model_scores
from regime_net.holdout import DEFAULT_END, HOLDOUT_LOG, data_start_for
from regime_net.incremental import FEATURE_SETS as INCREMENTAL_SETS
from regime_net.incremental import compare, incremental_walk_forward

log = logging.getLogger(__name__)

IDEA_ID = "rank-addon"
RUN_KIND = "rank-addon"
LABEL = "post-hoc"
DEFAULT_CFG = WalkForwardConfig()
PCT_WINDOW = 252
GATE_TOL = 0.01
BASE = "vol_spike_20d"
# +1: higher already means more warning; -1: negated before ranking. Fixed in the declaration.
SIGNS: dict[str, int] = {
    "hankel_dmd_shift": 1,
    "credit_gap_20d": -1,
    "dollar_20d": 1,
}
# spy_tlt_corr_60d is left out: it rises in inflation selloffs and falls in flights to quality, so no
# direction could be declared without looking at the data (amended before any run).
CROSS_ADDON: tuple[str, ...] = ("credit_gap_20d", "dollar_20d")
ADDONS: dict[str, tuple[str, ...]] = {
    "hankel_dmd_shift": ("hankel_dmd_shift",),
    "cross_asset": CROSS_ADDON,
}


def causal_percentile(score: pd.Series, window: int = PCT_WINDOW) -> pd.Series:
    """Mid-rank of each day's value among the ``window`` values ending that day, divided by ``window``.

    Ties get the average rank, so a value equal to all others scores ``(window + 1) / (2 * window)``.
    NaN unless all ``window`` values exist. The value on ``t`` uses rows ``<= t`` only.
    """
    v = score.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) >= window:
        w = np.lib.stride_tricks.sliding_window_view(v, window)
        x = w[:, -1:]
        rank = (w < x).sum(axis=1) + ((w == x).sum(axis=1) + 1) / 2
        pct = rank / window
        pct[np.isnan(w).any(axis=1)] = np.nan
        out[window - 1:] = pct
    return pd.Series(out, index=score.index, name=score.name)


def oriented_scores(returns: pd.DataFrame, cross_returns: pd.DataFrame, cfg: WalkForwardConfig = DEFAULT_CFG,
                    reference_symbol: str = "SPY") -> pd.DataFrame:
    """Raw scores on evaluate's aligned days, each oriented by :data:`SIGNS` (higher = more warning).

    vol_spike_20d and hankel_dmd_shift come from :func:`evaluate.model_scores` on ``returns`` (the same
    call as :mod:`incremental`); the cross-asset features from ``cross_returns``, put on those days.
    """
    scores = model_scores(returns, cfg, reference_symbol)
    out = pd.DataFrame({k: scores[k] for k in INCREMENTAL_SETS["B"]})
    cross = cross_asset_features(cross_returns, reference_symbol).reindex(out.index)
    out = pd.concat([out, cross[list(CROSS_ADDON)]], axis=1).replace([np.inf, -np.inf], np.nan)
    for name, sign in SIGNS.items():
        out[name] = sign * out[name]
    return out


def percentiles(scores: pd.DataFrame, window: int = PCT_WINDOW) -> pd.DataFrame:
    """:func:`causal_percentile` of every column, and one column per add-on in :data:`ADDONS`."""
    pct = pd.DataFrame({c: causal_percentile(scores[c], window) for c in scores})
    for name, cols in ADDONS.items():
        pct[f"addon_{name}"] = pct[list(cols)].mean(axis=1, skipna=False)
    return pct


def incremental_rows(scores: pd.DataFrame, target: pd.Series, horizon: int,
                     cfg: WalkForwardConfig = DEFAULT_CFG) -> pd.Series:
    """Known targets on exactly the rows :func:`incremental.compare` scores in the incremental run."""
    preds, _ = incremental_walk_forward(scores[list(INCREMENTAL_SETS["B"])], target, horizon,
                                        cfg.min_train, cfg.step, cfg.test_start)
    if preds.empty:
        return pd.Series(dtype=float, name="y")
    m = preds["y"].notna() & preds["p_A"].notna() & preds["p_B"].notna()
    return preds.loc[m, "y"].astype(float)


def reading(lo: float, hi: float) -> str:
    """The declared reading of the 95% range of ``B - A``."""
    if np.isfinite(lo) and lo > 0:
        return "success"
    if np.isfinite(hi) and hi < 0:
        return "worse"
    return "inconclusive"


def rank_compare(y: pd.Series, raw: pd.Series, a: pd.Series, b: pd.Series,
                 tol: float = GATE_TOL) -> dict[str, Any]:
    """Gate, then ``B - A`` with its paired block range, on the rows of ``y`` where ``a`` and ``b`` exist.

    If the gate fails, no ``B`` number and no verdict is computed.
    """
    a, b, raw = (s.reindex(y.index) for s in (a, b, raw))
    m = (a.notna() & b.notna() & raw.notna()).to_numpy()
    yy = y.to_numpy(dtype=float)[m] > 0.5
    res: dict[str, Any] = {"n_rows_given": len(y), "n_dropped": int((~m).sum())}
    auc_raw = _auc(yy, raw.to_numpy(dtype=float)[m])
    auc_a = _auc(yy, a.to_numpy(dtype=float)[m])
    gap = abs(auc_a - auc_raw)
    passed = bool(np.isfinite(gap) and gap <= tol)
    res |= {"auc_raw": auc_raw, "auc_A_point": auc_a, "gate_gap": gap, "gate_tol": tol, "gate_passed": passed}
    if not passed:
        return res | {"n_days": int(m.sum()), "n_pos": int(yy.sum()), "verdict": "gate failed"}
    preds = pd.DataFrame({"y": y.to_numpy(dtype=float)[m], "p_A": a.to_numpy(dtype=float)[m],
                          "p_B": b.to_numpy(dtype=float)[m]})
    res |= compare(preds)
    return res | {"verdict": reading(res["auc_diff_lo"], res["auc_diff_hi"])}


def run_rankaddon(
    returns: pd.DataFrame,
    cross_returns: pd.DataFrame,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """The declared test on returns up to ``end`` (never past :data:`DEFAULT_END`)."""
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this test never reads the holdout")
    cut = pd.Timestamp(end)
    returns = returns.loc[returns.index <= cut]
    cross_returns = cross_returns.loc[cross_returns.index <= cut]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    scores = oriented_scores(returns, cross_returns, cfg, spec.reference_symbol)
    pct = percentiles(scores)
    y = incremental_rows(scores, lab["target"], spec.horizon, cfg)
    a = pct[BASE]
    comparisons = {
        name: rank_compare(y, scores[BASE], a, (a + pct[f"addon_{name}"]) / 2) for name in ADDONS
    }
    return {"idea": IDEA_ID, "label": LABEL, "end": end.isoformat(), "n_incremental_rows": len(y),
            "n_incremental_pos": int((y > 0.5).sum()), "pct_window": PCT_WINDOW, "signs": SIGNS,
            "comparisons": comparisons}


def describe(res: dict[str, Any]) -> list[str]:
    """Printable lines for :func:`run_rankaddon`."""
    lines = [f"Idea {IDEA_ID} ({LABEL}): fit-free rank average, {PCT_WINDOW}-day causal percentiles, "
             f"data to {res['end']}",
             f"Incremental out-of-sample rows {res['n_incremental_rows']}, "
             f"positive {res['n_incremental_pos']}"]
    for name, c in res["comparisons"].items():
        lines.append(f"Add-on {name}: {c['n_days']} days ({c['n_dropped']} dropped, add-on undefined), "
                     f"{c['n_pos']} positive")
        lines.append(f"  gate: raw {BASE} AUC {c['auc_raw']:.3f}, A AUC {c['auc_A_point']:.3f}, "
                     f"gap {c['gate_gap']:.3f} (must be <= {c['gate_tol']})")
        if not c["gate_passed"]:
            lines.append("  gate failed: no B verdict")
            continue

        def cell(k, c=c):
            return f"{c[k]:.3f} [{c[k + '_lo']:.3f}, {c[k + '_hi']:.3f}]"

        lines += [f"  A  {BASE} percentile              AUC {cell('auc_A')}",
                  f"  B  mean with {name} percentile AUC {cell('auc_B')}",
                  f"  B - A  {cell('auc_diff')}  (95% paired block range)",
                  f"  Verdict: {c['verdict']}"]
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        prog="python -m regime_net.rankaddon",
        description="Post-hoc: does a fit-free rank average add to vol_spike_20d?")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    args = parser.parse_args(argv)
    if IDEA_ID not in HOLDOUT_LOG.read_text(encoding="utf-8"):
        raise SystemExit(f"{IDEA_ID} is not declared in {HOLDOUT_LOG.name}; declare it before running.")
    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    spec = labels.FROZEN_SPEC
    start = data_start_for(IDEA_ID)
    con = db.connect(args.db)
    try:
        # The same load as incremental, so the DMD score and the rows match it; cross-asset separately.
        returns = db.load_log_returns(con, settings.universe, start=start)
        cross = db.load_log_returns(con, (spec.reference_symbol, *SYMBOLS), start=start)
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "label": LABEL, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "pct_window": PCT_WINDOW, "gate_tol": GATE_TOL,
                  "signs": SIGNS, "addons": ADDONS, "universe": list(returns.columns),
                  "end": DEFAULT_END.isoformat(), "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, RUN_KIND, config, test_start=cfg.test_start)
        try:
            res = run_rankaddon(returns, cross, cfg, spec)
        except Exception:
            db.finish_run(con, run_id, {"idea": IDEA_ID, "label": LABEL}, status="failed")
            raise
        db.finish_run(con, run_id, res)
    finally:
        con.close()
    print("\n".join(describe(res)))


if __name__ == "__main__":
    main()
