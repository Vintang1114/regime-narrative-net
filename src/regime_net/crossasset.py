"""Do cross-asset stress features add warning value on top of the vol_spike_20d score?

Spec, declared in ``docs/HOLDOUT_LOG.md`` (idea ``cross-asset``) before this was run:

* Features, each computed on day ``t`` from daily log returns up to ``t`` only:

  * ``credit_gap_20d``: HYG minus LQD 20-day log return (credit stress);
  * ``dollar_20d``: UUP 20-day log return (dollar);
  * ``spy_tlt_corr_60d``: 60-day rolling correlation of SPY and TLT daily log returns.

* The same fixed logistic regression as :mod:`regime_net.incremental` (L2 ``C = 1.0``, per-fold
  standardization, nothing tuned), fitted in the same purged expanding walk-forward folds:

  * Model ``A``: ``vol_spike_20d`` only.
  * Model ``B``: ``vol_spike_20d`` plus the three features above.

* Metric: pooled out-of-sample AUC of ``B`` minus ``A`` with a paired circular block-bootstrap 95%
  range. The features add value only if the whole range is above zero.
* No chance check of alerts: the incremental logistic has no alert threshold, so there are no alerts.
* Only days up to :data:`holdout.DEFAULT_END` (2025-12-31) are used.

Run with ``python -m regime_net.crossasset``.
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

from regime_net import db, foldauc, labels
from regime_net.config import Settings
from regime_net.evaluate import WalkForwardConfig, model_scores
from regime_net.holdout import DEFAULT_END, data_start_for
from regime_net.incremental import C, compare, incremental_walk_forward

log = logging.getLogger(__name__)

IDEA_ID = "cross-asset"
RUN_KIND = "crossasset"
DEFAULT_CFG = WalkForwardConfig()
CROSS_FEATURES = ("credit_gap_20d", "dollar_20d", "spy_tlt_corr_60d")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "A": ("vol_spike_20d",),
    "B": ("vol_spike_20d", *CROSS_FEATURES),
}
SYMBOLS = ("HYG", "LQD", "UUP", "TLT")


def cross_asset_features(returns: pd.DataFrame, reference_symbol: str = "SPY") -> pd.DataFrame:
    """The three cross-asset features on every day; each value on ``t`` uses returns ``<= t`` only."""
    missing = [s for s in (reference_symbol, *SYMBOLS) if s not in returns]
    if missing:
        raise ValueError(f"symbols {missing} not in returns")
    r = returns.astype(float)

    def ret20(sym: str) -> pd.Series:
        return r[sym].rolling(20, min_periods=20).sum()

    return pd.DataFrame({
        "credit_gap_20d": ret20("HYG") - ret20("LQD"),
        "dollar_20d": ret20("UUP"),
        "spy_tlt_corr_60d": r[reference_symbol].rolling(60, min_periods=60).corr(r["TLT"]),
    }, index=returns.index)


def build_features(returns: pd.DataFrame, cfg: WalkForwardConfig = DEFAULT_CFG,
                   reference_symbol: str = "SPY") -> pd.DataFrame:
    """vol_spike_20d and the cross-asset features on the days evaluate aligns its scores on."""
    scores = model_scores(returns, cfg, reference_symbol)
    vol = scores["vol_spike_20d"].rename("vol_spike_20d")
    cross = cross_asset_features(returns, reference_symbol).reindex(vol.index)
    out = pd.concat([vol, cross], axis=1)[list(FEATURE_SETS["B"])]
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def run_crossasset(
    returns: pd.DataFrame,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """The declared comparison on returns up to ``end`` (never past :data:`DEFAULT_END`)."""
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this comparison never reads the holdout")
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    features = build_features(returns, cfg, spec.reference_symbol)
    preds, folds = incremental_walk_forward(
        features, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start,
        feature_sets=FEATURE_SETS)
    return {"idea": IDEA_ID, "end": end.isoformat(), "n_folds": len(folds),
            **compare(preds), "within_fold": foldauc.within_fold_compare(preds),
            "chance_check": "skipped: no alert threshold in the incremental logistic",
            "folds": folds, "preds": preds}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.crossasset",
                                     description="Do cross-asset features add AUC on top of vol_spike_20d?")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    args = parser.parse_args(argv)
    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    spec = labels.FROZEN_SPEC
    universe = tuple(dict.fromkeys((*settings.universe, spec.reference_symbol, *SYMBOLS)))
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, universe, start=data_start_for(IDEA_ID))
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "feature_sets": FEATURE_SETS, "C": C,
                  "universe": list(returns.columns), "end": DEFAULT_END.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, RUN_KIND, config, test_start=cfg.test_start)
        try:
            res = run_crossasset(returns, cfg, spec)
        except Exception:
            db.finish_run(con, run_id, {"idea": IDEA_ID}, status="failed")
            raise
        metrics = {k: v for k, v in res.items() if k != "preds"}
        db.finish_run(con, run_id, metrics,
                      train_end=res["folds"][0]["train_end"] if res["folds"] else None,
                      test_start=res["folds"][0]["test_start"] if res["folds"] else None)
    finally:
        con.close()

    def cell(k):
        return f"{res[k]:.3f} [{res[k + '_lo']:.3f}, {res[k + '_hi']:.3f}]"

    print(f"Idea {IDEA_ID}: logistic regression, L2 C={C}, purged walk-forward, data to {DEFAULT_END}")
    print(f"Out-of-sample days {res['n_days']}, positive days {res['n_pos']}, folds {res['n_folds']}")
    if not res["n_days"]:
        print("Not enough history yet.")
        return
    print(f"A  vol_spike_20d                AUC {cell('auc_A')}")
    print(f"B  vol_spike_20d + cross-asset  AUC {cell('auc_B')}")
    print(f"B - A                           {cell('auc_diff')}  (95% paired block range)")
    print("Chance check of alerts: skipped (the incremental logistic has no alert threshold)")
    lo = res["auc_diff_lo"]
    print("Verdict:", "cross-asset features add AUC (range above 0)" if np.isfinite(lo) and lo > 0
          else "no evidence cross-asset features add AUC (range not above 0)")
    print("\n".join(foldauc.describe(res["within_fold"])))


if __name__ == "__main__":
    main()
