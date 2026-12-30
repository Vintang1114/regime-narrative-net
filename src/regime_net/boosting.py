"""Gradient boosting warning model: a small nonlinear learner on several causal features at once.

Spec, declared in ``docs/HOLDOUT_LOG.md`` (idea ``boosting-warning``) before this was run:

* sklearn ``HistGradientBoostingClassifier`` with :data:`PARAMS` (``max_depth=2``, ``max_iter=100``,
  ``learning_rate=0.05``, ``min_samples_leaf=50``, ``random_state=0``, ``early_stopping=False``).
  No tuning, ever: there is no hyperparameter search and none of these may change.
* Features (:data:`FEATURES`), each computed on day ``t`` from prices up to ``t`` only:
  ``vol_spike_20d``, ``hankel_dmd_shift`` and ``dmd_recon_error`` from :func:`evaluate.model_scores`;
  SPY 5/20/60-day log returns; SPY drawdown from its 252-day high; SPY realized-vol term structure
  (20-day / 60-day); TLT minus SPY 20-day log return.
* Fitted inside the same purged, expanding walk-forward folds as :func:`evaluate.walk_forward`, with
  the frozen labels. The alert threshold is :func:`evaluate.fit_threshold` on the fold's training-row
  probabilities.
* Metrics: pooled out-of-sample AUC, and ``auc_gain`` = AUC minus the ``vol_spike_20d`` AUC on the same
  days, with paired block-bootstrap 95% ranges (:mod:`regime_net.uncertainty`); chance-level event
  recall and precision from :func:`evaluate.chance_recall`. Only 6 onsets, so expect noise.
* Only days up to :data:`holdout.DEFAULT_END` (2025-12-31) are used.

scikit-learn is an optional extra: ``pip install -e .[ml]``. Run with ``python -m regime_net.boosting``.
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

from regime_net import db, labels, uncertainty
from regime_net.config import Settings
from regime_net.evaluate import (
    WalkForwardConfig,
    _auc,
    chance_recall,
    fit_threshold,
    model_scores,
    score_predictions,
    walk_forward,
)
from regime_net.holdout import DEFAULT_END, data_start_for

log = logging.getLogger(__name__)

IDEA_ID = "boosting-warning"
RUN_KIND = "boosting"
MODEL = "boosting"
BASELINE = "vol_spike_20d"
BOND_SYMBOL = "TLT"
DEFAULT_CFG = WalkForwardConfig()

# Fixed before any run; never tuned.
PARAMS: dict[str, Any] = {
    "max_depth": 2,
    "max_iter": 100,
    "learning_rate": 0.05,
    "min_samples_leaf": 50,
    "random_state": 0,
    "early_stopping": False,
}

SCORE_FEATURES = ("vol_spike_20d", "hankel_dmd_shift", "dmd_recon_error")
PRICE_FEATURES = ("ret_5d", "ret_20d", "ret_60d", "drawdown_252d", "vol_term_20_60", "tlt_spy_gap_20d")
FEATURES = SCORE_FEATURES + PRICE_FEATURES


def _classifier():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("regime_net.boosting needs scikit-learn: pip install -e '.[ml]'") from exc
    return HistGradientBoostingClassifier(**PARAMS)


# --------------------------------------------------------------------------- features


def price_features(returns: pd.DataFrame, reference_symbol: str = "SPY",
                   bond_symbol: str = BOND_SYMBOL) -> pd.DataFrame:
    """Price-based features on every day; each value on ``t`` uses daily log returns ``<= t`` only."""
    for sym in (reference_symbol, bond_symbol):
        if sym not in returns:
            raise ValueError(f"symbol {sym} not in returns")
    r = returns[reference_symbol].astype(float)
    ret = {w: r.rolling(w, min_periods=w).sum() for w in (5, 20, 60)}
    bond_20 = returns[bond_symbol].astype(float).rolling(20, min_periods=20).sum()
    return pd.DataFrame({
        "ret_5d": ret[5],
        "ret_20d": ret[20],
        "ret_60d": ret[60],
        "drawdown_252d": labels.trailing_drawdown(r, 252),
        "vol_term_20_60": labels.realized_vol(r, 20) / labels.realized_vol(r, 60),
        "tlt_spy_gap_20d": bond_20 - ret[20],
    }, index=returns.index)


def build_features(returns: pd.DataFrame, cfg: WalkForwardConfig = DEFAULT_CFG,
                   reference_symbol: str = "SPY") -> pd.DataFrame:
    """All :data:`FEATURES` on the days evaluate aligns its scores on; rows missing any are dropped."""
    scores = model_scores(returns, cfg, reference_symbol)
    feats = pd.DataFrame({k: scores[k] for k in SCORE_FEATURES})
    prices = price_features(returns, reference_symbol).reindex(feats.index)
    out = pd.concat([feats, prices], axis=1)[list(FEATURES)]
    return out.replace([np.inf, -np.inf], np.nan).dropna()


# --------------------------------------------------------------------------- walk-forward


def fold_rows(index: pd.Index, horizon: int, min_train: int = 504, step: int = 63,
              test_start: date | None = None) -> list[tuple[slice, slice]]:
    """``(train, test)`` row slices, the same folds as :func:`evaluate.walk_forward`."""
    first = min_train
    if test_start is not None:
        first = max(first, int(index.searchsorted(pd.Timestamp(test_start))))
    return [(slice(0, max(i - horizon, 0)), slice(i, min(i + step, len(index))))
            for i in range(first, len(index), step)]


def boosting_walk_forward(
    features: pd.DataFrame,
    target: pd.Series,
    horizon: int,
    min_train: int = 504,
    step: int = 63,
    test_start: date | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Out-of-sample boosting probabilities. Returns ``(preds, fold_records)``.

    ``preds`` has columns ``score, y, threshold, alert, fold`` (as :func:`evaluate.walk_forward`), with
    ``score`` the predicted onset probability. Training rows with an unknown target are skipped; with
    one class in training the score is the constant training rate, with none it is NaN.
    """
    df = features[list(FEATURES)].dropna()
    y_all = target.reindex(df.index)
    out, folds = [], []
    for k, (tr, te) in enumerate(fold_rows(df.index, horizon, min_train, step, test_start)):
        X_tr, X_te = df.iloc[tr].to_numpy(dtype=float), df.iloc[te].to_numpy(dtype=float)
        y_tr = y_all.iloc[tr].to_numpy(dtype=float)
        known = ~np.isnan(y_tr)
        X_tr, y_bin = X_tr[known], y_tr[known] > 0.5
        if not known.any():
            p_tr, p_te = np.array([]), np.full(len(X_te), np.nan)
        elif y_bin.all() or not y_bin.any():
            rate = float(y_bin.mean())
            p_tr, p_te = np.full(len(X_tr), rate), np.full(len(X_te), rate)
        else:
            model = _classifier().fit(X_tr, y_bin)
            p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
        thr = fit_threshold(pd.Series(p_tr, dtype=float), pd.Series(y_bin.astype(float)))
        test_idx = df.index[te]
        out.append(pd.DataFrame({"score": p_te, "y": y_all.iloc[te].to_numpy(dtype=float),
                                 "threshold": thr, "alert": p_te > thr, "fold": k}, index=test_idx))
        folds.append({"fold": k, "train_end": df.index[te.start - 1], "test_start": test_idx[0],
                      "test_end": test_idx[-1], "n_train": int(known.sum()),
                      "n_train_pos": int(y_bin.sum()), "threshold": thr})
    if not out:
        return pd.DataFrame(columns=["score", "y", "threshold", "alert", "fold"]), folds
    return pd.concat(out), folds


def compare(preds: pd.DataFrame, base_score: pd.Series) -> dict[str, float]:
    """Pooled out-of-sample AUC of the boosting score and of ``base_score`` on the same days, and
    ``auc_gain`` = boosting minus base, each with a paired 95% block-bootstrap range."""
    b = base_score.reindex(preds.index).to_numpy(dtype=float)
    p = preds["score"].to_numpy(dtype=float)
    yv = preds["y"].to_numpy(dtype=float)
    m = ~np.isnan(yv) & ~np.isnan(p) & ~np.isnan(b)
    y, p, b = yv[m] > 0.5, p[m], b[m]
    res: dict[str, float] = {"n_days": int(m.sum()), "n_pos": int(y.sum())}
    keys = ("auc", "auc_base", "auc_gain")
    if y.size == 0:
        return res | {f"{k}{s}": float("nan") for k in keys for s in ("", "_lo", "_hi")}
    stats = {
        "auc": lambda r: _auc(y[r], p[r]),
        "auc_base": lambda r: _auc(y[r], b[r]),
        "auc_gain": lambda r: _auc(y[r], p[r]) - _auc(y[r], b[r]),
    }
    idx = uncertainty.block_indices(y.size)
    rows = np.arange(y.size)
    for key, stat in stats.items():
        res[key] = stat(rows)
        res[f"{key}_lo"], res[f"{key}_hi"] = uncertainty.interval(stat, idx)
    return res


# --------------------------------------------------------------------------- orchestration


def run_boosting(
    returns: pd.DataFrame,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """The declared run on returns up to ``end`` (never past :data:`DEFAULT_END`)."""
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this model never reads the holdout")
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    features = build_features(returns, cfg, spec.reference_symbol)
    preds, folds = boosting_walk_forward(
        features, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start)
    base_preds, _ = walk_forward(features[BASELINE], lab["target"], spec.horizon,
                                 cfg.min_train, cfg.step, cfg.test_start)
    res: dict[str, Any] = {"idea": IDEA_ID, "end": end.isoformat(), "n_folds": len(folds),
                           "n_feature_days": len(features)}
    res |= compare(preds, features[BASELINE])
    scored = preds.dropna(subset=["score"])
    res["events"] = score_predictions(scored, lab["onset"], spec.horizon) if len(scored) else {}
    chance = None
    if len(preds) and len(preds) == len(base_preds):
        try:
            chance = chance_recall({MODEL: preds, BASELINE: base_preds}, lab["target"], lab["onset"],
                                   horizon=spec.horizon, end=end)
        except ValueError as exc:   # too few out-of-sample days for the shift placebo
            log.warning("chance check skipped: %s", exc)
    res["chance"] = chance.reset_index().to_dict(orient="records") if chance is not None else None
    res["folds"] = folds
    res["preds"] = preds
    return res


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.boosting",
                                     description="Gradient boosting warning model, purged walk-forward.")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    args = parser.parse_args(argv)
    _classifier()   # fail fast if scikit-learn is missing
    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    spec = labels.FROZEN_SPEC
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=data_start_for(IDEA_ID))
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "model": MODEL, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "params": PARAMS, "features": list(FEATURES),
                  "baseline": BASELINE, "universe": list(returns.columns), "end": DEFAULT_END.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, RUN_KIND, config, test_start=cfg.test_start)
        try:
            res = run_boosting(returns, cfg, spec)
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

    print(f"Idea {IDEA_ID}: HistGradientBoosting {PARAMS}, purged walk-forward, data to {DEFAULT_END}")
    print(f"Out-of-sample days {res['n_days']}, positive days {res['n_pos']}, folds {res['n_folds']}")
    if not res["n_days"]:
        print("Not enough history yet.")
        return
    print(f"boosting        AUC {cell('auc')}")
    print(f"{BASELINE:<15} AUC {cell('auc_base')}")
    print(f"auc_gain            {cell('auc_gain')}  (95% paired block range)")
    ev = res["events"]
    if ev:
        print(f"Event recall {ev['event_recall']:.3f} over {ev['n_events']} onsets "
              f"(mean lead {ev['mean_lead_days']:.1f} days)")
    for row in res["chance"] or []:
        print(f"Chance {row['model']:<15} recall {row['event_recall']:.3f} vs placebo "
              f"{row['event_recall_placebo']:.3f} (p={row['event_recall_p']:.3f}); precision "
              f"{row['precision']:.3f} vs {row['precision_placebo']:.3f} (p={row['precision_p']:.3f})")
    lo = res["auc_gain_lo"]
    print("Verdict:", "boosting beats vol_spike_20d AUC (range above 0)" if np.isfinite(lo) and lo > 0
          else "no evidence boosting beats vol_spike_20d AUC (range not above 0)")


if __name__ == "__main__":
    main()
