"""Does the Hankel DMD shift score add warning value on top of the vol_spike_20d score?

Spec, declared in ``docs/HOLDOUT_LOG.md`` (idea ``incremental-dmd-over-vol``) before this was run:

* Two logistic regressions with an L2 penalty, ``C = 1.0`` (sklearn's convention: the penalty is
  ``0.5 * |w|^2`` plus ``C`` times the summed log loss; the intercept is not penalized). Features are
  standardized with each fold's training mean and standard deviation. Nothing is tuned.

  * Model ``A``: ``vol_spike_20d`` only.
  * Model ``B``: ``vol_spike_20d`` and ``hankel_dmd_shift``.

* Both are fitted inside the same purged, expanding walk-forward folds as :func:`evaluate.walk_forward`
  (same aligned days, ``min_train``, ``step``, ``test_start`` and ``horizon`` purge), so every fold
  trains only on rows whose target was known before the fold starts.
* Metric: pooled out-of-sample AUC of ``B`` minus ``A``, with a paired circular block-bootstrap 95%
  range from :mod:`regime_net.uncertainty`. DMD adds value only if the whole range is above zero.
* Only days up to :data:`holdout.DEFAULT_END` (2025-12-31) are used.

Run with ``python -m regime_net.incremental``.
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

from regime_net import db, foldauc, labels, uncertainty
from regime_net.config import Settings
from regime_net.evaluate import WalkForwardConfig, _auc, model_scores
from regime_net.holdout import DEFAULT_END, data_start_for

log = logging.getLogger(__name__)

IDEA_ID = "incremental-dmd-over-vol"
DEFAULT_CFG = WalkForwardConfig()
C = 1.0
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "A": ("vol_spike_20d",),
    "B": ("vol_spike_20d", "hankel_dmd_shift"),
}


# --------------------------------------------------------------------------- logistic regression


@dataclass(frozen=True)
class LogitModel:
    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coef: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=float) - self.mean) / self.scale
        return 1.0 / (1.0 + np.exp(-(self.intercept + z @ self.coef)))


def fit_logistic(X: np.ndarray, y: np.ndarray, c: float = C, max_iter: int = 100,
                 tol: float = 1e-10) -> LogitModel:
    """L2-penalized logistic regression on standardized features, fitted by Newton's method.

    Minimizes ``0.5 * |w|^2 + c * sum(log loss)``; the intercept is not penalized. If the training
    labels hold only one class, the model is a constant at the (clipped) training rate.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X must be 2-D with one row per label")
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    k = X.shape[1]
    rate = float(y.mean())
    if rate in (0.0, 1.0):
        r = min(max(rate, 1e-6), 1 - 1e-6)
        return LogitModel(mean, scale, float(np.log(r / (1 - r))), np.zeros(k))

    A = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    pen = np.r_[0.0, np.ones(k)]
    beta = np.zeros(k + 1)
    beta[0] = np.log(rate / (1 - rate))
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(A @ beta)))
        grad = c * A.T @ (p - y) + pen * beta
        hess = c * (A.T * (p * (1 - p))) @ A + np.diag(pen) + 1e-12 * np.eye(k + 1)
        delta = np.linalg.solve(hess, grad)
        beta -= delta
        if np.max(np.abs(delta)) < tol:
            break
    return LogitModel(mean, scale, float(beta[0]), beta[1:].copy())


# --------------------------------------------------------------------------- walk-forward


def fold_rows(
    index: pd.Index, horizon: int, min_train: int = 504, step: int = 63, test_start: date | None = None
) -> list[tuple[slice, slice]]:
    """``(train, test)`` row slices, the same folds as :func:`evaluate.walk_forward`.

    Training stops ``horizon`` rows before the test fold, whose targets are not yet known.
    """
    first = min_train
    if test_start is not None:
        first = max(first, int(index.searchsorted(pd.Timestamp(test_start))))
    return [(slice(0, max(i - horizon, 0)), slice(i, min(i + step, len(index))))
            for i in range(first, len(index), step)]


def incremental_walk_forward(
    features: pd.DataFrame,
    target: pd.Series,
    horizon: int,
    min_train: int = 504,
    step: int = 63,
    test_start: date | None = None,
    feature_sets: dict[str, tuple[str, ...]] = FEATURE_SETS,
    c: float = C,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Out-of-sample probabilities per feature set. Returns ``(preds, fold_records)``.

    ``preds`` has columns ``y, fold`` and one ``p_<name>`` per feature set; every row is out of sample.
    Training rows with an unknown target are skipped.
    """
    cols = sorted({c_ for s in feature_sets.values() for c_ in s})
    df = features[cols].dropna()
    y_all = target.reindex(df.index)
    out, folds = [], []
    for k, (tr, te) in enumerate(fold_rows(df.index, horizon, min_train, step, test_start)):
        train, test = df.iloc[tr], df.iloc[te]
        y_tr = y_all.iloc[tr]
        known = y_tr.notna().to_numpy()
        y_bin = y_tr.to_numpy(dtype=float)[known] > 0.5
        fold = pd.DataFrame({"y": y_all.iloc[te], "fold": k}, index=test.index)
        record: dict[str, Any] = {
            "fold": k, "train_end": train.index[-1] if len(train) else None,
            "test_start": test.index[0], "test_end": test.index[-1],
            "n_train": int(known.sum()), "n_train_pos": int(y_bin.sum()),
        }
        for name, fs in feature_sets.items():
            X_tr = train[list(fs)].to_numpy(dtype=float)[known]
            if len(X_tr) == 0:
                p = np.full(len(test), np.nan)
                record[f"coef_{name}"] = None
            else:
                model = fit_logistic(X_tr, y_bin, c)
                p = model.predict(test[list(fs)].to_numpy(dtype=float))
                record[f"coef_{name}"] = dict(zip(fs, model.coef.tolist(), strict=True))
            fold[f"p_{name}"] = p
        out.append(fold)
        folds.append(record)
    if not out:
        return pd.DataFrame(columns=["y", "fold", *(f"p_{n}" for n in feature_sets)]), folds
    return pd.concat(out), folds


def compare(preds: pd.DataFrame, base: str = "A", other: str = "B") -> dict[str, float]:
    """Pooled out-of-sample AUC of each model and ``other - base``, with paired 95% block ranges."""
    m = preds["y"].notna().to_numpy() & preds[f"p_{base}"].notna().to_numpy() \
        & preds[f"p_{other}"].notna().to_numpy()
    y = preds["y"].to_numpy(dtype=float)[m] > 0.5
    pa = preds[f"p_{base}"].to_numpy(dtype=float)[m]
    pb = preds[f"p_{other}"].to_numpy(dtype=float)[m]
    nan = float("nan")
    res: dict[str, float] = {"n_days": int(m.sum()), "n_pos": int(y.sum())}
    if y.size == 0:
        return res | {k: nan for k in ("auc_A", "auc_B", "auc_diff")}
    stats = {
        f"auc_{base}": lambda r: _auc(y[r], pa[r]),
        f"auc_{other}": lambda r: _auc(y[r], pb[r]),
        "auc_diff": lambda r: _auc(y[r], pb[r]) - _auc(y[r], pa[r]),
    }
    idx = uncertainty.block_indices(y.size)
    rows = np.arange(y.size)
    for key, stat in stats.items():
        res[key] = stat(rows)
        res[f"{key}_lo"], res[f"{key}_hi"] = uncertainty.interval(stat, idx)
    return res


# --------------------------------------------------------------------------- orchestration


def run_incremental(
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
    scores = model_scores(returns, cfg, spec.reference_symbol)
    features = pd.DataFrame({k: scores[k] for k in FEATURE_SETS["B"]})
    preds, folds = incremental_walk_forward(
        features, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start)
    return {"idea": IDEA_ID, "end": end.isoformat(), "n_folds": len(folds),
            **compare(preds), "within_fold": foldauc.within_fold_compare(preds),
            "folds": folds, "preds": preds}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.incremental",
                                     description="Does hankel_dmd_shift add AUC on top of vol_spike_20d?")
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
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=data_start_for(IDEA_ID))
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "feature_sets": FEATURE_SETS, "C": C,
                  "universe": list(returns.columns), "end": DEFAULT_END.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, "incremental_auc", config, test_start=cfg.test_start)
        try:
            res = run_incremental(returns, cfg, spec)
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
    print(f"A  vol_spike_20d                  AUC {cell('auc_A')}")
    print(f"B  vol_spike_20d + hankel_dmd_shift AUC {cell('auc_B')}")
    print(f"B - A                              {cell('auc_diff')}  (95% paired block range)")
    lo = res["auc_diff_lo"]
    print("Verdict:", "DMD adds AUC (range above 0)" if np.isfinite(lo) and lo > 0
          else "no evidence DMD adds AUC (range not above 0)")
    print("\n".join(foldauc.describe(res["within_fold"])))


if __name__ == "__main__":
    main()
