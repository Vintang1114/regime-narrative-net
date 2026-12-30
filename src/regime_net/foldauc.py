"""Within-fold AUC: a post-hoc diagnostic for walk-forward comparisons.

The pooled out-of-sample AUC ranks every out-of-sample day against every other, across folds. Each
fold has its own fitted model, so its probabilities carry that fold's intercept and scale. A model
that ranks days perfectly inside every fold can still score a low pooled AUC when one fold's
probabilities sit above another's. The within-fold AUC compares days only with days of the same fold:
it is the AUC inside each fold, averaged with weights equal to that fold's number of positive-negative
pairs (so it equals the AUC over all within-fold pairs). Folds with only one class have no pairs and
are skipped and counted.

This is a post-hoc diagnostic. The pre-declared verdicts stay on the pooled AUC and its range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime_net.evaluate import _auc

LABEL = "post-hoc diagnostic"


def within_fold_auc(y: np.ndarray, score: np.ndarray, fold: np.ndarray) -> dict[str, float]:
    """Pair-weighted mean of the per-fold AUCs.

    Returns ``auc`` (NaN if no fold has both classes), ``n_folds_used`` and ``n_folds_skipped``.
    """
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    fold = np.asarray(fold)
    total, weight, used, skipped = 0.0, 0.0, 0, 0
    for k in pd.unique(fold):
        m = fold == k
        n_pos = int(y[m].sum())
        pairs = n_pos * (int(m.sum()) - n_pos)
        if pairs == 0:
            skipped += 1
            continue
        total += pairs * _auc(y[m], score[m])
        weight += pairs
        used += 1
    return {"auc": total / weight if weight else float("nan"),
            "n_folds_used": used, "n_folds_skipped": skipped}


def within_fold_compare(preds: pd.DataFrame, base: str = "A", other: str = "B") -> dict[str, object]:
    """Within-fold AUC of ``base``, ``other`` and ``other - base`` on the rows :func:`compare` uses.

    Both models use the same rows and the same pair weights, so the difference is the weighted mean of
    the per-fold differences. No range and no verdict: this only explains the pooled numbers.
    """
    m = preds["y"].notna().to_numpy() & preds[f"p_{base}"].notna().to_numpy() \
        & preds[f"p_{other}"].notna().to_numpy()
    y = preds["y"].to_numpy(dtype=float)[m] > 0.5
    fold = preds["fold"].to_numpy()[m]
    a = within_fold_auc(y, preds[f"p_{base}"].to_numpy(dtype=float)[m], fold)
    b = within_fold_auc(y, preds[f"p_{other}"].to_numpy(dtype=float)[m], fold)
    return {"label": LABEL, f"auc_{base}": a["auc"], f"auc_{other}": b["auc"],
            "auc_diff": b["auc"] - a["auc"],
            "n_folds_used": a["n_folds_used"], "n_folds_skipped": a["n_folds_skipped"]}


def describe(res: dict[str, object], base: str = "A", other: str = "B") -> list[str]:
    """Printable lines for :func:`within_fold_compare`."""
    return [
        f"Within-fold AUC ({LABEL}; days ranked only against days of the same fold, no verdict):",
        f"  {base} {res[f'auc_{base}']:.3f}   {other} {res[f'auc_{other}']:.3f}   "
        f"{other} - {base} {res['auc_diff']:+.3f}   "
        f"folds used {res['n_folds_used']}, skipped (one class) {res['n_folds_skipped']}",
    ]
