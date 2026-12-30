"""incremental same-row check: raw vol_spike_20d vs logistic A on the same rows. Synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from regime_net import evaluate, incremental, labels
from regime_net.evaluate import _auc

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _flipping(n=900, seed=0):
    """A high raw score warns on every test day, but the training-only first 300 days say the opposite.

    Those early days hold many positives with a strong negative slope, so every expanding-window
    logistic fit keeps a negative slope and ranks the test days backwards: (b) falls below 0.5 while
    (a), the raw score on the same rows, stays well above it.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    x = rng.normal(size=n)
    early = np.arange(n) < 300
    logit = np.where(early, -4.0 * x, -3.0 + 2.0 * x)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    feats = pd.DataFrame({"vol_spike_20d": x, "hankel_dmd_shift": rng.normal(size=n)}, index=idx)
    return feats, pd.Series(y, index=idx)


def test_logistic_fits_flip_ranking_so_a_differs_from_b():
    feats, y = _flipping()
    preds, folds = incremental.incremental_walk_forward(feats, y, 20, 300, 60)
    res = incremental.same_rows(preds, feats["vol_spike_20d"])
    assert res["label"] == "post-hoc diagnostic, no verdict"
    assert res["auc_A_incremental_rows"] == incremental.compare(preds)["auc_A"]
    m = preds["y"].notna()
    raw = feats["vol_spike_20d"].reindex(preds.index[m]).to_numpy()
    assert res["auc_raw_incremental_rows"] == _auc(preds.loc[m, "y"].to_numpy() > 0.5, raw)
    assert all(f["coef_A"]["vol_spike_20d"] < 0 for f in folds)
    assert res["auc_raw_incremental_rows"] > 0.7 and res["auc_A_incremental_rows"] < 0.3
    assert res["n_incremental_rows"] == int(m.sum()) and res["n_raw_missing"] == 0
    assert np.isnan(res["auc_raw_main_rows"])


def test_one_fold_logistic_is_a_monotone_map_of_the_raw_score():
    """One fold: the logistic is a monotone map of the raw score, so (a) and (b) agree up to the sign."""
    feats, y = _flipping()
    preds, folds = incremental.incremental_walk_forward(feats.iloc[:600], y.iloc[:600], 20, 540, 60)
    assert preds["fold"].nunique() == 1
    res = incremental.same_rows(preds, feats["vol_spike_20d"])
    a, b = res["auc_raw_incremental_rows"], res["auc_A_incremental_rows"]
    assert b == pytest.approx(a if folds[0]["coef_A"]["vol_spike_20d"] > 0 else 1 - a)


def test_main_eval_rows_match_main_evaluation_filter(synthetic_returns):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    spec = labels.FROZEN_SPEC
    lab = labels.build_labels(rets[spec.reference_symbol], spec)
    score = evaluate.model_scores(rets, CFG, spec.reference_symbol)["vol_spike_20d"]
    rows = incremental.main_eval_rows(score, lab["target"], spec.horizon, CFG.min_train, CFG.step)
    wf, _ = evaluate.walk_forward(score, lab["target"], spec.horizon, CFG.min_train, CFG.step)
    scored = evaluate.score_predictions(wf, lab["onset"], spec.horizon)
    assert len(rows) == scored["n_scored_days"] < len(wf)          # calm-day filter drops some days
    assert rows.index.equals(wf.index[wf["y"].notna()])
    assert not lab["stress"].reindex(rows.index).any()
    assert _auc(rows["y"].to_numpy() > 0.5, rows["score"].to_numpy()) == pytest.approx(scored["auc"])


def test_run_incremental_same_rows_uses_main_eval_rows(synthetic_returns):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    res = incremental.run_incremental(rets, CFG)
    sr = res["same_rows"]
    pooled = incremental.compare(res["preds"])
    assert sr["auc_A_incremental_rows"] == pooled["auc_A"] or np.isnan(pooled["auc_A"])
    assert sr["n_incremental_rows"] == pooled["n_days"]
    # Same aligned scores, same folds, same label filter: the two row sets coincide.
    assert sr["n_main_rows"] > 0
    assert sr["n_main_rows"] == sr["n_shared_rows"] == sr["n_incremental_rows"]
    assert sr["auc_raw_main_rows"] == sr["auc_raw_incremental_rows"] or (
        np.isnan(sr["auc_raw_main_rows"]) and np.isnan(sr["auc_raw_incremental_rows"]))
    lines = incremental.describe_same_rows(sr)
    assert lines[0] == "Same-row check (post-hoc diagnostic, no verdict):"
