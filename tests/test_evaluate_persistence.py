"""vol_spike_persist3: alert only after the vol_spike_20d rule fired on k=3 consecutive trading days.

Offline: synthetic data, in-memory DuckDB, no API keys.
"""

import json

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, labels
from tests.conftest import make_synthetic_returns

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def test_k_is_fixed_and_declared_in_holdout_log():
    assert evaluate.PERSIST_K == 3
    from regime_net.holdout import logged_ideas

    rules = logged_ideas()[evaluate.PERSIST_MODEL]["rules"]
    assert "k=3" in rules and "never varied" in rules and "2025-12-31" in rules


def _preds(score: pd.Series, thr: float | list[float]) -> pd.DataFrame:
    return pd.DataFrame({"score": score, "y": 0.0, "threshold": thr, "alert": score > thr, "fold": 0},
                        index=score.index)


def test_alert_needs_k_consecutive_days_above_threshold():
    idx = pd.bdate_range("2024-01-01", periods=12)
    fired = [0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1]
    base = pd.Series(np.where(fired, 2.0, 0.0), index=idx)
    out = evaluate.persistence_predictions(base, _preds(base, 1.0).iloc[3:])
    expected = [0, 0, 0, 1, 1, 0, 0, 0, 1]   # days 3..11: needs days t-2, t-1, t all fired
    assert out["alert"].astype(int).tolist() == expected
    # The variant's alerts are a subset of the base rule's alerts.
    assert not (out["alert"] & ~(base.loc[out.index] > 1.0)).any()


def test_runs_shorter_than_k_never_alert_and_k_one_is_the_base_rule():
    idx = pd.bdate_range("2024-01-01", periods=30)
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(size=30), index=idx)
    preds = _preds(base, 0.0).iloc[5:]
    one = evaluate.persistence_predictions(base, preds, k=1)
    pd.testing.assert_series_equal(one["alert"], preds["alert"])
    three = evaluate.persistence_predictions(base, preds)
    above = (base > 0.0).astype(int)
    run3 = above.rolling(3).sum().loc[preds.index] == 3
    assert three["alert"].tolist() == run3.tolist()


def test_uses_the_threshold_of_the_fold_holding_t():
    # Earlier days are judged against today's threshold, even if they sat in another fold.
    idx = pd.bdate_range("2024-01-01", periods=6)
    base = pd.Series([0.0, 0.0, 1.5, 1.5, 1.5, 1.5], index=idx)
    preds = _preds(base, 1.0).iloc[2:]
    preds["threshold"] = [1.0, 1.0, 2.0, 1.0]
    out = evaluate.persistence_predictions(base, preds)
    assert out["alert"].tolist() == [False, False, False, True]
    assert (out["threshold"] == preds["threshold"]).all() and (out["fold"] == preds["fold"]).all()


def test_missing_prior_scores_raise():
    idx = pd.bdate_range("2024-01-01", periods=5)
    base = pd.Series(1.0, index=idx)
    with pytest.raises(ValueError, match="missing"):
        evaluate.persistence_predictions(base, _preds(base, 0.0).iloc[1:])


def test_no_lookahead_alert_at_t_uses_data_up_to_t_only():
    rets = make_synthetic_returns(n=800, crash_at=600)
    target = labels.build_labels(rets["SPY"])["target"]

    def pipeline(r):
        score = evaluate.vol_spike_score(r["SPY"], CFG.vol_window, CFG.score_lookback,
                                         CFG.score_min_periods)
        preds, _ = evaluate.walk_forward(score.dropna(), target, labels.FROZEN_SPEC.horizon,
                                         CFG.min_train, CFG.step)
        return evaluate.persistence_predictions(score, preds)

    base = pipeline(rets)
    for frac in (0.1, 0.5, 0.9):
        k = base.index[int(frac * (len(base) - 1))]
        shocked = rets.copy()
        after = shocked.index > k
        shocked.loc[after] = np.random.default_rng(7).normal(-0.01, 0.05, shocked.loc[after].shape)
        # The target is held fixed (it looks ahead by design); only the inputs after k change.
        other = pipeline(shocked)
        cols = ["score", "threshold", "alert"]
        pd.testing.assert_frame_equal(base.loc[:k, cols], other.loc[:k, cols])


def test_run_evaluation_reports_variant_next_to_base(con, synthetic_returns):
    results = evaluate.run_evaluation(con, synthetic_returns(n=800, crash_at=600), CFG)
    assert list(results)[:2] == [evaluate.PERSIST_BASE, evaluate.PERSIST_MODEL]
    base, var = results[evaluate.PERSIST_BASE], results[evaluate.PERSIST_MODEL]
    # Same purged folds, same thresholds, same test days and same frozen labels.
    assert [f["threshold"] for f in var["folds"]] == [f["threshold"] for f in base["folds"]]
    assert var["n_test_days"] == base["n_test_days"] and var["base_rate"] == base["base_rate"]
    assert var["alert_rate"] <= base["alert_rate"]
    assert evaluate.PERSIST_MODEL in base["chance"].index
    assert any(c.startswith(evaluate.PERSIST_MODEL) for c in base["episodes"].columns)
    row = db.fetch_one(con, "SELECT config_json FROM runs WHERE json_extract_string(config_json, "
                            "'$.model') = ?", [evaluate.PERSIST_MODEL])
    config = json.loads(row[0])
    assert config["persist_k"] == 3 and config["base_model"] == "vol_spike_20d"
    assert config["label_fingerprint"] == labels.FROZEN_SPEC.fingerprint()
