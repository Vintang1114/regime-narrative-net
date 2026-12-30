import json

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, labels


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    y = pd.Series((rng.random(n) < 0.1).astype(float), index=idx)
    score = pd.Series(y.to_numpy() * 2 + rng.normal(0, 1, n), index=idx)
    return score, y


def test_fit_threshold_separable():
    s = pd.Series([0.0, 0.1, 0.2, 0.3, 5.0, 6.0])
    y = pd.Series([0, 0, 0, 0, 1, 1], dtype=float)
    thr = evaluate.fit_threshold(s, y)
    assert 0.3 <= thr < 5.0


def test_fit_threshold_no_positives_falls_back_to_quantile():
    s = pd.Series(np.arange(100, dtype=float))
    assert evaluate.fit_threshold(s, pd.Series(np.zeros(100))) == pytest.approx(94.05)
    assert evaluate.fit_threshold(pd.Series([], dtype=float), pd.Series([], dtype=float)) == float("inf")


def test_walk_forward_purges_and_expands():
    score, y = _toy()
    h = 20
    preds, folds = evaluate.walk_forward(score, y, horizon=h, min_train=200, step=50)
    assert [f["n_train"] for f in folds] == [200 - h, 250 - h, 300 - h, 350 - h]
    for f in folds:
        assert f["train_end"] < f["test_start"]
    assert preds.index.min() == score.index[200] and preds.index.is_unique
    assert len(preds) == 200


def test_walk_forward_respects_test_start():
    score, y = _toy()
    preds, folds = evaluate.walk_forward(score, y, 20, min_train=100, step=50,
                                         test_start=score.index[300].date())
    assert folds[0]["test_start"] == score.index[300]


@pytest.mark.parametrize("cut", [260, 330])
def test_future_data_never_alters_past_predictions(cut):
    score, y = _toy()
    s2, y2 = score.copy(), y.copy()
    s2.iloc[cut:] = 100.0
    y2.iloc[cut:] = 1.0 - y2.iloc[cut:]
    p1, _ = evaluate.walk_forward(score, y, 20, min_train=200, step=50)
    p2, _ = evaluate.walk_forward(s2, y2, 20, min_train=200, step=50)
    end = score.index[cut - 1]
    # Alerts and thresholds before the cut never depend on later scores or labels.
    pd.testing.assert_frame_equal(p1.loc[:end, ["score", "threshold", "alert", "fold"]],
                                  p2.loc[:end, ["score", "threshold", "alert", "fold"]])


def test_score_predictions_hand_example():
    idx = pd.bdate_range("2021-01-01", periods=10)
    preds = pd.DataFrame({
        "score": [0, 0, 1, 1, 0, 0, 0, 0, 0, 0.0],
        "y":     [0, 0, 1, 1, 1, np.nan, 0, 0, 0, 0],
        "alert": [False, False, True, True, False, False, False, False, False, True],
    }, index=idx)
    onsets = pd.Series(False, index=idx)
    onsets.iloc[5] = True
    m = evaluate.score_predictions(preds, onsets, horizon=3)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["n_events"] == 1 and m["event_recall"] == 1.0
    assert m["mean_lead_days"] == 3.0          # first alert in window [2, 5) at pos 2


def test_vol_spike_score_is_causal(synthetic_returns):
    r = synthetic_returns()["SPY"]
    r2 = r.copy()
    r2.iloc[400:] *= 5
    a, b = evaluate.vol_spike_score(r), evaluate.vol_spike_score(r2)
    pd.testing.assert_series_equal(a.iloc[:400], b.iloc[:400])


def test_run_evaluation_logs_runs(con, synthetic_returns):
    rets = synthetic_returns(n=800, crash_at=600)
    cfg = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                     score_lookback=120, score_min_periods=40)
    results = evaluate.run_evaluation(con, rets, cfg)
    assert tuple(results) == evaluate.REPORTED

    # All models are tested on identical days, even though their scores warm up at different speeds.
    spans = [[(f["test_start"], f["test_end"], f["n_train"]) for f in r["folds"]] for r in results.values()]
    assert all(s == spans[0] for s in spans)

    n_ok = db.fetch_one(con, "SELECT count(*) FROM runs WHERE kind = 'walk_forward' AND status = 'ok'")
    assert n_ok == (len(evaluate.REPORTED),)
    row = db.fetch_one(con, "SELECT config_json, metrics_json, train_end, test_start FROM runs "
                            "WHERE json_extract_string(config_json, '$.model') = 'hankel_dmd_shift'")
    config, metrics = json.loads(row[0]), json.loads(row[1])
    assert config["label_fingerprint"] == labels.FROZEN_SPEC.fingerprint()
    assert metrics["n_folds"] >= 1 and metrics["n_events"] >= 1
    assert row[2] is not None and row[3] is not None and row[2] < row[3]


def test_run_evaluation_requires_reference_symbol(con, synthetic_returns):
    with pytest.raises(ValueError, match="reference symbol"):
        evaluate.run_evaluation(con, synthetic_returns().drop(columns="SPY"))


def test_ranges_surround_estimates(con, synthetic_returns):
    cfg = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                     score_lookback=120, score_min_periods=40)
    results = evaluate.run_evaluation(con, synthetic_returns(n=800, crash_at=600), cfg)
    base = results["vol_spike_20d"]
    assert base["auc_lo"] <= base["auc"] <= base["auc_hi"]
    assert base["auc_gain"] == base["auc_gain_lo"] == base["auc_gain_hi"] == 0
    assert results["hankel_dmd_shift"]["auc_gain"] == pytest.approx(
        results["hankel_dmd_shift"]["auc"] - base["auc"])


def test_run_evaluation_marks_runs_failed(con, synthetic_returns, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(evaluate, "dmd_shift_score", boom)
    with pytest.raises(RuntimeError, match="boom"):
        evaluate.run_evaluation(con, synthetic_returns())
    assert con.execute("SELECT DISTINCT status FROM runs").fetchall() == [("failed",)]


def test_model_scores_are_causal(synthetic_returns):
    cfg = evaluate.WalkForwardConfig(dmd_window=40, dmd_delays=3, score_lookback=120, score_min_periods=40)
    r = synthetic_returns(n=400, crash_at=300)
    r2 = r.copy()
    r2.iloc[350:] *= 5
    a, b = evaluate.model_scores(r, cfg), evaluate.model_scores(r2, cfg)
    assert tuple(a) == evaluate.MODELS
    end = r.index[349]
    for name in evaluate.MODELS:
        pd.testing.assert_series_equal(a[name].loc[:end], b[name].loc[:end])
