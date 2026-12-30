"""evaluate.chance_recall: circular-shift placebo for event recall and precision (synthetic data only)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import evaluate

N, H, SHIFTS = 600, 20, 199
ONSET_POS = (90, 233, 410)          # irregular spacing so no shift lines up every window


def _setup(alert_kind="random", end_day="2025-12-31", extra=0):
    idx = pd.bdate_range(end=end_day, periods=N)
    if extra:
        idx = idx.append(pd.bdate_range(idx[-1] + pd.offsets.BDay(), periods=extra))
    onsets = pd.Series(False, index=idx)
    onsets.iloc[list(ONSET_POS)] = True
    target = pd.Series(0.0, index=idx)
    for pos in ONSET_POS:
        target.iloc[pos - H: pos] = 1.0
    if alert_kind == "always":
        alert = np.ones(len(idx), dtype=bool)
    elif alert_kind == "perfect":
        alert = target.to_numpy() > 0.5
    else:
        alert = np.random.default_rng(1).random(len(idx)) < 0.3
    preds = {"m": pd.DataFrame({"score": alert.astype(float), "y": target, "alert": alert}, index=idx)}
    return preds, target, onsets


def test_shift_keeps_alert_count():
    a = np.random.default_rng(0).random(300) < 0.37
    shifted = evaluate.circular_shifts(a, n_shifts=50, seed=3)
    assert shifted.shape == (50, 300)
    assert (shifted.sum(axis=1) == a.sum()).all()
    assert not (shifted == a).all(axis=1).any()          # no shift is the identity


def test_same_seed_same_result():
    preds, target, onsets = _setup()
    a = evaluate.chance_recall(preds, target, onsets, n_shifts=SHIFTS, seed=7)
    b = evaluate.chance_recall(preds, target, onsets, n_shifts=SHIFTS, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["note"] == evaluate.CHANCE_NOTE


def test_always_on_alert_is_not_better_than_chance():
    preds, target, onsets = _setup("always")
    r = evaluate.chance_recall(preds, target, onsets, n_shifts=SHIFTS).loc["m"]
    assert r["n_events"] == len(ONSET_POS)
    assert r["event_recall"] == 1.0 and r["event_recall_placebo"] == 1.0
    assert r["event_recall_p"] == pytest.approx(1.0)
    assert r["precision_p"] == pytest.approx(1.0)


def test_perfect_foresight_gets_min_p():
    preds, target, onsets = _setup("perfect")
    r = evaluate.chance_recall(preds, target, onsets, n_shifts=SHIFTS).loc["m"]
    assert r["event_recall"] == 1.0 and r["precision"] == 1.0
    assert r["event_recall_placebo"] < 1.0 and r["precision_placebo"] < 1.0
    assert r["event_recall_p"] == pytest.approx(1 / (SHIFTS + 1))
    assert r["precision_p"] == pytest.approx(1 / (SHIFTS + 1))


def test_end_is_respected():
    preds, target, onsets = _setup()
    base = evaluate.chance_recall(preds, target, onsets, n_shifts=SHIFTS)
    long_preds, long_target, long_onsets = _setup(extra=100)
    end = long_preds["m"].index[N - 1].date()
    long_preds["m"].loc[long_preds["m"].index > pd.Timestamp(end), "alert"] = True
    long_onsets.iloc[N + 50] = True
    cut = evaluate.chance_recall(long_preds, long_target, long_onsets, n_shifts=SHIFTS, end=end)
    assert cut.loc["m", "n_days"] == N
    pd.testing.assert_frame_equal(base, cut)
    full = evaluate.chance_recall(long_preds, long_target, long_onsets, n_shifts=SHIFTS,
                                  end=date(2030, 1, 1))
    assert full.loc["m", "n_days"] == N + 100
