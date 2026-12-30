"""spells: alert-spell diagnostic (exploratory). Offline, synthetic data only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, holdout, spells
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)
H = 20


def _case(alert_days, onset_days, n=200, oos_from=0):
    idx = pd.bdate_range("2021-01-04", periods=n)
    onsets = pd.Series(False, index=idx)
    onsets.iloc[list(onset_days)] = True
    alert = np.zeros(n, dtype=bool)
    alert[list(alert_days)] = True
    pred = pd.DataFrame({"alert": alert}, index=idx).iloc[oos_from:]
    return pred, onsets


def test_find_spells():
    sp = spells.find_spells(np.array([1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool))
    assert sp.to_dict(orient="list") == {"start": [0, 4, 6], "end": [1, 4, 8], "days": [2, 1, 3]}
    assert spells.find_spells(np.zeros(5, dtype=bool)).empty


def test_always_on_gives_one_spell_and_no_new_alerts():
    pred, onsets = _case(range(200), [60, 120], n=220, oos_from=0)
    pred = pred.reindex(onsets.index[:200])
    sp, caught = spells.model_spells(pred, onsets, H)
    s = spells.summarize(sp, caught)
    assert s["n_spells"] == 1 and s["n_caught"] == 2 and s["n_new"] == 0 and s["n_running"] == 2
    assert list(caught["age_days"]) == [60, 120]
    assert caught["left_censored"].all() and sp["left_censored"].all()


def test_new_versus_running_and_followed_share():
    # spell A (days 10-12) followed by onset 30; spell B (40-100) runs into onset 110's window;
    # spell C (150-151) has no onset within 20 days; onset 30 window [10, 30) starts at A's start -> new.
    pred, onsets = _case([*range(10, 13), *range(40, 101), 150, 151], [30, 110], n=200)
    sp, caught = spells.model_spells(pred, onsets, H)
    assert list(sp["days"]) == [3, 61, 2] and list(sp["followed"]) == [True, True, False]
    assert caught.to_dict(orient="list")["kind"] == ["new", "running"]
    assert caught["age_days"].iloc[1] == 70
    s = spells.summarize(sp, caught)
    assert s["share_followed"] == pytest.approx(2 / 3) and s["median_spell_days"] == 3
    assert s["median_running_age_days"] == 70


def test_spell_near_end_is_not_judged():
    pred, onsets = _case([190], [], n=200)
    sp, _ = spells.model_spells(pred, onsets, H)
    assert not sp["judged"].iloc[0] and sp["followed"].iloc[0] is None
    assert np.isnan(spells.summarize(sp, pd.DataFrame(columns=["kind", "age_days"]))["share_followed"])


def test_caught_count_matches_evaluate(synthetic_returns):
    rets = synthetic_returns(n=1000, crash_at=600)
    lab = evaluate.labels.build_labels(rets["SPY"])
    res = spells.run_spells(rets, CFG)
    preds = spells.oos_predictions(rets, lab, CFG, evaluate.labels.FROZEN_SPEC)
    assert list(res["summary"].columns) == list(evaluate.REPORTED)
    for m, p in preds.items():
        sc = evaluate.score_predictions(p, lab["onset"], H)
        caught = round(sc["event_recall"] * sc["n_events"]) if sc["n_events"] else 0
        assert res["summary"][m]["n_caught"] == caught


def test_never_reads_holdout(synthetic_returns, monkeypatch):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")
    seen = []
    real = spells.oos_predictions

    def spy(r, *a, **k):
        seen.append(r.index[-1])
        return real(r, *a, **k)

    monkeypatch.setattr(spells, "oos_predictions", spy)
    spells.run_spells(rets, CFG)
    assert seen == [pd.Timestamp(holdout.DEFAULT_END)]
    with pytest.raises(ValueError, match="holdout"):
        spells.run_spells(rets, CFG, end=date(2026, 3, 1))


def test_cli_logs_spells_run_and_labels_exploratory(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2017-01-02", periods=len(rets), name="ts")
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    starts = []

    def load(con, universe, start=None, **_):
        starts.append(start)
        return rets

    monkeypatch.setattr(spells.db, "load_log_returns", load)
    monkeypatch.setattr(spells, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    spells.main(["--db", str(path), "--min-train", "300", "--step", "60",
                 "--window", "40", "--delays", "3", "--test-start", "2017-06-01"])
    out = capsys.readouterr().out
    assert out.startswith("EXPLORATORY") and "share_followed" in out
    assert starts == [Settings.from_env().data_start]
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status FROM runs")
    finally:
        con.close()
    assert row == ("spells", "ok")
