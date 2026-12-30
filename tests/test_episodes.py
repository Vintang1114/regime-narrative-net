"""episodes: sudden-vs-slow crash breakdown (exploratory). Offline, synthetic data only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import db, episodes, evaluate, holdout
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _path(trough_offset, n=40, start="2021-03-01"):
    """Log returns that fall steadily until ``trough_offset`` inside the episode, then recover."""
    idx = pd.bdate_range("2021-01-01", periods=120)
    r = pd.Series(0.001, index=idx)
    first = int(idx.searchsorted(pd.Timestamp(start)))
    r.iloc[first + 1: first + trough_offset + 1] = -0.01
    r.iloc[first + trough_offset + 1: first + n] = 0.004
    return r, idx[first].date().isoformat(), idx[first + n - 1].date().isoformat()


@pytest.mark.parametrize("offset,speed", [(3, "sudden"), (15, "sudden"), (16, "slow"), (30, "slow")])
def test_classify_by_trough_offset(offset, speed):
    r, a, b = _path(offset)
    out = episodes.classify_episode(r, a, b)
    assert out["trough_offset"] == offset and out["speed"] == speed
    assert out["max_drawdown"] == pytest.approx(np.exp(-0.01 * offset) - 1)


def test_classify_uses_running_peak_inside_episode_only():
    idx = pd.bdate_range("2021-01-01", periods=60)
    r = pd.Series(0.0, index=idx)
    r.iloc[5:15] = -0.02            # a big fall before the episode does not count
    r.iloc[40] = -0.05              # inside: trough 10 days after the episode start (day 30)
    out = episodes.classify_episode(r, idx[30].date().isoformat(), idx[59].date().isoformat())
    assert out["trough_offset"] == 10 and out["speed"] == "sudden"
    assert out["max_drawdown"] == pytest.approx(np.exp(-0.05) - 1)
    assert episodes.classify_episode(r, "1990-01-01", "1990-02-01")["speed"] == "no data"


def test_speed_summary_hand_example():
    days = pd.bdate_range("2020-01-01", periods=100)
    d = [x.date().isoformat() for x in days]
    table = pd.DataFrame({
        "onset": [d[20], d[50], d[80], "not in test period"],
        "m warned": ["yes", "no", "yes", "-"],
        "m first alert": [d[15], d[60], d[78], "-"],
    }, index=["e1", "e2", "e3", "e4"])
    speeds = pd.DataFrame({"speed": ["sudden", "slow", "slow", "sudden"]}, index=table.index)
    s = episodes.speed_summary(table, speeds, ["m"], days)
    assert s.loc[("sudden", "m")].to_dict() == {
        "n_episodes": 2, "n_judged": 1, "n_warned": 1, "warn_rate": 1.0, "median_lead_days": 5.0}
    slow = s.loc[("slow", "m")]
    assert slow["n_judged"] == 2 and slow["warn_rate"] == 0.5 and slow["median_lead_days"] == 2.0


def test_run_episodes_matches_episode_table_and_stops_at_default_end(synthetic_returns, monkeypatch):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    eps = (("2024-01-02", "2024-03-29"), ("2025-03-03", "2025-05-30"))
    seen = []
    real = episodes.model_scores

    def spy(r, *a, **k):
        seen.append(r.index[-1])
        return real(r, *a, **k)

    monkeypatch.setattr(episodes, "model_scores", spy)
    res = episodes.run_episodes(rets, CFG, episodes=eps)
    assert seen == [pd.Timestamp(holdout.DEFAULT_END)]
    assert list(res["episodes"].index) == [f"{a} to {b}" for a, b in eps]
    assert set(res["summary"].index.get_level_values("model")) == set(evaluate.REPORTED)
    assert res["summary"]["n_episodes"].groupby("class").first().sum() == len(eps)
    with pytest.raises(ValueError, match="holdout"):
        episodes.run_episodes(rets, CFG, end=date(2026, 3, 1))


def test_cli_logs_one_run_and_labels_exploratory(synthetic_returns, tmp_path, monkeypatch, capsys):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2017-01-02", periods=len(rets), name="ts")
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setattr(episodes.db, "load_log_returns", lambda con, universe, **_: rets)
    monkeypatch.setattr(episodes, "WalkForwardConfig",
                        lambda **k: evaluate.WalkForwardConfig(**{**CFG.__dict__, **k}))
    path = tmp_path / "t.duckdb"
    episodes.main(["--db", str(path), "--min-train", "300", "--step", "60",
                   "--window", "40", "--delays", "3", "--test-start", "2017-06-01"])
    out = capsys.readouterr().out
    assert out.startswith("EXPLORATORY") and "only 4 episodes" in out and "median_lead_days" in out
    con = db.connect(path)
    try:
        row = db.fetch_one(con, "SELECT kind, status FROM runs")
    finally:
        con.close()
    assert row == ("episode_speed", "ok")


def test_idea_is_declared_in_holdout_log():
    row = holdout.logged_ideas()[episodes.IDEA_ID]
    assert "15 trading days" in row["rules"] and "2025-12-31" in row["rules"]
    assert "EXPLORATORY" in row["rules"]
    assert not row["holdout look date"] and not row["result"]
