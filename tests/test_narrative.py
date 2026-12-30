"""The news signal and planned looks, on made-up data only."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from regime_net import db, gdelt, volatility
from regime_net import narrative as nar
from regime_net.test_plan import PLAN


def _headlines(*rows):
    return pd.DataFrame([{"available_at": pd.Timestamp(t), "value": v} for t, v in rows])


def test_signal_hand_example():
    # Thu 2, Fri 3, Mon 6, Tue 7 and Wed 8 January 2025, after Tue 31 December 2024
    days = pd.DatetimeIndex(["2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07",
                             "2025-01-08"])
    heads = _headlines(
        ("2024-12-31 21:00", 9.0),         # still 31 December, before the test starts
        ("2025-01-01 12:15", 0.2), ("2025-01-02 21:00", 0.4),     # both 2 January: mean 0.3
        ("2025-01-02 21:01", 0.5),         # one minute later, so 3 January
        ("2025-01-04 12:15", 0.1),         # Saturday counts toward Monday
        ("2025-01-08 21:01", 7.0),         # after the last known trading day
    )
    s = nar.news_signal(heads, days, replace(PLAN, smoothing_days=2))
    assert s.to_dict() == pytest.approx({
        days[1]: 0.3, days[2]: 0.4, days[3]: 0.3, days[4]: 0.1})   # Tue has no news; Wed has none in 2 days


def test_later_headlines_never_change_earlier_signal():
    days = pd.bdate_range("2025-01-02", periods=30)
    rng = np.random.default_rng(0)
    heads = pd.DataFrame({"available_at": days + pd.Timedelta(hours=12), "value": rng.normal(size=30)})
    changed = heads.assign(value=heads["value"].where(heads.index < 15, 99.0))
    a, b = (nar.news_signal(h, days) for h in (heads, changed))
    pd.testing.assert_series_equal(a.iloc[:15], b.iloc[:15])
    assert not a.iloc[15:].equals(b.iloc[15:])


@pytest.fixture
def world(tmp_path, synthetic_returns, monkeypatch):
    """A made-up market and one headline a day whose tone follows the baseline's errors by ``strength``."""
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")
    path = tmp_path / "t.duckdb"
    rets = synthetic_returns(n=1100, crash_at=900)
    plan = replace(PLAN, test_start=str(rets.index[700].date()), looks=(120, 300))

    def build(strength=1.0, unscored_from=None, noise=0.3):
        levels = 100 * np.exp(rets.cumsum())
        prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
        con = db.connect(path)
        db.upsert_prices(con, prices.assign(open=1., high=1., low=1., close=1., volume=1, source="made-up"))
        ref = db.load_log_returns(con)["SPY"]
        err = volatility.future_log_variance(ref, 20) - volatility.har_forecast(ref, volatility.VolConfig())
        err = ((err - err.mean()) / err.std()).fillna(0)
        rng = np.random.default_rng(3)
        days = ref.index[ref.index >= plan.test_start]
        value = np.clip(0.2 * (strength * err.reindex(days) + noise * rng.normal(size=len(days))), -1, 1)
        ts = days + pd.Timedelta(hours=12)
        db.insert_news(con, pd.DataFrame({
            "article_id": [f"a{i}" for i in range(len(days))], "source": "gdelt", "title": "made-up",
            "published_at": ts, "ingested_at": ts}))
        for i, (t, v) in enumerate(zip(ts, value, strict=True)):
            if unscored_from is None or i < unscored_from:
                con.execute("INSERT INTO sentiment_signals "
                            "VALUES (?, '__MARKET__', ?, ?, ?, 1, 1, '', NULL, ?, ?)",
                            [f"a{i}", plan.model, plan.prompt_version, -float(v), t, t])
        times = gdelt.batch_times(days[0].date(), days[-1].to_pydatetime() + pd.Timedelta(days=2))
        batches = pd.DataFrame({"t": times})     # noqa: F841 - read by DuckDB below
        con.execute("INSERT INTO news_batches SELECT 'gdelt', t, 'ok', NULL, 1, 1, 'v', t FROM batches")
        con.close()
        return path, plan

    return build


def _load(path, plan):
    return nar.load_data(path, ("SPY", "QQQ", "TLT", "GLD"), plan)


def test_real_signal_wins_and_uses_only_the_planned_days(world):
    path, plan = world()
    r = nar.run_look(_load(path, plan), 1, plan)
    assert r["verdict"] == "news helps" and r["corr_lo"] > 0 and r["n_days"] == 120
    assert str(r["first_day"].date()) == plan.test_start
    assert r["secondary_forecast"] == {} or r["secondary_forecast"]["n_days"] < 120


def test_opposite_signal_is_not_a_win(world):
    path, plan = world(strength=-1.0)
    assert nar.run_look(_load(path, plan), 2, plan)["verdict"] == "news points the wrong way"


def test_noise_is_inconclusive(world):
    path, plan = world(strength=0.0)
    data = _load(path, plan)
    assert nar.run_look(data, 1, plan)["verdict"].startswith("no conclusion yet")
    assert nar.run_look(data, 2, plan)["verdict"] == "inconclusive"


def test_look_refuses_until_its_headlines_are_scored(world):
    path, plan = world(unscored_from=130)
    data = _load(path, plan)
    assert nar.readiness(data, 1, plan)["ready"]
    late = nar.readiness(data, 2, plan)
    assert not late["ready"] and late["waiting"] == 170
    with pytest.raises(nar.NotReadyError, match="170 headlines to be scored"):
        nar.run_look(data, 2, plan)


def test_failed_headline_does_not_block_and_is_counted(world):
    path, plan = world(unscored_from=119)
    con = db.connect(path)
    con.execute("INSERT INTO llm_failures VALUES ('k', ?, ?, 'a119', 1, 'bad', 'v', 1, 1, now()::TIMESTAMP)",
                [plan.model, plan.prompt_version])
    con.close()
    r = nar.run_look(_load(path, plan), 1, plan)
    assert (r["headlines_scored"], r["headlines_left_out"]) == (119, 1)


def test_missing_news_file_or_too_few_days_blocks_a_look(world):
    path, plan = world()
    con = db.connect(path)
    con.execute("DELETE FROM news_batches WHERE batch_ts = (SELECT min(batch_ts) FROM news_batches)")
    con.close()
    data = _load(path, plan)
    assert nar.readiness(data, 1, plan)["news_files_missing"] == 1
    with pytest.raises(nar.NotReadyError, match="more test days"):
        nar.run_look(data, 2, replace(plan, looks=(120, 5000)))


def test_command_shows_progress_only_then_records_a_look_once(world, capsys):
    path, plan = world()
    nar.main(["--db", str(path)], plan)
    shown = capsys.readouterr().out
    assert "ready" in shown and "orrelation" not in shown
    nar.main(["--db", str(path), "--look", "1"], plan)
    first = capsys.readouterr().out
    assert "NEWS HELPS" in first
    nar.main(["--db", str(path), "--look", "1"], plan)
    again = capsys.readouterr().out
    assert again.startswith("Recorded") and again.endswith(first)
    con = db.connect(path)
    assert con.execute("SELECT count(*) FROM runs WHERE kind = ?", [nar.RUN_KIND]).fetchone() == (1,)
    con.close()
