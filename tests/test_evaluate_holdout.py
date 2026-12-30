"""evaluate: the locked holdout cutoff (--end) and the fixed past-episode alert table."""

import json
from datetime import date

import pandas as pd
import pytest

from regime_net import db, evaluate, holdout
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)


def _into_holdout(synthetic_returns):
    rets = synthetic_returns(n=1000, crash_at=600)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    assert rets.index[-1] >= pd.Timestamp(holdout.HOLDOUT_START)
    return rets


def test_default_end_excludes_holdout_and_is_logged(con, synthetic_returns, monkeypatch):
    seen = []
    real = evaluate.model_scores

    def spy(r, *a, **k):
        seen.append(r.index[-1])
        return real(r, *a, **k)

    monkeypatch.setattr(evaluate, "model_scores", spy)
    results = evaluate.run_evaluation(con, _into_holdout(synthetic_returns), CFG)
    assert seen == [pd.Timestamp("2025-12-31")]
    last = pd.Timestamp(holdout.DEFAULT_END)
    assert all(f["test_end"] <= last for r in results.values() for f in r["folds"])
    configs = [json.loads(c) for (c,) in con.execute("SELECT config_json FROM runs").fetchall()]
    assert len(configs) == len(evaluate.REPORTED)
    assert all(c["end"] == "2025-12-31" and c["holdout_look"] is None for c in configs)


def test_end_in_holdout_without_look_is_refused(con, synthetic_returns):
    with pytest.raises(ValueError, match="holdout-look"):
        evaluate.run_evaluation(con, _into_holdout(synthetic_returns), CFG, end=date(2026, 3, 1))
    assert db.fetch_one(con, "SELECT count(*) FROM runs") == (0,)


@pytest.fixture
def no_db(monkeypatch, tmp_path):
    """Settings without reading .env, a tmp_path DB path, and a db.connect that fails if called."""
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "never.duckdb"))

    def _connect(*_a, **_k):
        raise AssertionError("the CLI opened a database before refusing the holdout")

    monkeypatch.setattr(db, "connect", _connect)
    return tmp_path


@pytest.mark.parametrize("extra", [[], ["--holdout-look", "nonexistent"]])
def test_cli_refuses_holdout_end_before_touching_db(no_db, capsys, extra):
    db_path = no_db / "never.duckdb"
    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--db", str(db_path), "--end", "2026-03-01", *extra])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert ("holdout-look" in err) if not extra else ("'nonexistent' is not in" in err)
    assert list(no_db.iterdir()) == []


def test_episode_windows_are_fixed():
    assert evaluate.EPISODES == (
        ("2018-02-01", "2018-02-28"),
        ("2018-10-01", "2018-12-31"),
        ("2020-02-15", "2020-04-30"),
        ("2022-01-01", "2022-10-31"),
    )
    assert evaluate.EPISODE_LOOKBACK == 20


def test_planted_crash_shows_alert_row():
    idx = pd.bdate_range("2019-06-03", "2020-12-31")
    onsets = pd.Series(False, index=idx)
    onset = pd.Timestamp("2020-03-02")
    onsets[onset] = True
    alert = pd.Series(False, index=idx)
    alert[idx[idx.get_loc(onset) - 5]] = True          # 5 trading days before the onset
    alert[pd.Timestamp("2020-03-20")] = True
    preds = {"early": pd.DataFrame({"alert": alert}),
             "late": pd.DataFrame({"alert": alert.where(idx > onset, False)})}
    table = evaluate.episode_table(preds, onsets)
    row = table.loc["2020-02-15 to 2020-04-30"]
    assert row["onset"] == "2020-03-02"
    assert row["early warned"] == "yes" and row["early first alert"] == "2020-02-24"
    assert row["late warned"] == "no" and row["late first alert"] == "2020-03-20"
    for ep in ("2018-02-01 to 2018-02-28", "2018-10-01 to 2018-12-31", "2022-01-01 to 2022-10-31"):
        assert table.loc[ep, "onset"] == "not in test period"


def test_episode_before_test_start_is_not_tested(con, synthetic_returns):
    rets = synthetic_returns(n=800, crash_at=600)              # 2018-01-02 .. 2021-01
    cfg = evaluate.WalkForwardConfig(**{**CFG.__dict__, "test_start": date(2019, 6, 3)})
    results = evaluate.run_evaluation(con, rets, cfg)
    table = results["vol_spike_20d"]["episodes"]
    assert list(table.index) == [f"{a} to {b}" for a, b in evaluate.EPISODES]
    blank = ["-"] * 2 * len(evaluate.REPORTED)
    assert list(table.loc["2018-02-01 to 2018-02-28"]) == ["not in test period"] + blank
    assert table.loc["2020-02-15 to 2020-04-30", "onset"] != "not in test period"
    assert all(r["episodes"] is table for r in results.values())


def test_holdout_log_is_public_and_has_no_look_yet():
    assert holdout.HOLDOUT_START == date(2026, 1, 1)
    assert holdout.HOLDOUT_LOG.name == "HOLDOUT_LOG.md" and holdout.HOLDOUT_LOG.exists()
    assert "one look per id, written here before it runs" in holdout.HOLDOUT_LOG.read_text()
    ideas = holdout.logged_ideas(holdout.HOLDOUT_LOG)
    assert set(ideas) == {"vol_spike_persist3"}
    assert all(not row["holdout look date"] and not row["result"] for row in ideas.values())


def test_check_holdout_accepts_logged_unused_id(tmp_path):
    log = tmp_path / "HOLDOUT_LOG.md"
    log.write_text("## Ideas\n\n| id | date written | rules | holdout look date | result |\n"
                   "|----|----|----|----|----|\n| a | 2026-12-30 | r | | |\n"
                   "| b | 2026-12-30 | r | 2027-01-02 | x |\n")
    assert holdout.logged_idea_ids(log) == {"a", "b"}
    holdout.check_holdout(date(2026, 3, 1), "a", log)
    with pytest.raises(ValueError, match="already had"):
        holdout.check_holdout(date(2026, 3, 1), "b", log)
    with pytest.raises(ValueError, match="needs --end"):
        holdout.check_holdout(date(2025, 12, 31), "a", log)
