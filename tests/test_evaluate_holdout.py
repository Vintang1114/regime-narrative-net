"""evaluate: the locked holdout cutoff (--end) and the fixed past-episode alert table."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, holdout, uncertainty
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


def test_holdout_log_is_public_and_no_idea_has_looked_yet():
    assert holdout.HOLDOUT_START == date(2026, 1, 1)
    assert holdout.HOLDOUT_LOG.name == "HOLDOUT_LOG.md" and holdout.HOLDOUT_LOG.exists()
    assert "one look per id, written here before it runs" in holdout.HOLDOUT_LOG.read_text()
    ideas = holdout.logged_ideas(holdout.HOLDOUT_LOG)
    assert all(not r["holdout look date"] and not r["result"] for r in ideas.values())


IDEAS = ("## Ideas\n\n| id | date written | rules | holdout look date | result |\n"
         "|----|----|----|----|----|\n| a | 2026-12-30 | r | | |\n"
         "| b | 2026-12-30 | r | 2027-01-02 | x |\n| c | 2026-12-30 | r | | |\n")
RULES = ("\n## Reading rule\n\n- `c`: not a per-idea line (wrong section)\n\n### Per idea\n\n"
         "- `a`: metric auc_gain; success if the range\n  is above 0.\n- `b`: metric x.\n"
         "<!--\n- `c`: commented out\n-->\n")


def test_check_holdout_accepts_logged_unused_id(tmp_path):
    log = tmp_path / "HOLDOUT_LOG.md"
    log.write_text(IDEAS + RULES)
    assert holdout.logged_idea_ids(log) == {"a", "b", "c"}
    notice = holdout.check_holdout(date(2026, 3, 1), "a", log)
    assert "metric auc_gain; success if the range is above 0." in notice
    assert "no re-looks" in notice and f"fewer than {holdout.MIN_ONSETS}" in notice
    with pytest.raises(ValueError, match="already had"):
        holdout.check_holdout(date(2026, 3, 1), "b", log)
    with pytest.raises(ValueError, match="needs --end"):
        holdout.check_holdout(date(2025, 12, 31), "a", log)
    assert holdout.check_holdout(date(2025, 12, 31), None, log) is None


def test_check_holdout_refuses_idea_without_reading_rule(tmp_path):
    log = tmp_path / "HOLDOUT_LOG.md"
    log.write_text(IDEAS + RULES)
    assert holdout.reading_rules(log) == {"a": "metric auc_gain; success if the range is above 0.",
                                          "b": "metric x."}
    with pytest.raises(ValueError, match="no reading rule"):
        holdout.check_holdout(date(2026, 3, 1), "c", log)
    log.write_text(IDEAS)
    with pytest.raises(ValueError, match="no reading rule"):
        holdout.check_holdout(date(2026, 3, 1), "a", log)


def test_every_logged_idea_has_a_reading_rule():
    text = holdout.HOLDOUT_LOG.read_text()
    assert "## Reading rule" in text and "### Per idea" in text
    rules = holdout.reading_rules()
    assert set(rules) == holdout.logged_idea_ids()
    assert {"vol_spike_persist3", "incremental-dmd-over-vol", "episode-speed"} <= set(rules)
    assert holdout.MIN_ONSETS == 5 and "fewer than 5 label onsets" in text


@pytest.mark.parametrize(("lo", "hi", "n", "want"), [
    (0.01, 0.2, 3, "inconclusive"),        # 3 onsets: below the floor whatever the range
    (0.01, 0.2, 5, "success"),
    (0.01, 0.2, None, "success"),
    (-0.1, 0.2, 9, "inconclusive"),
    (0.0, 0.2, 9, "inconclusive"),
    (-0.3, -0.1, None, "wrong direction"),
    (float("nan"), float("nan"), None, "inconclusive"),
])
def test_verdict_follows_reading_rule(lo, hi, n, want):
    assert holdout.verdict(lo, hi, n_onsets=n) == want


def test_cli_prints_reading_rule_before_look(no_db, capsys, monkeypatch, tmp_path):
    log = tmp_path / "HOLDOUT_LOG.md"
    log.write_text(IDEAS + RULES)
    monkeypatch.setattr(holdout, "HOLDOUT_LOG", log)
    monkeypatch.setitem(evaluate.LOOK_MODELS, "a", evaluate.PERSIST_MODEL)
    with pytest.raises(AssertionError, match="opened a database"):
        evaluate.main(["--db", str(no_db / "never.duckdb"), "--end", "2026-03-01", "--holdout-look", "a"])
    assert "success if the range is above 0." in capsys.readouterr().out


def _log(tmp_path, *rows):
    log = tmp_path / "HOLDOUT_LOG.md"
    table = "".join(f"| {i} | {written} | {rules} | {look} | |\n" for i, written, rules, look in rows)
    names = "".join(f"- `{row[0]}`: metric x.\n" for row in rows)
    log.write_text("## Ideas\n\n| id | date written | rules | holdout look date | result |\n"
                   f"|--|--|--|--|--|\n{table}\n## Reading rule\n\n### Per idea\n\n{names}")
    return log


def test_family_size_skips_exploratory_and_freezes_at_first_look(tmp_path):
    rows = [("a", "2026-12-30", "r", ""), ("b", "2026-12-30", "r", ""),
            ("e", "2026-12-30", "EXPLORATORY (x). r", "")]
    log = _log(tmp_path, *rows)
    assert holdout.family_size(log) == 2
    assert "K=2" in holdout.check_holdout(date(2026, 3, 1), "a", log)
    log = _log(tmp_path, ("a", "2026-12-30", "r", "2027-01-05"), *rows[1:],
               ("same-day", "2027-01-05", "r", ""), ("late", "2027-01-06", "r", ""))
    assert holdout.family_size(log) == 3
    assert "K=3" in holdout.check_holdout(date(2026, 3, 1), "b", log)
    assert "descriptive only" in holdout.check_holdout(date(2026, 3, 1), "late", log)
    assert "Exploratory" in holdout.check_holdout(date(2026, 3, 1), "e", log)


def test_public_log_family_size():
    ideas = holdout.logged_ideas()
    assert holdout.family_size() == len(ideas) - 1          # all but episode-speed
    assert "**Multiple looks.**" in holdout.HOLDOUT_LOG.read_text()


def test_corrected_level_widens_range_and_k1_is_unchanged():
    assert holdout.corrected_level(1) == 0.95
    with pytest.raises(ValueError, match="K must be"):
        holdout.corrected_level(0)
    values = np.random.default_rng(1).normal(size=300)
    idx = uncertainty.block_indices(values.size)

    def stat(rows):
        return float(values[rows].mean())

    lo, hi = uncertainty.interval(stat, idx)
    assert uncertainty.interval(stat, idx, holdout.corrected_level(1)) == (lo, hi)
    wide_lo, wide_hi = uncertainty.interval(stat, idx, holdout.corrected_level(3))
    assert wide_lo < lo and wide_hi > hi


def test_verdict_uses_corrected_range_and_descriptive():
    assert holdout.verdict(0.01, 0.2, corrected=(-0.01, 0.22)) == "inconclusive"
    assert holdout.verdict(0.05, 0.2, corrected=(0.01, 0.22)) == "success"
    assert holdout.verdict(0.05, 0.2, n_onsets=2, corrected=(0.01, 0.22)) == "inconclusive"
    assert holdout.verdict(0.05, 0.2, descriptive=True) == "descriptive"
