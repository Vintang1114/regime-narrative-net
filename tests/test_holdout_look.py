"""Every holdout-look path reads its look with the corrected (1 - 0.05 / K) range."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from regime_net import (
    boosting,
    crossasset,
    db,
    episodes,
    evaluate,
    extended,
    holdout,
    incremental,
    markets,
    uncertainty,
)
from regime_net.config import Settings

CFG = evaluate.WalkForwardConfig(min_train=300, step=60, dmd_window=40, dmd_delays=3,
                                 score_lookback=120, score_min_periods=40)
LOOK_ID = "vol_spike_persist3"
END = date(2026, 3, 1)
# Modules with a holdout id but no look path of their own.
NO_LOOK = (incremental, boosting, crossasset, markets, extended)


@pytest.fixture
def fake_log(monkeypatch, tmp_path):
    """A holdout log with three unused, non-exploratory ids for every real one under test."""
    ids = [LOOK_ID, *(m.IDEA_ID for m in NO_LOOK)]
    log = tmp_path / "HOLDOUT_LOG.md"
    rows = "".join(f"| {i} | 2026-12-30 | r | | |\n" for i in ids)
    rules = "".join(f"- `{i}`: metric x.\n" for i in ids)
    starts = "".join(f"- `{i}`: 2015-01-01\n" for i in ids)
    log.write_text("## Ideas\n\n| id | date written | rules | holdout look date | result |\n"
                   f"|--|--|--|--|--|\n{rows}\n## Reading rule\n\n### Per idea\n\n{rules}"
                   f"\n## Data start\n\n{starts}")
    monkeypatch.setattr(holdout, "HOLDOUT_LOG", log)
    return log


def _returns(synthetic_returns):
    rets = synthetic_returns(n=1100, crash_at=960)
    rets.index = pd.bdate_range("2022-06-01", periods=len(rets), name="ts")   # runs into 2026
    return rets


def _preds(end="2026-12-31"):
    idx = pd.bdate_range("2025-06-02", end)
    rng = np.random.default_rng(3)
    y = (np.arange(len(idx)) // 25 % 3 == 0).astype(float)

    def frame(noise):
        score = y + rng.normal(scale=noise, size=len(idx))
        return pd.DataFrame({"score": score, "y": y, "alert": score > 0.5}, index=idx)

    return frame(1.0), frame(2.0), pd.Series(False, index=idx)


def test_corrected_range_is_wider_and_uses_holdout_days_only(fake_log):
    preds, base, onsets = _preds()
    look = evaluate.look_result(preds, base, onsets, 20, LOOK_ID)
    assert look["k"] == 6 and look["level"] == holdout.corrected_level(6)
    assert look["corrected_lo"] < look["auc_gain_lo"] < look["auc_gain_hi"] < look["corrected_hi"]
    cut = pd.Timestamp(holdout.HOLDOUT_START)
    assert look["n_days"] == int((preds.index >= cut).sum())
    early = preds.assign(score=preds["score"].where(preds.index >= cut, -99.0))
    assert evaluate.look_result(early, base, onsets, 20, LOOK_ID)["auc_gain"] == look["auc_gain"]


def test_verdict_uses_the_corrected_range_from_the_same_resamples(fake_log, monkeypatch):
    seen = []

    def fake(y, score, base, level=0.95, **kw):
        seen.append((kw, len(y)))
        return (0.01, 0.2) if level == 0.95 else (-0.01, 0.22)

    def no_dev_range(*_a, **_k):
        raise AssertionError("a holdout look must use uncertainty.holdout_interval")

    monkeypatch.setattr(uncertainty, "holdout_interval", fake)
    monkeypatch.setattr(uncertainty, "interval", no_dev_range)
    look = evaluate.look_result(*_preds(), 20, LOOK_ID)
    assert len(seen) == 2 and seen[0] == seen[1]           # same default resamples for both levels
    assert look["verdict"] == "inconclusive"               # the 95% range alone would be a success
    text = evaluate.format_look(look)
    assert "95% range [0.010, 0.200]" in text and "[-0.010, 0.220]  (decides)" in text


def test_evaluate_look_computes_logs_and_passes_the_corrected_range(
        con, synthetic_returns, fake_log, monkeypatch):
    calls = []
    real = holdout.verdict

    def spy(*a, **k):
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(holdout, "verdict", spy)
    results = evaluate.run_evaluation(con, _returns(synthetic_returns), CFG, end=END, holdout_look=LOOK_ID)
    look = results[evaluate.PERSIST_MODEL]["look"]
    np.testing.assert_equal(calls[0]["corrected"], (look["corrected_lo"], look["corrected_hi"]))
    assert look["k"] == 6 and look["n_days"] > 0
    logged = [m for (m,) in con.execute("SELECT metrics_json FROM runs").fetchall() if '"look"' in m]
    assert len(logged) == 1


def _fake_range(monkeypatch, ranged, corrected):
    monkeypatch.setattr(uncertainty, "holdout_interval",
                        lambda y, score, base, level=0.95, **kw: ranged if level == 0.95 else corrected)


def test_short_holdout_look_is_inconclusive_even_when_its_range_excludes_zero(fake_log, monkeypatch):
    """The coverage action declared in advance: under 500 holdout days a range claim is inconclusive."""
    _fake_range(monkeypatch, (0.05, 0.2), (0.03, 0.22))           # would be a success on the range
    look = evaluate.look_result(*_preds(), 20, LOOK_ID)
    assert 240 <= look["n_days"] < evaluate.MIN_HOLDOUT_DAYS_FOR_RANGE == 500
    assert look["verdict"] == "inconclusive"
    assert (look["corrected_lo"], look["corrected_hi"]) == (0.03, 0.22)   # still reported
    assert look["method"] == uncertainty.HOLDOUT_METHOD
    text = evaluate.format_look(look)
    assert "[0.030, 0.220]  (decides)" in text and uncertainty.HOLDOUT_METHOD in text
    assert "inconclusive under 500 days" in text and "weak evidence" not in text
    _fake_range(monkeypatch, (-0.2, -0.05), (-0.22, -0.03))       # nor a wrong direction
    assert evaluate.look_result(*_preds(), 20, LOOK_ID)["verdict"] == "inconclusive"


@pytest.mark.parametrize("ranged, corrected, want", [
    ((0.05, 0.2), (0.03, 0.22), "success"),
    ((-0.2, -0.05), (-0.22, -0.03), "wrong direction"),
    ((0.01, 0.2), (-0.01, 0.22), "inconclusive"),
])
def test_long_holdout_look_follows_the_normal_rule(fake_log, monkeypatch, ranged, corrected, want):
    _fake_range(monkeypatch, ranged, corrected)
    look = evaluate.look_result(*_preds(end="2028-03-31"), 20, LOOK_ID)
    assert look["n_days"] >= evaluate.MIN_HOLDOUT_DAYS_FOR_RANGE
    assert look["range_claim"] == "scored" and look["verdict"] == want


@pytest.fixture
def no_db(monkeypatch, tmp_path):
    real = Settings.from_env
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **_k: real(load_dotenv_file=False)))
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "never.duckdb"))

    def _connect(*_a, **_k):
        raise AssertionError("opened a database before refusing the holdout")

    monkeypatch.setattr(db, "connect", _connect)
    return str(tmp_path / "never.duckdb")


def _run(module, con, rets):
    if module is extended:
        return extended.run_extended(con, rets, CFG, end=END)
    if module is markets:
        return markets.run_market(rets, "SPY", CFG, end=END)
    runner = getattr(module, f"run_{module.__name__.rsplit('.', 1)[1]}")
    return runner(rets, CFG, end=END)


@pytest.mark.parametrize("module", NO_LOOK, ids=lambda m: m.__name__)
def test_no_path_looks_at_an_id_without_the_correction(
        module, con, synthetic_returns, fake_log, no_db, capsys):
    rets = _returns(synthetic_returns)
    with pytest.raises(ValueError, match="holdout|2025-12-31"):   # its own runner stops at DEFAULT_END
        _run(module, con, rets)
    with pytest.raises(SystemExit) as exc:                        # and its CLI has no look flag
        module.main(["--db", no_db, "--holdout-look", module.IDEA_ID])
    assert exc.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    with pytest.raises(ValueError, match="stays unused"):         # nor can evaluate spend its look
        evaluate.run_evaluation(con, rets, CFG, end=END, holdout_look=module.IDEA_ID)
    with pytest.raises(SystemExit):
        evaluate.main(["--db", no_db, "--end", str(END), "--holdout-look", module.IDEA_ID])
    assert "stays unused" in capsys.readouterr().err
    assert db.fetch_one(con, "SELECT count(*) FROM runs") == (0,)


def test_every_public_idea_is_covered():
    covered = {*evaluate.LOOK_MODELS, episodes.IDEA_ID, *(m.IDEA_ID for m in NO_LOOK)}
    assert holdout.logged_idea_ids() <= covered
