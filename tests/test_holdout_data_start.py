"""Each holdout id has a fixed data start that neither DATA_START_DATE nor the DB contents can move."""

from __future__ import annotations

import json
from datetime import date

import pytest

from regime_net import db, evaluate, holdout
from tests.test_data_start import SYMBOLS, _write_db

IDEA = "vol_spike_persist3"
LOG = f"""## Ideas
| id | date written | rules | holdout look date | result |
|----|----|----|----|----|
| {IDEA} | 2026-12-30 | rules | | |
## Reading rule
### Per idea
- `{IDEA}`: rule
## Data start
- `{IDEA}`: 2015-01-01
"""


def test_every_logged_id_has_its_start():
    for idea in holdout.logged_ideas():
        expected = date(2005, 1, 1) if idea == "extended-history" else date(2015, 1, 1)
        assert holdout.data_start_for(idea) == expected


def test_missing_start_is_refused(tmp_path):
    log = tmp_path / "log.md"
    log.write_text(LOG.split("## Data start")[0])
    with pytest.raises(ValueError, match="data start"):
        holdout.data_start_for(IDEA, log)


def _returns(synthetic_returns, first):
    returns = synthetic_returns(n=800, crash_at=500)
    returns.index = returns.index + (date.fromisoformat(first) - returns.index[0].date())
    return returns


@pytest.mark.parametrize("first", ["2016-03-01", None])
def test_db_without_history_back_to_the_start_is_refused(tmp_path, synthetic_returns, first):
    path = tmp_path / "x.duckdb"
    if first:
        _write_db(path, _returns(synthetic_returns, first))
    log = tmp_path / "log.md"
    log.write_text(LOG)
    con = db.connect(path)
    try:
        with pytest.raises(ValueError, match="needs SPY prices"):
            holdout.look_start(con, IDEA, log)
    finally:
        con.close()


def test_env_var_does_not_move_a_look(tmp_path, synthetic_returns, monkeypatch):
    # Stops at the loader: no model is run and no look is computed.
    path = tmp_path / "x.duckdb"
    _write_db(path, _returns(synthetic_returns, "2014-06-02"))
    log = tmp_path / "log.md"
    log.write_text(LOG)
    monkeypatch.setattr(holdout, "HOLDOUT_LOG", log)
    monkeypatch.setattr(evaluate, "check_holdout", lambda *a: None)
    monkeypatch.setenv("REGIME_UNIVERSE", ",".join(SYMBOLS))
    monkeypatch.setenv("DATA_START_DATE", "2017-01-01")
    starts = []

    class Loaded(Exception):
        pass

    def load(con, symbols, start=None, end=None):
        starts.append(start)
        raise Loaded

    monkeypatch.setattr(db, "load_log_returns", load)
    with pytest.raises(Loaded):
        evaluate.main(["--db", str(path), "--end", "2026-06-30", "--holdout-look", IDEA])
    assert starts == [date(2015, 1, 1)]


def test_run_logs_first_data_date(tmp_path, synthetic_returns):
    returns = synthetic_returns(n=800, crash_at=500)
    con = db.connect(tmp_path / "x.duckdb")
    try:
        evaluate.run_evaluation(con, returns, evaluate.WalkForwardConfig(min_train=300))
        rows = con.execute("SELECT config_json FROM runs").fetchall()
    finally:
        con.close()
    assert rows
    assert {json.loads(r[0])["first_data_date"] for r in rows} == {returns.index[0].date().isoformat()}
