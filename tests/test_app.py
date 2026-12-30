from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from regime_net import app, db

APP = str(Path(app.__file__))


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "test.duckdb"))
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")
    monkeypatch.setenv("EVAL_START_DATE", "")
    return lambda: AppTest.from_file(APP, default_timeout=60).run()


def test_app_without_database(run_app):
    at = run_app()
    assert not at.exception and "make data" in at.info[0].value


def test_app_shows_status_and_models(run_app, synthetic_returns, tmp_path):
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    prices = prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1, source="synthetic")
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices)
    con.close()
    at = run_app()
    assert not at.exception and not at.warning
    assert at.metric[0].value in {"Calm", "Stress"}
    assert len(at.metric) == 2 + len(app.MODEL_NAMES)


def test_stress_spans_groups_consecutive_days():
    idx = pd.date_range(date(2024, 1, 1), periods=6)
    spans = app.stress_spans(pd.Series([False, True, True, False, True, False], index=idx))
    assert list(spans["start"]) == [idx[1], idx[4]] and list(spans["end"]) == [idx[2], idx[4]]
