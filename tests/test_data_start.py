"""Rows before DATA_START_DATE (from the extended-history download) must not change default results."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from regime_net import app, db, evaluate, ingest

SYMBOLS = ("SPY", "QQQ", "TLT", "GLD")


def _write_db(path, returns):
    prices = np.exp(returns.cumsum()) * 100
    long = prices.reset_index().melt(id_vars="ts", var_name="symbol", value_name="adj_close")
    long = long.assign(open=long["adj_close"], high=long["adj_close"], low=long["adj_close"],
                       close=long["adj_close"], volume=1000, source="synthetic")
    con = db.connect(path)
    try:
        ingest.ingest_prices(con, long)
    finally:
        con.close()


def _two_dbs(tmp_path, synthetic_returns):
    """The same 2018+ prices, without and with a block of 2013-2014 rows."""
    returns = synthetic_returns(n=800, crash_at=500)
    old = synthetic_returns(n=300, crash_at=150, seed=7)
    old.index = pd.bdate_range(end="2014-12-31", periods=len(old), name="ts")
    plain, extra = tmp_path / "plain.duckdb", tmp_path / "extra.duckdb"
    _write_db(plain, returns)
    _write_db(extra, returns)
    # Prices before 2015 are independent of the later ones, so write them as their own block.
    _write_db(extra, old)
    return plain, extra


def test_evaluate_main_ignores_rows_before_data_start(tmp_path, synthetic_returns, monkeypatch, capsys):
    monkeypatch.setenv("REGIME_UNIVERSE", ",".join(SYMBOLS))
    monkeypatch.delenv("DATA_START_DATE", raising=False)
    monkeypatch.delenv("EVAL_START_DATE", raising=False)
    plain, extra = _two_dbs(tmp_path, synthetic_returns)
    out = []
    for path in (plain, extra):
        evaluate.main(["--db", str(path), "--min-train", "300"])
        out.append(capsys.readouterr().out)
    assert out[0] == out[1]

    # The old rows are really there and would change the result if loaded.
    monkeypatch.setenv("DATA_START_DATE", "2013-01-01")
    evaluate.main(["--db", str(extra), "--min-train", "300"])
    assert capsys.readouterr().out != out[0]


def test_app_analysis_ignores_rows_before_data_start(tmp_path, synthetic_returns):
    plain, extra = _two_dbs(tmp_path, synthetic_returns)
    cfg = evaluate.WalkForwardConfig(min_train=300)
    a, b = (app.load_analysis(str(p), 0.0, SYMBOLS, cfg) for p in (plain, extra))
    assert a["metrics"] == b["metrics"]
    assert_frame_equal(a["labels"], b["labels"])
    for name in a["preds"]:
        assert_frame_equal(a["preds"][name], b["preds"][name])
    assert_series_equal(a["close"], b["close"])
    older = app.load_analysis(str(extra), 1.0, SYMBOLS, cfg, data_start=date(2013, 1, 1))
    assert older["labels"].index[0].year == 2013
