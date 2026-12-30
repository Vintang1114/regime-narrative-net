import inspect
import json
import re
import types
from dataclasses import replace
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from regime_net import (
    app,
    db,
    evaluate,
    freshness,
    gdelt,
    incremental,
    labels,
    launchagent,
    narrative,
    volatility,
)
from regime_net.holdout import DEFAULT_END
from regime_net.test_plan import PLAN

APP = str(Path(app.__file__))
COUNT_LABELS = ["Collected", "Scored", "Failed", "Waiting"]
SCORE_COLUMNS = ("value", "sentiment", "regime_relevance", "confidence", "critique", "metrics_json",
                 "response_json", "news_signal")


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
    runs_tab = at.tabs[app.TABS.index("Runs & data")]
    assert not at.exception and len(at.warning) == len(runs_tab.warning)   # old synthetic prices
    overview = at.tabs[app.TABS.index("Overview")]
    assert overview.metric[0].value in {"Calm", "Stress"}
    assert len(overview.metric) == 3 + len(app.MODEL_NAMES)


def test_stress_spans_groups_consecutive_days():
    idx = pd.date_range(date(2024, 1, 1), periods=6)
    spans = app.stress_spans(pd.Series([False, True, True, False, True, False], index=idx))
    assert list(spans["start"]) == [idx[1], idx[4]] and list(spans["end"]) == [idx[2], idx[4]]


def test_app_tabs_status_cards_and_no_news_results(run_app, synthetic_returns, tmp_path):
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    prices = prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1, source="synthetic")
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices)
    con.close()
    at = run_app()
    assert not at.exception
    assert [t.label for t in at.tabs] == app.TABS
    overview = at.tabs[app.TABS.index("Overview")]
    labels = [m.label for m in overview.metric]
    assert labels[:3] == ["Market state (SPY)", "Drop from 1-year high", "21-day volatility"]
    assert labels[3:] == list(app.MODEL_NAMES.values())
    assert all(m.value in {"Alert", "No alert"} for m in overview.metric[3:])
    news = at.tabs[app.TABS.index("News test")]
    assert "no news scores or results are shown" in news.markdown[0].value
    assert not news.dataframe
    assert [m.label for m in news.metric] == COUNT_LABELS


def test_every_model_has_help_text():
    assert app.MODEL_HELP.keys() == app.MODEL_NAMES.keys()


def _news_db(tmp_path, synthetic_returns, scored=250, failed=10, all_files=False, recorded=False):
    """Made-up prices and 300 fake headlines, one a day: the first ``scored`` are scored, the next
    ``failed`` failed and the rest wait. ``all_files`` marks every news file as downloaded."""
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1,
                                        source="synthetic"))
    rets = db.load_log_returns(con)
    days = rets.index[rets.index >= "2020-06-01"][:300]
    plan = replace(PLAN, test_start=str(days[0].date()), looks=(100, 400))
    ts = days + pd.Timedelta(hours=12)
    db.insert_news(con, pd.DataFrame({"article_id": [f"a{i}" for i in range(len(days))], "source": "gdelt",
                                      "title": "fake headline", "published_at": ts, "ingested_at": ts}))
    for i, t in enumerate(ts[:scored]):
        con.execute("INSERT INTO sentiment_signals "
                    "VALUES (?, '__MARKET__', ?, ?, -0.5, 1, 1, '', NULL, ?, ?)",
                    [f"a{i}", plan.model, plan.prompt_version, t, t])
    for i in range(scored, scored + failed):
        con.execute("INSERT INTO llm_failures VALUES (?, ?, ?, ?, 1, 'bad', NULL, NULL, NULL, now())",
                    [f"k{i}", plan.model, plan.prompt_version, f"a{i}"])
    if all_files:
        times = gdelt.batch_times(days[0].date(), rets.index[-1].to_pydatetime() + pd.Timedelta(days=1))
        batches = pd.DataFrame({"t": times})     # noqa: F841 - read by DuckDB below
        con.execute("INSERT INTO news_batches SELECT 'gdelt', t, 'ok', NULL, 1, 1, 'v', t FROM batches")
    if recorded:
        con.execute("INSERT INTO runs "
                    "VALUES ('r1', ?, 'ok', '2021-03-01', '2021-03-02', 'abc', ?, NULL, NULL, ?)",
                    [narrative.RUN_KIND, json.dumps({"look": 1, "plan_fingerprint": plan.fingerprint()}),
                     json.dumps({"verdict": "SECRET-VERDICT", "corr": 0.123456})])
    con.close()
    return plan


def _news_tab(run_app, monkeypatch, plan):
    monkeypatch.setattr("regime_net.test_plan.PLAN", plan)
    at = run_app()
    assert not at.exception
    news = at.tabs[app.TABS.index("News test")]
    return at, news, " ".join(e.value for e in [*news.caption, *news.markdown])


def test_news_progress_code_never_reads_a_score():
    sql = [app.NEWS_COUNTS_SQL, app.NEWS_STATE_SQL, app.LOOK_RECORDED_SQL]
    code = [inspect.getsource(app.load_news_progress), inspect.getsource(app.show_news_progress)]
    for src in sql + code:
        for col in SCORE_COLUMNS:
            assert not re.search(rf"\b{col}\b", src, re.IGNORECASE), col
        if src in sql:                   # count(*) is fine; "SELECT *" or ", *" is not
            assert not re.search(r"(SELECT|,)\s*(\w+\.)?\*(?!\))", src, re.IGNORECASE), "wildcard"
        else:                            # all SQL must live in the constants checked above
            assert not re.search(r"\b(SELECT|FROM)\b", src), "SQL outside the checked constants"
        assert "s.narrative" not in src and "SELECT narrative" not in src
        assert "load_data" not in src and "stored_look" not in src and "run_look" not in src


def test_news_tab_shows_counts_and_progress(run_app, synthetic_returns, tmp_path, monkeypatch):
    plan = _news_db(tmp_path, synthetic_returns, recorded=True)
    at, news, texts = _news_tab(run_app, monkeypatch, plan)
    assert {m.label: m.value for m in news.metric} == {
        "Collected": "300", "Scored": "250", "Failed": "10", "Waiting": "40"}
    bars = news.get("progress")
    assert len(bars) == 2
    assert "Look 1: 100 of 100" in bars[0].proto.text and "of 400" in bars[1].proto.text
    assert "Look 1 has been recorded on 02 March 2021" in texts and "LOOK=1" in texts
    page = str(at._tree)
    assert "SECRET-VERDICT" not in page and "0.123" not in page and not news.dataframe and not news.table


def test_full_bar_is_not_ready_while_news_files_are_missing(run_app, synthetic_returns, tmp_path,
                                                            monkeypatch):
    plan = _news_db(tmp_path, synthetic_returns, scored=300, failed=0)
    _, news, texts = _news_tab(run_app, monkeypatch, plan)
    assert "Look 1: 100 of 100" in news.get("progress")[0].proto.text
    assert "Ready to run" not in texts and "news files" in texts


def test_full_bar_is_ready_when_everything_is_in(run_app, synthetic_returns, tmp_path, monkeypatch):
    plan = _news_db(tmp_path, synthetic_returns, scored=300, failed=0, all_files=True)
    _, news, texts = _news_tab(run_app, monkeypatch, plan)
    assert "Ready to run with `make news-test LOOK=1`" in texts


@pytest.mark.parametrize("kw", [{}, {"scored": 300, "failed": 0, "all_files": True},
                                {"scored": 0, "failed": 0}])
def test_news_readiness_matches_the_plan(synthetic_returns, tmp_path, kw):
    plan = _news_db(tmp_path, synthetic_returns, **kw)
    path, universe = str(tmp_path / "test.duckdb"), ("SPY", "QQQ", "TLT", "GLD")
    progress = app.load_news_progress.__wrapped__(path, 0.0, universe, plan)
    data = narrative.load_data(path, universe, plan)
    keys = ["days_known", "ready", "scored", "failed", "waiting", "news_files_missing", "through"]
    for lk, look in zip(progress["looks"], (1, 2), strict=True):
        expected = narrative.readiness(data, look, plan)
        assert {k: lk[k] for k in keys} == {k: expected[k] for k in keys}
        assert lk["recorded"] is None


def _seeded_app(run_app, synthetic_returns, tmp_path):
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    prices = prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1, source="synthetic")
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices)
    con.close()
    at = run_app()
    assert not at.exception
    return at


def test_warning_models_tab_cards_and_expanders(run_app, synthetic_returns, tmp_path):
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    tab = at.tabs[app.TABS.index("Warning models")]
    assert "Which model warns best?" in [s.value for s in tab.subheader]
    assert [m.label for m in tab.metric] == list(app.MODEL_NAMES.values())
    verdicts = [c.value for c in tab.caption if c.value.startswith(("✅", "⚠️", "➖"))]
    assert len(verdicts) == 3
    assert len(tab.expander) == 3
    assert any("0.5 = coin flip" in c.value for c in tab.caption)
    assert any("tuning on the test period" in c.value for c in at.sidebar.caption)


def test_auc_verdict_strings():
    assert app.auc_verdict({"auc": 0.6, "auc_lo": 0.55, "auc_hi": 0.7}).startswith("✅")
    assert app.auc_verdict({"auc": 0.6, "auc_lo": 0.3, "auc_hi": 0.45}).startswith("⚠️")
    assert app.auc_verdict({"auc": 0.6, "auc_lo": 0.4, "auc_hi": 0.6}).startswith("➖")
    assert app.auc_verdict(None) == "Not enough data to score."


def test_volatility_tab_verdicts_and_qlike(run_app, synthetic_returns, tmp_path):
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    tab = at.tabs[app.TABS.index("Volatility")]
    table = tab.dataframe[0].value
    valid = {"Baseline", "✅ Better", "⚠️ Worse", "➖ No clear difference"}
    assert "Verdict" in table and set(table["Verdict"]) <= valid
    assert any("QLIKE" in c.value for c in tab.caption)


def test_volatility_verdict_range_spanning_zero():
    m = {"qlike": 1.0, "gain_pct": 1.0, "gain_pct_lo": -2.0, "gain_pct_hi": 3.0}
    base = {"qlike": 1.0, "gain_pct": 0.0, "gain_pct_lo": 0.0, "gain_pct_hi": 0.0}
    table = app.volatility_table({"vol_har": base, "vol_har+hankel_dmd_shift": m})
    assert list(table["Verdict"]) == ["Baseline", "➖ No clear difference"]
    assert app.gain_verdict("x", {**m, "gain_pct_lo": 0.5}) == "✅ Better"
    assert app.gain_verdict("x", {**m, "gain_pct_hi": -0.5}) == "⚠️ Worse"


def test_volatility_empty_states():
    def script():
        from regime_net import app
        app.show_volatility({})

    at = AppTest.from_function(script).run()
    assert not at.exception and "Not enough price history" in at.info[0].value

    def only_baseline():
        from regime_net import app
        app.show_volatility({"vol_har": {"qlike": 1.0, "gain_pct": 0.0, "gain_pct_lo": 0.0,
                                         "gain_pct_hi": 0.0, "n_days": 100, "n_separate_windows": 5}})

    at = AppTest.from_function(only_baseline).run()
    assert not at.exception and at.info[0].value == "No DMD forecasts to compare yet."


def test_auc_verdict_nan_missing_range_and_exact_half():
    nan = float("nan")
    assert app.auc_verdict({"auc": nan, "auc_lo": nan, "auc_hi": nan}) == "Not enough data to score."
    assert app.auc_verdict({"auc": 0.6}) == "Not enough data to score."
    assert app.auc_verdict({"auc": 0.5, "auc_lo": 0.5, "auc_hi": 0.5}).startswith("➖")


def _runs_db(tmp_path, synthetic_returns, with_runs=True):
    levels = 100 * np.exp(synthetic_returns(n=1000, crash_at=850).cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    con = db.connect(tmp_path / "test.duckdb")
    db.upsert_prices(con, prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1,
                                        source="synthetic"))
    ts = pd.Timestamp("2021-05-03 12:00")
    db.insert_news(con, pd.DataFrame({"article_id": ["z1"], "source": "gdelt",
                                      "title": "ZEBRA-UNIQUE-HEADLINE", "published_at": [ts],
                                      "ingested_at": [ts]}))
    if with_runs:
        rows = [("r1", "walk_forward", "ok", "2021-03-01 09:30", "abcdef123456", '{"model": "dmd"}', None),
                ("r2", "baseline", "failed", "2021-03-02 09:30", "1234567890", "{}", None),
                ("r3", narrative.RUN_KIND, "ok", "2021-03-03 09:30", "fedcba987",
                 '{"model": "SECRET-LLM"}', '{"verdict": "SECRET-VERDICT", "corr": 0.123456}')]
        for r in rows:
            con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, NULL, ?, ?, NULL, '2020-01-02', ?)",
                        list(r))
    con.close()


def test_runs_tab_freshness_and_runs_table(run_app, synthetic_returns, tmp_path):
    _runs_db(tmp_path, synthetic_returns)
    at = run_app()
    assert not at.exception
    assert [t.label for t in at.tabs][-1] == "Runs & data"
    tab = at.tabs[app.TABS.index("Runs & data")]
    assert [m.label for m in tab.metric] == ["Last price date", "Last headline collected",
                                             "Last news download"]
    assert tab.metric[1].value == "03 May 2021" and tab.metric[2].value == "None yet"
    assert any("make data" in w.value for w in tab.warning)
    assert "1 of the last 20 runs failed." in tab.error[0].value
    runs = tab.dataframe[1].value
    assert list(runs.columns) == ["Started", "Kind", "Model", "Status", "Code version", "Test starts"]
    assert set(runs["Status"]) == {"✅ ok", "❌ failed"}
    assert "abcdef1" in set(runs["Code version"])
    news_row = runs[runs["Kind"] == narrative.RUN_KIND].iloc[0]
    assert pd.isna(news_row["Model"]) and pd.isna(news_row["Code version"])
    assert list(tab.dataframe[0].value.columns) == ["Kind", "Last successful run"]
    page = str(at._tree) + " ".join(str(d.value.to_dict()) for d in at.dataframe)
    for secret in ("ZEBRA-UNIQUE-HEADLINE", "SECRET-VERDICT", "SECRET-LLM", "0.123"):
        assert secret not in page


def test_runs_tab_without_runs(run_app, synthetic_returns, tmp_path):
    _runs_db(tmp_path, synthetic_returns, with_runs=False)
    at = run_app()
    tab = at.tabs[app.TABS.index("Runs & data")]
    assert not at.exception
    assert tab.info[0].value == "No runs logged yet. Run `make evaluate` to create one."


def test_runs_tab_current_prices():
    def script():
        from datetime import date

        import pandas as pd

        from regime_net import app
        fresh = {"last_price": pd.Timestamp("2024-01-05"), "last_headline": None, "n_headlines": 0,
                 "last_download": None, "last_ok": pd.DataFrame(), "failed_recent": 0}
        app.show_runs(fresh, pd.DataFrame(), today=date(2024, 1, 8))

    at = AppTest.from_function(script).run()
    assert not at.exception and "Prices are current." in at.success[0].value
    assert [m.value for m in at.metric] == ["05 Jan 2024", "None yet", "None yet"]


def test_freshness_sql_reads_no_news_content_or_scores():
    banned = ("title", "body", "url", "metrics_json", "sentiment_signals", r"llm_\w*", "columns",
              *SCORE_COLUMNS)
    for sql in app.FRESH_SQL:
        assert sql.strip().upper().startswith("SELECT"), "FROM-first SQL selects every column"
        assert "*" not in re.sub(r"count\(\*\)", "", sql, flags=re.IGNORECASE), "wildcard"
        for col in banned:
            assert not re.search(rf"\b{col}\b", sql, re.IGNORECASE), col
    for fn in (app.load_freshness, app.show_runs):     # all SQL must live in FRESH_SQL
        src = inspect.getsource(fn)
        assert "SELECT" not in src and "FROM " not in src, fn.__name__
    assert not re.search(r"execute\(\s*[a-z]*[\"']", inspect.getsource(app.load_analysis)), \
        "inline SQL in load_analysis"


def test_status_with_no_predictions_shows_no_data_yet():
    def script():
        import pandas as pd

        from regime_net import app
        idx = pd.date_range("2024-01-01", periods=3)
        lab = pd.DataFrame({"stress": False, "drawdown": -0.01, "realized_vol": 0.1}, index=idx)
        full = pd.DataFrame({"score": 0.5, "threshold": 1.0, "alert": False}, index=idx)
        app.show_status(lab, {"vol_spike_20d": full, "hankel_dmd_shift": full.iloc[:0]})

    at = AppTest.from_function(script).run()
    assert not at.exception
    assert [m.value for m in at.metric[3:]] == ["No alert", "No data yet"]


def test_stress_help_text_comes_from_frozen_spec(run_app, synthetic_returns, tmp_path):
    from regime_net.labels import FROZEN_SPEC as spec
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    overview = at.tabs[app.TABS.index("Overview")]
    text = " ".join([m.help or "" for m in overview.metric[:3]] + [c.value for c in overview.caption]
                    + [s.value for s in overview.subheader] + [m.value for m in overview.markdown])
    for value in (spec.reference_symbol, f"{-spec.drawdown_threshold:.0%}",
                  app.window_words(spec.drawdown_lookback),
                  f"{spec.vol_window}-day", f"{spec.vol_threshold:.0%}", f"{spec.onset_cooldown} calm days",
                  f"{spec.horizon} trading days", f"{spec.drawdown_threshold:.0%}"):
        assert value in text, value
    assert app.window_words(252) == "1-year" and app.window_words(21) == "21-day"
    assert app.stress_rule(replace(spec, vol_window=7, vol_threshold=0.45)) != app.stress_rule(spec)
    assert "7-day volatility is 45%" in app.stress_rule(replace(spec, vol_window=7, vol_threshold=0.45))


def test_dmd_window_waits_for_apply(run_app, synthetic_returns, tmp_path, monkeypatch):
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    seen = []
    real = app.evaluate.WalkForwardConfig
    monkeypatch.setattr(app.evaluate, "WalkForwardConfig", lambda **kw: seen.append(kw) or real(**kw))
    at.sidebar.slider[0].set_value(100).run()
    assert not at.exception and seen[-1]["dmd_window"] == 60
    at.sidebar.slider[0].set_value(100)
    at.sidebar.button[0].click().run()
    assert not at.exception and seen[-1]["dmd_window"] == 100
    assert at.sidebar.button[0].label == "Apply"
    assert any("tuning on the test period" in c.value for c in at.sidebar.caption)


@pytest.mark.parametrize("msg", ['IO Error: Could not set lock on file "x.duckdb": Conflicting lock is held '
                                 'in python (PID 123)',
                                 "File is already open in use by another process"])
def test_busy_database_shows_retry(run_app, synthetic_returns, tmp_path, monkeypatch, msg):
    _seeded_app(run_app, synthetic_returns, tmp_path)
    calls = []

    def locked(*args, **kwargs):
        calls.append(args)
        raise app.duckdb.IOException(msg)

    monkeypatch.setattr(db, "connect", locked)
    st.cache_data.clear()
    at = run_app()
    assert not at.exception and "busy" in at.warning[0].value
    assert [b.label for b in at.main.button] == ["Retry"]
    n = len(calls)
    at.main.button[0].click().run()
    assert not at.exception and len(calls) > n and "busy" in at.warning[0].value


def test_other_database_errors_are_unchanged(run_app, synthetic_returns, tmp_path, monkeypatch):
    _seeded_app(run_app, synthetic_returns, tmp_path)

    def broken(*args, **kwargs):
        raise app.duckdb.IOException("IO Error: Cannot open file: not a valid DuckDB database file")

    monkeypatch.setattr(db, "connect", broken)
    st.cache_data.clear()
    at = run_app()
    assert not at.exception and "in use" in at.warning[0].value and not at.main.button
    assert not app.db_is_busy(ValueError("lock"))


def test_without_plugin_only_research_tabs(monkeypatch):
    _patch_registry(monkeypatch, [])
    assert app.load_plugin() is None
    assert app.tab_labels(None) == app.RESEARCH_TABS


def _patch_registry(monkeypatch, eps):
    """Make the dashboard see ``eps`` as its registered plugins, also inside AppTest's fresh run."""
    import importlib.metadata as md
    real = md.entry_points
    def fake_entry_points(**kw):
        return eps if kw.get("group") == app.PLUGIN_GROUP else real(**kw)
    monkeypatch.setattr(md, "entry_points", fake_entry_points)
    monkeypatch.setattr(app, "_entry_points", lambda: list(eps))


def _fake_plugin(calls):
    mod = types.ModuleType("fake_plugin")
    mod.TAB_LABEL = "Plugin tab"

    def show(db_path):
        calls.append(db_path)
        st.markdown("FAKE-PLUGIN-TAB")

    mod.show = show
    return mod


def test_plugin_tab_goes_before_runs_tab(monkeypatch):
    fake = _fake_plugin([])
    _patch_registry(monkeypatch, [types.SimpleNamespace(name="fake", load=lambda: fake)])
    assert app.load_plugin() is fake
    assert app.tab_labels(fake) == ["Overview", "Warning models", "Research findings", "Volatility",
                                    "News test", "Health", "Plugin tab", "Runs & data"]


def test_plugin_tab_shown_in_app(run_app, synthetic_returns, tmp_path, monkeypatch):
    calls = []
    fake = _fake_plugin(calls)
    _patch_registry(monkeypatch, [types.SimpleNamespace(name="fake", load=lambda: fake)])
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    labels = [t.label for t in at.tabs]
    assert labels[-2:] == ["Plugin tab", "Runs & data"]
    assert [m.value for m in at.tabs[-2].markdown] == ["FAKE-PLUGIN-TAB"]
    assert calls == [Path(tmp_path / "test.duckdb")]


def test_app_without_plugin_has_no_extra_tab(run_app, synthetic_returns, tmp_path, monkeypatch):
    _patch_registry(monkeypatch, [])
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    assert [t.label for t in at.tabs] == app.RESEARCH_TABS


def _write_prices(path, rets):
    levels = 100 * np.exp(rets.cumsum())
    prices = levels.rename_axis(columns="symbol").stack().rename("adj_close").reset_index()
    con = db.connect(path)
    db.upsert_prices(con, prices.assign(open=1.0, high=1.0, low=1.0, close=1.0, volume=1,
                                        source="synthetic"))
    con.close()


def _history_frames(at):
    tab = at.tabs[app.TABS.index("Warning models")]
    heads = [s.value for s in tab.subheader]
    assert heads[-2:] == ["Past stress episodes", "By market condition (exploratory)"]
    return tab, tab.dataframe[-2].value, tab.dataframe[-1].value


def test_warning_tab_shows_past_episodes_and_conditions(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1000, crash_at=850)
    _write_prices(tmp_path / "test.duckdb", rets)
    tab, episodes, regimes = _history_frames(run_app())
    captions = [c.value for c in tab.caption]
    assert any("20 trading days before each fixed past episode" in c and "Out-of-sample only" in c
               and "2025-12-31" in c for c in captions)
    assert any(c.startswith("EXPLORATORY") and "2025-12-31" in c for c in captions)

    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    returns = db.load_log_returns(con)
    con.close()
    cfg = evaluate.WalkForwardConfig()
    lab = labels.build_labels(returns["SPY"])
    scores = evaluate.model_scores(returns, cfg, "SPY")
    preds = {m: evaluate.walk_forward(s, lab["target"], 20, cfg.min_train, cfg.step)[0]
             for m, s in scores.items()}
    expected = evaluate.episode_table(preds, lab["onset"])
    assert list(episodes.columns)[0] == "Onset"
    assert list(episodes.columns)[1:3] == ["Volatility spike: warned?", "Volatility spike: first alert"]
    pd.testing.assert_frame_equal(episodes, app.episode_view(expected), check_dtype=False)
    assert len(regimes) == 3 and regimes.index.name == "Market condition"


def test_history_tables_ignore_days_after_cut(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    assert rets.index[-1] > pd.Timestamp(DEFAULT_END)
    _write_prices(tmp_path / "test.duckdb", rets)
    _, episodes, regimes = _history_frames(run_app())

    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    rets = db.load_log_returns(con)      # as the app sees them: the first day has no return
    con.close()
    con = db.connect()
    evaluated = next(iter(evaluate.run_evaluation(con, rets).values()))
    con.close()
    pd.testing.assert_frame_equal(episodes, app.episode_view(evaluated["episodes"]), check_dtype=False)
    pd.testing.assert_frame_equal(regimes, app.regime_view(evaluated["regimes"]), check_dtype=False)

    cut = rets.loc[: pd.Timestamp(DEFAULT_END)]
    cfg = evaluate.WalkForwardConfig()
    lab = labels.build_labels(cut["SPY"])
    scores = evaluate.model_scores(cut, cfg, "SPY")
    preds = {m: evaluate.walk_forward(s, lab["target"], 20, cfg.min_train, cfg.step)[0]
             for m, s in scores.items()}
    short = app.history_tables(cut, cfg, labels.FROZEN_SPEC, lab, preds)
    # The dashboard shows the three scored models; evaluate also reports the vol_spike_persist3 variant.
    pd.testing.assert_frame_equal(short["episodes"], evaluated["episodes"][short["episodes"].columns])
    pd.testing.assert_frame_equal(short["regimes"], evaluated["regimes"][short["regimes"].columns])


# --------------------------------------------------------------------------- Today summary


def test_today_summary_counts_alerts_on_latest_date():
    idx = pd.date_range("2024-01-01", periods=3)
    on = pd.DataFrame({"score": 2.0, "threshold": 1.0, "alert": True}, index=idx)
    off = on.assign(alert=False)
    preds = {"vol_spike_20d": on, evaluate.PERSIST_MODEL: off, "hankel_dmd_shift": on,
             "dmd_recon_error": off}
    s = app.today_summary(pd.Timestamp("2024-01-03"), preds, date(2024, 1, 8))
    assert list(s["status"]) == list(evaluate.REPORTED)
    assert s["n_warning"] == 2 and s["days_behind"] == 5
    assert s["spells"]["vol_spike_20d"]["days"] == 3 and s["spells"]["dmd_recon_error"]["on"] is False
    assert app.today_line(s) == "2 of 4 models warning."
    assert app.behind_words(5) == "Data is 5 days behind today."
    assert app.behind_words(0).endswith("up to date.")
    stale = {**preds, "dmd_recon_error": off.iloc[:2]}       # no score on the latest date
    s = app.today_summary(pd.Timestamp("2024-01-03"), stale, date(2024, 1, 3))
    assert s["status"]["dmd_recon_error"] is None and s["spells"]["dmd_recon_error"] is None
    assert app.today_line(s) == "2 of 3 scored models warning (1 not scored for this date)."
    assert app.today_line(app.today_summary(None, preds, date(2024, 1, 3))).startswith("No model")


def _alerts(*values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=object)


def test_alert_spell_start_and_count():
    sp = app.alert_spell(_alerts(False, True, True, False, True, True, True))
    assert sp == {"on": True, "days": 3, "since": pd.Timestamp("2024-01-05"), "from_start": False,
                  "after_gap": False, "ever_alerted": True}
    assert app.spell_words(sp) == "On alert for 3 trading days, since 05 Jan 2024."
    one = app.alert_spell(_alerts(True, True, False))           # a one-day calm spell
    assert (one["on"], one["days"], one["since"]) == (False, 1, pd.Timestamp("2024-01-03"))
    assert app.spell_words(one) == "Calm for 1 trading day, since 03 Jan 2024."
    day = app.alert_spell(_alerts(False, False, True))          # a one-day alert spell
    assert (day["on"], day["days"], day["since"]) == (True, 1, pd.Timestamp("2024-01-03"))


def test_alert_spell_all_calm_and_nan_days():
    calm = app.alert_spell(_alerts(False, False, False, False))
    assert (calm["on"], calm["days"], calm["since"]) == (False, 4, pd.Timestamp("2024-01-01"))
    assert calm["from_start"] and not calm["ever_alerted"]
    assert app.spell_words(calm) == ("Calm for at least 4 trading days, since 01 Jan 2024. "
                                     "It has not alerted in the scored history shown here.")
    gap = app.alert_spell(_alerts(True, True, np.nan, True, True))   # a NaN day ends the spell
    assert (gap["on"], gap["days"], gap["since"], gap["after_gap"]) == (True, 2, pd.Timestamp("2024-01-04"),
                                                                        True)
    assert app.spell_words(gap).endswith("(no score the day before).")
    assert app.alert_spell(_alerts(True, np.nan)) is None
    assert app.alert_spell(_alerts()) is None and app.spell_words(None) == ""
    bools = pd.Series([True, False, False], index=pd.bdate_range("2024-01-01", periods=3))
    assert app.alert_spell(bools)["days"] == 2


def test_app_shows_today_summary_above_tabs(run_app, synthetic_returns, tmp_path):
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    last = db.fetch_one(con, "SELECT max(ts) FROM prices WHERE symbol = 'SPY'")[0]
    con.close()
    top = at.main.children[1]          # after the title, before the tabs
    texts = " ".join(m.value for m in top.markdown)
    assert "**Today**" in texts and f"{pd.Timestamp(last):%d %B %Y}" in texts
    behind = (date.today() - pd.Timestamp(last).date()).days
    assert f"Data is {behind} days behind today." in texts
    assert [m.label for m in top.metric] == list(app.REPORTED_NAMES.values())
    assert all(m.value in {"Alert", "No alert"} for m in top.metric)
    n = sum(m.value == "Alert" for m in top.metric)
    assert f"{n} of 4 models warning." in texts
    spells = [c.value for c in top.caption if "trading day" in c.value and "since" in c.value]
    assert len(spells) == 4 and all(c.startswith(("On alert for ", "Calm for ")) for c in spells)


# --------------------------------------------------------------------------- Research findings


def test_findings_sentences_follow_the_numbers():
    base = {"n_days": 1200, "auc_diff": 0.01}
    assert "includes zero" in app.dmd_finding({**base, "auc_diff_lo": -0.02, "auc_diff_hi": 0.04})
    up = app.dmd_finding({**base, "auc_diff_lo": 0.002, "auc_diff_hi": 0.04})
    assert "above zero" in up and "+0.010" in up and "1,200 days" in up
    assert "worse" in app.dmd_finding({**base, "auc_diff": -0.03, "auc_diff_lo": -0.05, "auc_diff_hi": -0.01})
    assert app.dmd_finding({"n_days": 0}).startswith("Not enough")
    m = {"alert_rate": 0.10, "precision": 0.20, "auc_gain": 0.0, "auc_gain_lo": 0.0, "auc_gain_hi": 0.0}
    p = {"alert_rate": 0.06, "precision": 0.25, "auc_gain": -0.01, "auc_gain_lo": -0.03, "auc_gain_hi": 0.01}
    text = app.persistence_finding({"vol_spike_20d": m, evaluate.PERSIST_MODEL: p})
    assert "10.0% to 6.0%" in text and "20.0% to 25.0%" in text and "no clear difference" in text
    text = app.persistence_finding({"vol_spike_20d": m, evaluate.PERSIST_MODEL: {**p, "auc_gain_lo": 0.01}})
    assert "ranking improved" in text
    assert app.persistence_finding(None).startswith("Not enough")


def test_findings_tab_matches_incremental_and_ignores_holdout(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    assert rets.index[-1] > pd.Timestamp(DEFAULT_END)
    _write_prices(tmp_path / "test.duckdb", rets)
    at = run_app()
    assert not at.exception
    tab = at.tabs[app.TABS.index("Research findings")]
    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    loaded = db.load_log_returns(con)
    con.close()
    inc = incremental.run_incremental(loaded.loc[: pd.Timestamp(DEFAULT_END)])
    texts = [m.value for m in tab.markdown]
    assert app.dmd_finding(inc) in texts
    assert [m.value for m in tab.metric] == [f"{inc['auc_A']:.3f}", f"{inc['auc_B']:.3f}",
                                             app._signed(inc["auc_diff"])]
    assert any(DEFAULT_END.isoformat() in c.value for c in tab.caption)

    con = db.connect()
    evaluated = evaluate.run_evaluation(con, loaded)
    con.close()
    persist = {n: evaluated[n] for n in ("vol_spike_20d", evaluate.PERSIST_MODEL)}
    assert app.persistence_finding(persist) in texts
    table = tab.dataframe[0].value
    assert list(table.index) == ["Volatility spike", app.PERSIST_NAME]
    chance = evaluated["vol_spike_20d"]["chance"]
    pd.testing.assert_frame_equal(table, app.persistence_table(persist, chance))
    assert app.CHANCE_CAPTION in [c.value for c in tab.caption]


def test_findings_empty_state():
    def script():
        from regime_net import app
        app.show_findings(None)

    at = AppTest.from_function(script).run()
    assert not at.exception and "no SPY prices" in at.info[0].value


# --------------------------------------------------------------------------- holdout cut on performance


def _expected_performance(rets):
    """Metrics and volatility results computed independently on returns cut at DEFAULT_END."""
    cut = rets.loc[: pd.Timestamp(DEFAULT_END)]
    cfg = evaluate.WalkForwardConfig()
    lab = labels.build_labels(cut["SPY"])
    scores = evaluate.model_scores(cut, cfg, "SPY")
    preds = {m: evaluate.walk_forward(s, lab["target"], 20, cfg.min_train, cfg.step)[0]
             for m, s in scores.items()}
    metrics = {m: evaluate.score_predictions(p, lab["onset"], 20) for m, p in preds.items()}
    evaluate.add_ranges(preds, metrics)
    vol = volatility.evaluate_signals(cut, volatility.dmd_signals(scores), volatility.vol_config(cfg), "SPY")
    return metrics, vol


def _expected_chance(rets):
    """evaluate.chance_recall computed independently on returns cut at DEFAULT_END."""
    cut = rets.loc[: pd.Timestamp(DEFAULT_END)]
    cfg = evaluate.WalkForwardConfig()
    lab = labels.build_labels(cut["SPY"])
    preds = {m: evaluate.walk_forward(s, lab["target"], 20, cfg.min_train, cfg.step)[0]
             for m, s in evaluate.model_scores(cut, cfg, "SPY").items()}
    return evaluate.chance_recall(preds, lab["target"], lab["onset"], n_shifts=2000, seed=0, horizon=20,
                                  end=DEFAULT_END)


def test_performance_numbers_ignore_holdout_days_but_today_shows_latest(run_app, synthetic_returns,
                                                                         tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    assert rets.index[-1] > pd.Timestamp(DEFAULT_END)
    _write_prices(tmp_path / "test.duckdb", rets)
    at = run_app()
    assert not at.exception

    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    rets = db.load_log_returns(con)      # as the app sees them: the first day has no return
    con.close()
    metrics, vol = _expected_performance(rets)

    warn = at.tabs[app.TABS.index("Warning models")]
    assert [m.value for m in warn.metric] == [f"AUC {metrics[n]['auc']:.2f}" for n in app.MODEL_NAMES]
    def table(m, chance):
        from regime_net import app
        app.show_metrics(m, chance)

    shown = AppTest.from_function(table, args=(metrics, _expected_chance(rets))).run().dataframe[0].value
    pd.testing.assert_frame_equal(warn.dataframe[0].value, shown)
    vol_tab = at.tabs[app.TABS.index("Volatility")]
    pd.testing.assert_frame_equal(vol_tab.dataframe[0].value, app.volatility_table(vol))
    for tab in (warn, vol_tab):
        assert app.PERF_CAPTION in [c.value for c in tab.caption]
    assert app.PERF_CAPTION == ("Performance uses data through 2025-12-31; "
                                "2026 is locked for the planned holdout check.")

    top = at.main.children[1]            # the Today box still shows the latest (2026) date
    texts = " ".join(m.value for m in top.markdown)
    assert f"latest data {rets.index[-1]:%d %B %Y}" in texts and rets.index[-1].year == 2026
    overview = at.tabs[app.TABS.index("Overview")]
    assert any(f"{rets.index[-1]:%d %B %Y}" in c.value for c in overview.caption)


def test_load_analysis_metrics_match_cut_and_status_keeps_latest(synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    _write_prices(tmp_path / "test.duckdb", rets)
    st.cache_data.clear()
    result = app.load_analysis(str(tmp_path / "test.duckdb"), 0.0, ("SPY", "QQQ", "TLT", "GLD"),
                               evaluate.WalkForwardConfig())
    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    rets = db.load_log_returns(con)
    con.close()
    metrics, vol = _expected_performance(rets)
    assert result["metrics"].keys() == metrics.keys()
    for name, m in metrics.items():
        pd.testing.assert_series_equal(pd.Series(result["metrics"][name], dtype=object),
                                       pd.Series(m, dtype=object))
    assert result["vol"].keys() == vol.keys() and vol
    for name, m in vol.items():
        pd.testing.assert_series_equal(pd.Series(result["vol"][name], dtype=object),
                                       pd.Series(m, dtype=object))
    assert result["labels"].index[-1] == rets.index[-1]
    assert all(p.index[-1] == rets.index[-1] for p in result["preds"].values())


def test_performance_cut_reuses_inputs_when_data_stops_by_end(synthetic_returns):
    rets = synthetic_returns(n=600, crash_at=400)
    rets.index = pd.bdate_range("2020-01-01", periods=len(rets), name="ts")
    cfg, spec = evaluate.WalkForwardConfig(), labels.FROZEN_SPEC
    lab = labels.build_labels(rets["SPY"])
    scores = evaluate.model_scores(rets, cfg, "SPY")
    preds = {"x": pd.DataFrame()}
    out = app.performance_cut(rets, cfg, spec, lab, preds, scores)
    assert out["labels"] is lab and out["scores"] is scores and out["preds"] is preds
    early = app.performance_cut(rets, cfg, spec, lab, preds, scores, end=date(2019, 6, 1))
    assert early["returns"].empty and early["preds"] == {}


# --------------------------------------------------------------------------- Today chart and chart theme


def test_today_chart_data_last_250_days_up_to_cut_with_alert_spans():
    idx = pd.bdate_range("2024-06-03", "2026-03-31", name="ts")
    close = pd.Series(np.linspace(400, 600, len(idx)), index=idx)
    alerts = pd.Series(False, index=idx[100:])          # no score before day 100
    on = idx[(idx >= "2025-03-03") & (idx <= "2025-03-14")]
    alerts[on] = True
    alerts[alerts.index > pd.Timestamp(DEFAULT_END)] = True       # holdout alerts must never be shaded
    frame, spans = app.today_chart_data(close, alerts)
    assert len(frame) == app.TODAY_CHART_DAYS == 250
    assert frame.index[-1] == pd.Timestamp(DEFAULT_END)
    assert list(spans["start"]) == [on[0]] and list(spans["end"]) == [on[-1]]
    frame, spans = app.today_chart_data(close.iloc[:50], None)
    assert len(frame) == 50 and spans.empty


def test_load_close_stops_at_cut(synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    _write_prices(tmp_path / "test.duckdb", rets)
    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    close = app.load_close(con, "SPY")
    con.close()
    assert close.index[-1] <= pd.Timestamp(DEFAULT_END) and len(close) > 250


def _old_today(result):
    """The Today box values as main() built them from load_analysis before load_today existed."""
    base = result["preds"].get(evaluate.PERSIST_BASE)
    summary = app.today_summary(result["fresh"]["last_price"], {**result["preds"], **result["extra_preds"]},
                                date(2027, 1, 4))
    return summary, app.today_chart_data(result["close"], None if base is None else base["alert"])


@pytest.mark.parametrize("test_start", [None, date(2022, 3, 1)])
def test_load_today_matches_full_analysis(synthetic_returns, tmp_path, test_start):
    rets = synthetic_returns(n=1900, crash_at=1620)          # runs into 2026, past the performance cut
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    _write_prices(tmp_path / "test.duckdb", rets)
    st.cache_data.clear()
    args = (str(tmp_path / "test.duckdb"), 0.0, ("SPY", "QQQ", "TLT", "GLD"),
            evaluate.WalkForwardConfig(test_start=test_start))
    result, today = app.load_analysis(*args), app.load_today(*args)
    old_summary, (old_frame, old_spans) = _old_today(result)
    new_summary = app.today_summary(today["last_price"], today["preds"], date(2027, 1, 4))
    assert new_summary == old_summary and new_summary["n_scored"] == 4
    frame, spans = app.today_chart_data(today["close"], today["alerts"])
    pd.testing.assert_frame_equal(frame, old_frame)
    pd.testing.assert_frame_equal(spans, old_spans)
    assert not spans.empty
    old = {**result["preds"], **result["extra_preds"]}
    for name, p in today["preds"].items():                 # every recent row equals the full run's
        pd.testing.assert_frame_equal(p, old[name].loc[p.index], check_dtype=False)
        assert p.index[-1] == old[name].index[-1] and len(p) < len(old[name])


def test_load_today_runs_no_full_walk_forward_or_chance(synthetic_returns, tmp_path, monkeypatch):
    rets = synthetic_returns(n=1200, crash_at=800)
    _write_prices(tmp_path / "test.duckdb", rets)

    def banned(*a, **k):
        raise AssertionError("heavy scoring in load_today")

    for fn in ("walk_forward", "chance_recall", "score_predictions", "add_ranges"):
        monkeypatch.setattr(evaluate, fn, banned)
    monkeypatch.setattr(volatility, "evaluate_signals", banned)
    st.cache_data.clear()
    today = app.load_today(str(tmp_path / "test.duckdb"), 0.0, ("SPY", "QQQ", "TLT", "GLD"),
                           evaluate.WalkForwardConfig())
    assert set(today["preds"]) == set(evaluate.REPORTED)


def test_recent_predictions_equal_walk_forward_rows(synthetic_returns):
    rets = synthetic_returns(n=1200, crash_at=800)
    lab = labels.build_labels(rets["SPY"], labels.FROZEN_SPEC)
    cfg = evaluate.WalkForwardConfig()
    score = evaluate.model_scores(rets, cfg)["vol_spike_20d"]
    full, _ = evaluate.walk_forward(score, lab["target"], 20, cfg.min_train, cfg.step)
    for since in (full.index[0], full.index[300], full.index[-1]):
        recent = app.recent_predictions(score, lab["target"], 20, cfg, since)
        pd.testing.assert_frame_equal(recent, full.loc[recent.index])
        assert recent.index[0] <= since and recent.index[-1] == full.index[-1]
    assert app.recent_predictions(score.iloc[:100], lab["target"], 20, cfg, score.index[0]).empty


def test_today_box_renders_before_research_scoring(run_app, synthetic_returns, tmp_path, monkeypatch):
    _write_prices(tmp_path / "test.duckdb", synthetic_returns(n=1000, crash_at=850))

    def broken(*a, **k):
        raise RuntimeError("research scoring failed")

    monkeypatch.setattr(evaluate, "chance_recall", broken)
    st.cache_data.clear()
    at = run_app()
    assert at.exception                                     # the research part fails...
    assert "**Today**" in " ".join(m.value for m in at.main.children[1].markdown)   # ...after Today
    assert not at.tabs


def test_themed_sets_light_and_dark_colors():
    chart = alt.Chart(pd.DataFrame({"a": [1]})).mark_point().encode(x="a:Q")
    for name, t in app.CHART_THEMES.items():
        config = app.themed(chart, name).to_dict()["config"]
        assert config["background"] == t["background"]
        assert config["axis"]["labelColor"] == t["text"] and config["axis"]["gridColor"] == t["grid"]
    assert app.CHART_THEMES["Light"]["background"] != app.CHART_THEMES["Dark"]["background"]


def _today_box_charts(at):
    return [c for c in at.main.children[1].get("vega_lite_chart")]


def test_today_box_has_spy_chart_and_theme_toggle(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    _write_prices(tmp_path / "test.duckdb", rets)
    at = run_app()
    assert not at.exception
    radio = at.sidebar.radio[0]
    assert radio.label == "Chart theme" and radio.options == ["Light", "Dark"] and radio.value == "Light"
    charts = _today_box_charts(at)
    assert len(charts) == 1
    spec = json.loads(charts[0].proto.spec)
    assert spec["config"]["background"] == app.CHART_THEMES["Light"]["background"]
    frames = [pa.ipc.open_stream(d.data.data).read_all().to_pandas() for d in charts[0].proto.datasets]
    line = next(f for f in frames if "close" in f)
    assert len(line) == 250 and pd.to_datetime(line["date"]).max() == pd.Timestamp(DEFAULT_END)
    top = " ".join(c.value for c in at.main.children[1].caption)
    assert "last 250 trading days" in top and DEFAULT_END.isoformat() in top

    at = radio.set_value("Dark").run()
    assert not at.exception
    spec = json.loads(_today_box_charts(at)[0].proto.spec)
    assert spec["config"]["background"] == app.CHART_THEMES["Dark"]["background"]


# --------------------------------------------------------------------------- chance level next to recall


def test_shifts_caught_shows_chance_level_from_chance_recall(run_app, synthetic_returns, tmp_path):
    rets = synthetic_returns(n=1900, crash_at=800)
    rets.index = pd.bdate_range("2019-01-01", periods=len(rets), name="ts")
    _write_prices(tmp_path / "test.duckdb", rets)
    at = run_app()
    assert not at.exception
    con = db.connect(tmp_path / "test.duckdb", read_only=True)
    rets = db.load_log_returns(con)
    con.close()
    chance = _expected_chance(rets)
    assert chance.attrs["n_shifts"] == 2000 and chance.attrs["seed"] == app.uncertainty.SEED
    warn = at.tabs[app.TABS.index("Warning models")]
    shown = warn.dataframe[0].value["Shifts caught"]
    for name, label in app.MODEL_NAMES.items():
        r = chance.loc[name]
        if not r["n_events"]:
            assert shown[label] == "none in period"
            continue
        n = int(r['n_events'])
        expected = (f"{round(r['event_recall'] * n)} of {n} caught; a random "
                    f"alert pattern with the same alert rate catches about {r['event_recall_placebo']:.0%} "
                    f"({app.p_text(r['event_recall_p'])})")
        assert shown[label] == expected
    assert any(chance.loc[n, "n_events"] for n in app.MODEL_NAMES)
    assert app.CHANCE_CAPTION in [c.value for c in warn.caption]


def test_chance_text_format_and_p_floor():
    row = {"n_events": 6, "event_recall": 1.0, "event_recall_placebo": 0.52, "event_recall_p": 1 / 2001}
    assert app.chance_text(row) == ("6 of 6 caught; a random alert pattern with the same alert rate "
                                    "catches about 52% (p=0.0005)")
    assert app.p_text(0.0) == "p<0.0005" and "0.000)" not in app.chance_text({**row, "event_recall_p": 0.0})
    assert app.p_text(0.25) == "p=0.250"
    assert app.chance_text({**row, "n_events": 0}) == "none in period"


def test_all_alert_model_has_chance_p_of_one():
    idx = pd.bdate_range("2020-01-01", periods=400)
    onsets = pd.Series(False, index=idx)
    onsets.iloc[[150, 300]] = True
    target = pd.Series(0.0, index=idx)
    preds = {"vol_spike_20d": pd.DataFrame({"score": 1.0, "threshold": 0.0, "alert": True}, index=idx)}
    chance = app.chance_table(preds, pd.DataFrame({"target": target, "onset": onsets}))
    assert chance.loc["vol_spike_20d", "event_recall_p"] == 1.0
    assert app.chance_text(chance.loc["vol_spike_20d"]).endswith("catches about 100% (p=1.000)")


def test_health_rows_plain_language():
    s = freshness.Status(today=date(2026, 12, 29), latest=date(2026, 12, 22), behind=3, exit_code=1,
                         suspect=["SPY: zero or missing volume"], suspect_recent=[(date(2026, 12, 22), 1)])
    rows = app.health_rows(s, installed=False)
    assert [ok for ok, _ in rows] == [False] * 6
    text = " ".join(t for _, t in rows)
    assert "3 trading days behind" in text and "exit code 1" in text
    assert "make daily-refresh-install" in text and "weekdays at 18:30" in text
    assert "SPY: zero or missing volume" in text and "1 suspect price day in the last 30 days" in text
    good = freshness.Status(today=date(2026, 12, 29), latest=date(2026, 12, 29), behind=0, exit_code=0,
                            backup="regime-2026-12-29.duckdb", backup_date=date(2026, 12, 29))
    assert all(ok for ok, _ in app.health_rows(good, installed=True))


def test_health_tab_in_app(run_app, synthetic_returns, tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    plist = launchagent.plist_path(home)
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"")
    freshness.exit_file(home).parent.mkdir(parents=True)
    freshness.exit_file(home).write_text("0\n")
    monkeypatch.setenv("REGIME_POST_INGEST", "")
    monkeypatch.setenv("REGIME_NOTIFY", "1")
    monkeypatch.setenv("REGIME_BACKUP_DIR", "/secret/path-xyz")
    monkeypatch.setattr(freshness.ingest, "post_ingest_hooks_installed", lambda: True)
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    labels = [t.label for t in at.tabs]
    assert labels.index("Health") == labels.index("News test") + 1
    tab = at.tabs[app.TABS.index("Health")]
    rows = [m.value for m in tab.markdown]
    assert len(rows) == 9 and all(r.startswith(("✅", "⚠️")) for r in rows)
    assert rows[-3:] == ["⚠️ Post-ingest hooks: off (add REGIME_POST_INGEST=1 to .env to run them after "
                         "each refresh).", "✅ Mac notifications: on (REGIME_NOTIFY=1).",
                         "✅ Second backup folder: set (REGIME_BACKUP_DIR)."]
    assert not any("path-xyz" in m.value for m in at.markdown)
    assert any(r.startswith("✅") and "installed and runs weekdays at 18:30" in r for r in rows)
    assert any(r.startswith("✅") and "finished without errors" in r for r in rows)
    assert any(r.startswith("⚠️") and "trading days behind" in r for r in rows)   # old synthetic prices


def test_health_tab_shows_installed_health_checks(run_app, synthetic_returns, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(freshness, "plugin_rows",
                        lambda _db: [(True, "PLUGIN-OK-ROW"), (False, "PLUGIN-BAD-ROW")])
    at = _seeded_app(run_app, synthetic_returns, tmp_path)
    rows = [m.value for m in at.tabs[app.TABS.index("Health")].markdown]
    assert rows[-2:] == ["✅ PLUGIN-OK-ROW", "⚠️ PLUGIN-BAD-ROW"]
