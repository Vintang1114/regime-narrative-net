"""Streamlit dashboard. Run with ``make app``.

Shows today's stress status, each model's score against its walk-forward alert threshold, and how
the models compare out of sample. It opens DuckDB read-only and never writes to ``runs``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from regime_net import (
    db,
    evaluate,
    freshness,
    gdelt,
    incremental,
    labels,
    launchagent,
    narrative,
    uncertainty,
    volatility,
)
from regime_net.config import DEFAULT_DATA_START, Settings
from regime_net.holdout import DEFAULT_END
from regime_net.test_plan import PLAN, TestPlan

MODEL_NAMES = {
    "vol_spike_20d": "Volatility spike",
    "hankel_dmd_shift": "DMD shift score",
    "dmd_recon_error": "DMD fit error",
}
FORECAST_NAMES = {
    "vol_last_20d": "Last 20 days repeated",
    "vol_har": "Volatility model (baseline)",
    "vol_har+hankel_dmd_shift": "Baseline + DMD shift score",
    "vol_har+dmd_recon_error": "Baseline + DMD fit error",
}
PERIODS = {"1 year": 1, "3 years": 3, "All": None}
PERSIST_NAME = f"Volatility spike, {evaluate.PERSIST_K} days in a row"
# Every warning model evaluate reports, in its order, for the Today summary.
REPORTED_NAMES = {name: MODEL_NAMES.get(name, PERSIST_NAME) for name in evaluate.REPORTED}


# The Runs & data tab reads timestamps and counts only. Narrative and news runs show their kind, status
# and time; their model, code version, test start and metrics_json are never selected.
NEWS_RUN_KIND = "kind LIKE 'narrative%' OR kind LIKE 'news%'"
RECENT_RUNS_SQL = f"""
    SELECT started_at, kind,
           CASE WHEN {NEWS_RUN_KIND} THEN NULL ELSE json_extract_string(config_json, '$.model') END AS model,
           status,
           CASE WHEN {NEWS_RUN_KIND} THEN NULL ELSE git_sha END AS git_sha,
           CASE WHEN {NEWS_RUN_KIND} THEN NULL ELSE test_start END AS test_start
    FROM runs ORDER BY started_at DESC LIMIT 20
"""
FRESH_PRICE_SQL = "SELECT max(ts) FROM prices WHERE symbol = ?"
FRESH_NEWS_SQL = "SELECT max(ingested_at), count(*) FROM news_events"
FRESH_BATCH_SQL = "SELECT max(fetched_at) FROM news_batches"
LAST_OK_SQL = ("SELECT kind, max(started_at) AS last_ok FROM runs WHERE status = 'ok' "
               "GROUP BY kind ORDER BY kind")
FRESH_SQL = [RECENT_RUNS_SQL, FRESH_PRICE_SQL, FRESH_NEWS_SQL, FRESH_BATCH_SQL, LAST_OK_SQL]
CLOSE_SQL = "SELECT ts, adj_close FROM prices WHERE symbol = ? AND ts >= ? AND ts <= ? ORDER BY ts"
TODAY_CHART_DAYS = 250


def _fetch_or_none(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None) -> Any:
    """One row, or None when the table does not exist yet (an older database)."""
    try:
        return db.fetch_one(con, sql, params or [])
    except duckdb.CatalogException:
        return None


def load_freshness(con: duckdb.DuckDBPyConnection, symbol: str, runs: pd.DataFrame) -> dict[str, Any]:
    """Latest timestamps and counts for the Runs & data tab. Never reads news content or scores."""
    price = _fetch_or_none(con, FRESH_PRICE_SQL, [symbol])
    news = _fetch_or_none(con, FRESH_NEWS_SQL)
    batch = _fetch_or_none(con, FRESH_BATCH_SQL)
    return {
        "last_price": price[0] if price else None,
        "last_headline": news[0] if news else None,
        "n_headlines": int(news[1]) if news else 0,
        "last_download": batch[0] if batch else None,
        "last_ok": con.execute(LAST_OK_SQL).df(),
        "failed_recent": int((runs["status"] == "failed").sum()),
    }


@st.cache_data(show_spinner="Reading prices…", max_entries=8)
def load_scores(
    db_path: str, modified: float, universe: tuple[str, ...], cfg: evaluate.WalkForwardConfig,
    data_start: date = DEFAULT_DATA_START,
) -> dict[str, Any] | None:
    """Returns, labels and every model's daily score on all days, shared by the Today box and the
    research tabs so the scores are computed once per data change. None without SPY prices."""
    spec = labels.FROZEN_SPEC
    con = db.connect(db_path, read_only=True)
    try:
        returns = db.load_log_returns(con, universe, start=data_start)
        price = _fetch_or_none(con, FRESH_PRICE_SQL, [spec.reference_symbol])
        close = load_close(con, spec.reference_symbol, start=data_start)
    finally:
        con.close()
    if returns.empty or spec.reference_symbol not in returns:
        return None
    return {"returns": returns, "labels": labels.build_labels(returns[spec.reference_symbol], spec),
            "scores": evaluate.model_scores(returns, cfg, spec.reference_symbol), "close": close,
            "last_price": price[0] if price else None}


def _fold_starts(score: pd.Series, target: pd.Series,
                 cfg: evaluate.WalkForwardConfig) -> tuple[pd.DataFrame, range]:
    """The frame and fold start rows :func:`evaluate.walk_forward` uses for ``score``."""
    df = pd.DataFrame({"score": score, "y": target.reindex(score.index)}).dropna(subset=["score"])
    first = cfg.min_train
    if cfg.test_start is not None:
        first = max(first, int(df.index.searchsorted(pd.Timestamp(cfg.test_start))))
    return df, range(first, len(df), cfg.step)


def recent_predictions(score: pd.Series, target: pd.Series, horizon: int,
                       cfg: evaluate.WalkForwardConfig, since: pd.Timestamp) -> pd.DataFrame:
    """The rows of :func:`evaluate.walk_forward` from the fold holding ``since`` onward, identical to
    the full run's, but fitting the threshold of those folds only."""
    df, starts = _fold_starts(score, target, cfg)
    pos = int(df.index.searchsorted(pd.Timestamp(since)))
    preds = []
    for k, i in enumerate(starts):
        if i + cfg.step <= pos:
            continue
        train, test = df.iloc[: max(i - horizon, 0)], df.iloc[i: i + cfg.step]
        thr = evaluate.fit_threshold(train["score"], train["y"])
        preds.append(test.assign(threshold=thr, alert=test["score"] > thr, fold=k))
    if not preds:
        return pd.DataFrame(columns=["score", "y", "threshold", "alert", "fold"])
    return pd.concat(preds)


@st.cache_data(show_spinner="Reading today's status…", max_entries=8)
def load_today(
    db_path: str, modified: float, universe: tuple[str, ...], cfg: evaluate.WalkForwardConfig,
    data_start: date = DEFAULT_DATA_START,
) -> dict[str, Any] | None:
    """What the Today box shows: the latest price date, each reported model's latest alert and the
    close chart's alert spans. Fits only the recent folds' thresholds; no metrics or chance levels."""
    base = load_scores(db_path, modified, universe, cfg, data_start)
    if base is None:
        return None
    spec = labels.FROZEN_SPEC
    close, lab = base["close"], base["labels"]
    shown = close.loc[close.index <= pd.Timestamp(DEFAULT_END)].tail(TODAY_CHART_DAYS)
    since = shown.index[0] if len(shown) else lab.index[-1]
    preds = {name: recent_predictions(s, lab["target"], spec.horizon, cfg, since)
             for name, s in base["scores"].items()}
    ref = base["returns"][spec.reference_symbol]
    preds[evaluate.PERSIST_MODEL] = _recent_persist(ref, base["scores"], preds, lab, cfg)
    vol = preds.get(evaluate.PERSIST_BASE)
    return {"last_price": base["last_price"], "close": close, "preds": preds,
            "alerts": None if vol is None else vol["alert"]}


def _recent_persist(ref: pd.Series, scores: dict[str, pd.Series], recent: dict[str, pd.DataFrame],
                    lab: pd.DataFrame, cfg: evaluate.WalkForwardConfig) -> pd.DataFrame:
    """:func:`persist_preds` on the recent rows, empty exactly when the full run's would be."""
    empty = pd.DataFrame(columns=["score", "threshold", "alert"])
    base = recent.get(evaluate.PERSIST_BASE)
    if base is None or base.empty:
        return empty
    df, starts = _fold_starts(scores[evaluate.PERSIST_BASE], lab["target"], cfg)
    raw = evaluate.vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
    if evaluate.persistence_score(raw).reindex(df.index[starts.start:]).isna().any():
        return base.iloc[:0]
    return evaluate.persistence_predictions(raw, base)


@st.cache_data(show_spinner="Scoring the research tabs…", max_entries=8)
def load_analysis(
    db_path: str, modified: float, universe: tuple[str, ...], cfg: evaluate.WalkForwardConfig,
    data_start: date = DEFAULT_DATA_START,
) -> dict[str, Any] | None:
    """Labels, out-of-sample predictions and metrics. ``modified`` refreshes the cache on new data."""
    spec = labels.FROZEN_SPEC
    base = load_scores(db_path, modified, universe, cfg, data_start)
    con = db.connect(db_path, read_only=True)
    try:
        runs = con.execute(RECENT_RUNS_SQL).df()
        fresh = load_freshness(con, spec.reference_symbol, runs)
    finally:
        con.close()
    if base is None:
        return None
    returns, lab, scores, close = base["returns"], base["labels"], base["scores"], base["close"]
    preds = _walk_forward_all(scores, lab, cfg, spec)
    extra = {evaluate.PERSIST_MODEL: persist_preds(returns[spec.reference_symbol], preds, cfg)}
    # Current status (Today box, alert cards, score charts) uses every day: it needs no labels.
    # Everything scored against labels uses only days up to DEFAULT_END; 2026 is the locked holdout.
    perf = performance_cut(returns, cfg, spec, lab, preds, scores)
    metrics = {}
    for name, p in perf["preds"].items():
        if len(p):
            metrics[name] = evaluate.score_predictions(p, perf["labels"]["onset"], spec.horizon)
    if metrics and len(metrics) == len(perf["preds"]):
        evaluate.add_ranges(perf["preds"], metrics)
    chance = chance_table(perf["preds"], perf["labels"], spec) if metrics else None
    vol = volatility.evaluate_signals(
        perf["returns"], volatility.dmd_signals(perf["scores"]), volatility.vol_config(cfg),
        spec.reference_symbol,
    ) if perf["scores"] else {}
    return {"labels": lab, "preds": preds, "metrics": metrics, "runs": runs, "vol": vol,
            "chance": chance, "fresh": fresh, "extra_preds": extra, "perf_end": DEFAULT_END, "close": close,
            **history_tables(perf["returns"], cfg, spec, perf["labels"], perf["preds"])}


CHANCE_SHIFTS = 2000
CHANCE_CAPTION = (f"Chance level: each model's alert days shifted to {CHANCE_SHIFTS:,} random start points "
                  "on the same days, so the alert rate and run lengths stay the same; p is the share of "
                  "shifted patterns that catch at least as many shifts. One-sided, not adjusted across "
                  f"models; the smallest possible p is 1/{CHANCE_SHIFTS + 1:,}.")


def chance_table(preds: dict[str, pd.DataFrame], lab: pd.DataFrame,
                 spec: labels.LabelSpec = labels.FROZEN_SPEC, end: date = DEFAULT_END) -> pd.DataFrame:
    """:func:`evaluate.chance_recall` on predictions already cut at ``end``. Called only inside the
    cached loaders, so the placebo shifts run once per data change."""
    return evaluate.chance_recall(preds, lab["target"], lab["onset"], n_shifts=CHANCE_SHIFTS,
                                  seed=uncertainty.SEED, horizon=spec.horizon, end=end)


def p_text(p: float, n_shifts: int = CHANCE_SHIFTS) -> str:
    """``p=0.0123``; a p that would print as zero shows as ``p<1/(n+1)``, never ``p=0.000``."""
    floor = 1 / (n_shifts + 1)
    if p <= 0:
        return f"p<{floor:.4f}"
    return f"p={p:.4f}" if p < 0.001 else f"p={p:.3f}"


def chance_text(row: Any, n_shifts: int = CHANCE_SHIFTS) -> str:
    """"6 of 6 caught; a random alert pattern with the same alert rate catches about 52% (p=0.0005)"."""
    n = int(row["n_events"])
    if not n:
        return "none in period"
    head = f"{round(row['event_recall'] * n)} of {n} caught"
    if pd.isna(row["event_recall_placebo"]) or pd.isna(row["event_recall_p"]):
        return head
    return (f"{head}; a random alert pattern with the same alert rate catches about "
            f"{row['event_recall_placebo']:.0%} ({p_text(row['event_recall_p'], n_shifts)})")


def shifts_caught(name: str, m: dict[str, Any], chance: pd.DataFrame | None) -> str:
    if chance is not None and name in chance.index:
        return chance_text(chance.loc[name], chance.attrs.get("n_shifts", CHANCE_SHIFTS))
    if not m["n_events"]:
        return "none in period"
    return f"{m['event_recall'] * m['n_events']:.0f} of {m['n_events']}"


def load_close(con: duckdb.DuckDBPyConnection, symbol: str, end: date = DEFAULT_END,
               start: date = DEFAULT_DATA_START) -> pd.Series:
    """Daily adjusted close of ``symbol`` up to ``end`` only, for the Today chart."""
    df = con.execute(CLOSE_SQL, [symbol, pd.Timestamp(start), pd.Timestamp(end)]).df()
    return pd.Series(df["adj_close"].to_numpy(), index=pd.DatetimeIndex(df["ts"]), name="close")


def _walk_forward_all(scores: dict[str, pd.Series], lab: pd.DataFrame, cfg: evaluate.WalkForwardConfig,
                      spec: labels.LabelSpec) -> dict[str, pd.DataFrame]:
    return {name: evaluate.walk_forward(score, lab["target"], spec.horizon, cfg.min_train,
                                        cfg.step, cfg.test_start)[0]
            for name, score in scores.items()}


def performance_cut(
    returns: pd.DataFrame, cfg: evaluate.WalkForwardConfig, spec: labels.LabelSpec,
    lab: pd.DataFrame, preds: dict[str, pd.DataFrame], scores: dict[str, pd.Series] | None = None,
    end: date = DEFAULT_END,
) -> dict[str, Any]:
    """Returns, labels, scores and predictions using only days up to ``end``: the one cut that every
    performance number goes through.

    Reuses the inputs when the data stops by ``end``. Otherwise scores again on returns cut at ``end``,
    exactly as ``evaluate.run_evaluation`` does, so later days cannot change any metric.
    """
    last = pd.Timestamp(end)
    cut = returns.loc[returns.index <= last]
    if cut.empty:
        return {"returns": cut, "labels": lab.iloc[:0], "scores": {}, "preds": {}}
    if len(cut) < len(returns) or lab.index[-1] > last:
        lab = labels.build_labels(cut[spec.reference_symbol], spec)
        scores = evaluate.model_scores(cut, cfg, spec.reference_symbol)
        preds = _walk_forward_all(scores, lab, cfg, spec)
    return {"returns": cut, "labels": lab, "scores": scores, "preds": preds}


def persist_preds(ref: pd.Series, preds: dict[str, pd.DataFrame],
                  cfg: evaluate.WalkForwardConfig) -> pd.DataFrame:
    """``vol_spike_persist3`` predictions built from the tab's ``vol_spike_20d`` walk-forward."""
    base = preds.get(evaluate.PERSIST_BASE)
    if base is None or base.empty:
        return pd.DataFrame(columns=["score", "threshold", "alert"])
    raw = evaluate.vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
    try:
        return evaluate.persistence_predictions(raw, base)
    except ValueError:
        return base.iloc[:0]


def today_summary(last_price: Any, preds: dict[str, pd.DataFrame], today: date) -> dict[str, Any]:
    """Each reported model's alert on the latest price date, and how far behind ``today`` that is.

    A model has ``None`` when it has no score for that exact date.
    """
    as_of = None if last_price is None or pd.isna(last_price) else pd.Timestamp(last_price).normalize()
    status: dict[str, bool | None] = {}
    for name in evaluate.REPORTED:
        p = preds.get(name)
        ok = as_of is not None and p is not None and len(p) and p.index[-1] == as_of
        status[name] = bool(p["alert"].iloc[-1]) if ok else None
    scored = [v for v in status.values() if v is not None]
    return {"as_of": as_of, "status": status, "n_warning": sum(scored), "n_scored": len(scored),
            "days_behind": None if as_of is None else (today - as_of.date()).days}


def today_line(s: dict[str, Any]) -> str:
    """One plain sentence: how many models are warning, e.g. ``2 of 4 models warning``."""
    n, total = s["n_warning"], len(s["status"])
    if not s["n_scored"]:
        return "No model has a score for the latest date yet."
    line = f"{n} of {total} models warning" if s["n_scored"] == total else \
        f"{n} of {s['n_scored']} scored models warning ({total - s['n_scored']} not scored for this date)"
    return line + "."


def behind_words(days: int | None) -> str:
    if days is None:
        return "No price data yet."
    if days <= 0:
        return "Data is up to date."
    return f"Data is {days} day{'s' if days != 1 else ''} behind today."


def today_chart_data(close: pd.Series, alerts: pd.Series | None, end: date = DEFAULT_END,
                     days: int = TODAY_CHART_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The last ``days`` closes up to ``end``, and the spans where ``alerts`` was on.

    Days without a score count as no alert. Nothing after ``end`` is shown: 2026 is the locked holdout.
    """
    close = close.loc[close.index <= pd.Timestamp(end)].tail(days)
    frame = close.rename("close").to_frame()
    on = pd.Series(False, index=frame.index)
    if alerts is not None and len(alerts):
        on = alerts.astype(bool).reindex(frame.index, fill_value=False)
    return frame, stress_spans(on)


def today_chart(close: pd.Series, alerts: pd.Series | None,
                spec: labels.LabelSpec = labels.FROZEN_SPEC) -> alt.LayerChart | None:
    """Compact close chart with the volatility spike alert periods shaded, or None with no prices."""
    frame, spans = today_chart_data(close, alerts)
    if frame.empty:
        return None
    return _line_chart(frame, spans, "close", f"{spec.reference_symbol} close", ",.0f", height=130,
                       zero=False)


def show_today(s: dict[str, Any], chart: alt.TopLevelMixin | None = None) -> None:
    """The read-only summary at the top of the page, from :func:`load_today`."""
    with st.container(border=True):
        when = "no data" if s["as_of"] is None else f"{s['as_of']:%d %B %Y}"
        st.markdown(f"**Today** · latest data {when} · {behind_words(s['days_behind'])}")
        cols = st.columns(len(s["status"]))
        for col, (name, alert) in zip(cols, s["status"].items(), strict=True):
            value = "No score" if alert is None else ("Alert" if alert else "No alert")
            col.metric(REPORTED_NAMES[name], value)
        st.markdown(f"**{today_line(s)}** Research signals only, not trading advice.")
        if chart is not None:
            show_chart(chart)
            st.caption(f"{labels.FROZEN_SPEC.reference_symbol} close, last {TODAY_CHART_DAYS} trading days "
                       f"up to {DEFAULT_END.isoformat()}. Gray bands: {MODEL_NAMES[evaluate.PERSIST_BASE]} "
                       f"alert on. {DEFAULT_END.year + 1} is locked for the planned holdout check.")


# --------------------------------------------------------------------------- research findings


@st.cache_data(show_spinner="Computing research findings…", max_entries=4)
def load_findings(db_path: str, modified: float, universe: tuple[str, ...],
                  test_start: date | None, end: date = DEFAULT_END,
                  data_start: date = DEFAULT_DATA_START) -> dict[str, Any] | None:
    """The DMD-over-vol comparison and the persistence variant, on days up to ``end`` only.

    Uses the logged settings (60-day DMD window), never the sidebar's, so the findings can't be tuned.
    """
    spec = labels.FROZEN_SPEC
    cfg = evaluate.WalkForwardConfig(test_start=test_start)
    con = db.connect(db_path, read_only=True)
    try:
        returns = db.load_log_returns(con, universe, start=data_start)
    finally:
        con.close()
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if returns.empty or spec.reference_symbol not in returns:
        return None
    inc = incremental.run_incremental(returns, cfg, spec, end=end)
    inc = {k: v for k, v in inc.items() if k not in ("preds", "folds")}
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    score = evaluate.model_scores(returns, cfg, spec.reference_symbol)[evaluate.PERSIST_BASE]
    base, _ = evaluate.walk_forward(score, lab["target"], spec.horizon, cfg.min_train, cfg.step,
                                    cfg.test_start)
    persist = chance = None
    if not base.empty:
        preds = {evaluate.PERSIST_BASE: base,
                 evaluate.PERSIST_MODEL: persist_preds(returns[spec.reference_symbol],
                                                       {evaluate.PERSIST_BASE: base}, cfg)}
        if len(preds[evaluate.PERSIST_MODEL]) == len(base):
            persist = {name: evaluate.score_predictions(p, lab["onset"], spec.horizon)
                       for name, p in preds.items()}
            evaluate.add_ranges(preds, persist)
            chance = chance_table(preds, lab, spec, end)
    return {"incremental": inc, "persistence": persist, "chance": chance, "end": end}


def _signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def dmd_finding(r: dict[str, Any]) -> str:
    """Plain-English sentence for the DMD-over-vol comparison, from its numbers."""
    keys = ("auc_diff", "auc_diff_lo", "auc_diff_hi")
    if not r.get("n_days") or not all(pd.notna(r.get(k)) for k in keys):
        return "Not enough out-of-sample history to compare the two models yet."
    lo, hi = r["auc_diff_lo"], r["auc_diff_hi"]
    head = (f"Adding the DMD shift score to the volatility spike score changed out-of-sample AUC by "
            f"{_signed(r['auc_diff'])} (95% range {_signed(lo)} to {_signed(hi)}), over "
            f"{r['n_days']:,} days.")
    if lo > 0:
        return f"{head} The whole range is above zero, so DMD adds warning value on top of volatility."
    if hi < 0:
        return f"{head} The whole range is below zero, so adding DMD made the warnings worse."
    return f"{head} The range includes zero, so there is no clear evidence that DMD adds warning value."


def persistence_finding(m: dict[str, dict[str, Any]] | None) -> str:
    """Plain-English sentence for the 3-days-in-a-row variant against ``vol_spike_20d``, from its numbers."""
    if not m:
        return "Not enough out-of-sample history to score the 3-days-in-a-row variant yet."
    b, p = m[evaluate.PERSIST_BASE], m[evaluate.PERSIST_MODEL]
    k = evaluate.PERSIST_K
    parts = [f"Requiring the volatility alert on {k} days in a row changed alert days from "
             f"{b['alert_rate']:.1%} to {p['alert_rate']:.1%} of days."]
    if pd.notna(b["precision"]) and pd.notna(p["precision"]):
        parts.append(f"Alert days followed by a shift went from {b['precision']:.1%} to "
                     f"{p['precision']:.1%}.")
    lo, hi = p.get("auc_gain_lo"), p.get("auc_gain_hi")
    if pd.notna(lo) and pd.notna(hi):
        if lo > 0:
            verdict = "so ranking improved"
        elif hi < 0:
            verdict = "so ranking got worse"
        else:
            verdict = "so there is no clear difference in ranking"
        parts.append(f"AUC changed by {_signed(p['auc_gain'])} (95% range {_signed(lo)} to "
                     f"{_signed(hi)}), {verdict}.")
    return " ".join(parts)


def persistence_table(m: dict[str, dict[str, Any]], chance: pd.DataFrame | None = None) -> pd.DataFrame:
    names = {evaluate.PERSIST_BASE: MODEL_NAMES[evaluate.PERSIST_BASE], evaluate.PERSIST_MODEL: PERSIST_NAME}

    def rng(x: dict[str, Any], key: str, fmt: str) -> str:
        if pd.isna(x.get(key)):
            return "–"
        return f"{x[key]:{fmt}} ({x[key + '_lo']:{fmt}} to {x[key + '_hi']:{fmt}})"

    return pd.DataFrame({names[n]: {
        "AUC (0.5 = chance)": rng(x, "auc", ".2f"),
        "Alert days followed by a shift": rng(x, "precision", ".1%"),
        "Days with an alert": f"{x['alert_rate']:.1%}",
        "Shifts caught": shifts_caught(n, x, chance),
    } for n, x in m.items()}).T.rename_axis("Model")


def show_findings(f: dict[str, Any] | None) -> None:
    if f is None:
        st.info("The database has no SPY prices up to the cut-off date yet.")
        return
    st.caption(f"Pre-declared in `docs/HOLDOUT_LOG.md` and run on days up to {f['end'].isoformat()} only, "
               "with the logged settings (60-day DMD window); the sidebar does not change them.")
    st.subheader("Does DMD add warning value on top of volatility?")
    inc = f["incremental"]
    st.markdown(dmd_finding(inc))
    if inc.get("n_days") and pd.notna(inc.get("auc_diff")):
        cols = st.columns(3)
        for col, (key, label) in zip(cols, [("auc_A", "Volatility only (A)"),
                                            ("auc_B", "Volatility + DMD (B)"),
                                            ("auc_diff", "B − A")], strict=True):
            col.metric(label, f"{inc[key]:.3f}" if key != "auc_diff" else _signed(inc[key]), border=True,
                       help=f"95% range {inc[key + '_lo']:.3f} to {inc[key + '_hi']:.3f}")
        st.caption("Logistic regressions fitted inside the same purged walk-forward folds. "
                   "DMD adds value only if the whole B − A range is above zero.")
    st.subheader(f"Does waiting for {evaluate.PERSIST_K} days in a row help the volatility alert?")
    st.markdown(persistence_finding(f["persistence"]))
    if f["persistence"]:
        st.dataframe(persistence_table(f["persistence"], f.get("chance")))
        st.caption("Same thresholds as the volatility spike model; brackets show 95% ranges.")
        st.caption(CHANCE_CAPTION)


def history_tables(
    returns: pd.DataFrame, cfg: evaluate.WalkForwardConfig, spec: labels.LabelSpec,
    lab: pd.DataFrame, preds: dict[str, pd.DataFrame], end: date = DEFAULT_END,
) -> dict[str, pd.DataFrame | None]:
    """evaluate's episode table and exploratory regime breakdown, using only days up to ``end``.

    The cut is :func:`performance_cut`, so later days cannot change either table.
    """
    perf = performance_cut(returns, cfg, spec, lab, preds, end=end)
    returns, lab, preds = perf["returns"], perf["labels"], perf["preds"]
    if not preds or any(p.empty for p in preds.values()):
        return {"episodes": None, "regimes": None}
    episodes = evaluate.episode_table(preds, lab["onset"])
    try:
        regimes = evaluate.regime_breakdown(
            preds, lab["target"], labels.realized_vol(returns[spec.reference_symbol], cfg.vol_window), end=end
        )
    except ValueError:
        regimes = None
    return {"episodes": episodes, "regimes": regimes}


def episode_view(table: pd.DataFrame) -> pd.DataFrame:
    """:func:`evaluate.episode_table` with readable column names: the onset, then per model."""
    cols = {"onset": "Onset"}
    for m, name in MODEL_NAMES.items():
        cols[f"{m} warned"] = f"{name}: warned?"
        cols[f"{m} first alert"] = f"{name}: first alert"
    return table[[c for c in cols if c in table]].rename(columns=cols).rename_axis("Episode")


def regime_view(table: pd.DataFrame) -> pd.DataFrame:
    """:func:`evaluate.format_regimes` with readable column names."""
    models = [m for m in MODEL_NAMES if f"{m} auc" in table]
    cols = {f"{m} AUC": f"{MODEL_NAMES[m]} AUC" for m in models}
    a, b = evaluate.REGIME_PAIR
    cols[f"{a} - {b}"] = f"{MODEL_NAMES[a]} minus {MODEL_NAMES[b]} (AUC)"
    cols.update(days="Days", positives="Days before a shift")
    return evaluate.format_regimes(table, models).rename(columns=cols).rename_axis("Market condition")


PERF_CAPTION = (f"Performance uses data through {DEFAULT_END.isoformat()}; "
                f"{DEFAULT_END.year + 1} is locked for the planned holdout check.")
EPISODE_CAPTION = ("Did each model alert in the 20 trading days before each fixed past episode? "
                   f"Out-of-sample only. Uses only days up to {DEFAULT_END.isoformat()}, the same cut as the "
                   "evaluation; later days never change this table.")
REGIME_CAPTION = ("EXPLORATORY: not pre-registered; every bucket is shown; do not draw conclusions from "
                  "one bucket. Out-of-sample days split by 20-day SPY volatility, with cut points set on "
                  "earlier data only. AUC with its 95% range in brackets. "
                  f"Uses only days up to {DEFAULT_END.isoformat()}.")


def show_history(result: dict[str, Any]) -> None:
    st.subheader("Past stress episodes")
    st.caption(EPISODE_CAPTION)
    if result.get("episodes") is None:
        st.info("Not enough out-of-sample history up to the cut-off date yet.")
    else:
        st.dataframe(episode_view(result["episodes"]))
    st.subheader("By market condition (exploratory)")
    st.caption(REGIME_CAPTION)
    if result.get("regimes") is None:
        st.info("Not enough out-of-sample history up to the cut-off date yet.")
    else:
        st.dataframe(regime_view(result["regimes"]))


# The News test tab shows progress only. These queries count rows and read timestamps; they never read
# a score column, and tests/test_app.py fails if one appears here.
NEWS_COUNTS_SQL = """
    SELECT count(*) AS collected,
           count(*) FILTER (WHERE scored) AS scored,
           count(*) FILTER (WHERE failed AND NOT scored) AS failed,
           count(*) FILTER (WHERE NOT scored AND NOT failed) AS waiting
    FROM (SELECT EXISTS (SELECT 1 FROM sentiment_signals s WHERE s.article_id = n.article_id
                         AND s.model = ? AND s.prompt_version = ?) AS scored,
                 EXISTS (SELECT 1 FROM llm_failures f WHERE f.article_id = n.article_id
                         AND f.model = ? AND f.prompt_version = ?) AS failed
          FROM news_events n WHERE n.source = ? AND n.ingested_at >= ?)
"""
# Each headline's time and state, with the same state order as narrative.load_data, but no score.
NEWS_STATE_SQL = """
    SELECT n.article_id,
           greatest(n.published_at, n.ingested_at) + to_minutes(?) AS available_at,
           CASE WHEN EXISTS (SELECT 1 FROM sentiment_signals s WHERE s.article_id = n.article_id
                             AND s.model = ? AND s.prompt_version = ?) THEN 'scored'
                WHEN EXISTS (SELECT 1 FROM llm_failures f WHERE f.article_id = n.article_id
                             AND f.model = ? AND f.prompt_version = ?) THEN 'failed'
                ELSE 'waiting' END AS state
    FROM news_events n
    WHERE n.source = ? AND n.ingested_at >= ?
    ORDER BY available_at, n.article_id
"""
# Whether a look was recorded, and when. Its results stay in runs.metrics_json and are not read here.
LOOK_RECORDED_SQL = """
    SELECT finished_at FROM runs WHERE kind = ? AND status = 'ok'
      AND json_extract_string(config_json, '$.plan_fingerprint') = ?
      AND CAST(json_extract(config_json, '$.look') AS INTEGER) = ?
    ORDER BY started_at LIMIT 1
"""


@st.cache_data(show_spinner="Counting headlines…", max_entries=8)
def load_news_progress(db_path: str, modified: float, universe: tuple[str, ...],
                       plan: TestPlan = PLAN,
                       data_start: date = DEFAULT_DATA_START) -> dict[str, Any]:
    """Headline counts and each look's readiness, from ``narrative.readiness``. Never reads a score."""
    who = [plan.model, plan.prompt_version]
    con = db.connect(db_path, read_only=True)
    try:
        row = con.execute(NEWS_COUNTS_SQL, [*who, *who, gdelt.SOURCE, plan.test_start]).fetchone()
        headlines = con.execute(NEWS_STATE_SQL, [plan.embargo_minutes, *who, *who, gdelt.SOURCE,
                                                 plan.test_start]).df()
        returns = db.load_log_returns(con, universe, start=data_start)
        pending = []
        if not returns.empty:                # pending news files, counted as the CLI does
            end = min(returns.index[-1].to_pydatetime() + timedelta(days=1), db.utcnow())
            times = gdelt.batch_times(datetime.fromisoformat(plan.test_start).date(), end,
                                      plan.batch_hours_utc)
            pending = gdelt.pending_batches(con, times)
        recorded = [db.fetch_one(con, LOOK_RECORDED_SQL, [narrative.RUN_KIND, plan.fingerprint(), look])
                    for look in range(1, len(plan.looks) + 1)]
    finally:
        con.close()
    counts = dict(zip(["collected", "scored", "failed", "waiting"], map(int, row), strict=True))
    usable = not headlines.empty and labels.FROZEN_SPEC.reference_symbol in returns
    data = narrative.Data(returns, headlines, pending)
    looks = []
    for look, need in enumerate(plan.looks, start=1):
        status = narrative.readiness(data, look, plan) if usable else {"days_known": 0, "ready": False}
        rec = recorded[look - 1]
        looks.append({**status, "look": look, "days_needed": need,
                      "recorded": None if rec is None else {"finished_at": rec[0]},
                      "last_price": returns.index[-1] if len(returns) else None})
    return {"counts": counts, "looks": looks}


def show_news_progress(progress: dict[str, Any], plan: TestPlan = PLAN) -> None:
    c = progress["counts"]
    st.caption(f"Headlines since {plan.test_start}, scored by `{plan.model}` with prompt "
               f"`{plan.prompt_version}`.")
    cols = st.columns(4)
    for col, (key, label) in zip(cols, [("collected", "Collected"), ("scored", "Scored"),
                                        ("failed", "Failed"), ("waiting", "Waiting")], strict=True):
        col.metric(label, f"{c[key]:,}", border=True)
    for lk in progress["looks"]:
        known, need = lk["days_known"], lk["days_needed"]
        st.progress(min(known / need, 1.0),
                    text=f"Look {lk['look']}: {known:,} of {need:,} test days with a known outcome")
        if lk["recorded"]:
            when = lk["recorded"]["finished_at"]
            on = f" on {when:%d %B %Y}" if when else ""
            st.caption(f"Look {lk['look']} has been recorded{on}. Its result is not shown here; read it "
                       f"with `make news-test LOOK={lk['look']}`.")
            continue
        if lk["ready"]:
            st.caption(f"Ready to run with `make news-test LOOK={lk['look']}`.")
            continue
        notes = []
        if lk.get("waiting") or lk.get("news_files_missing"):
            notes.append(f"Waiting for {lk['waiting']:,} headlines to be scored and "
                         f"{lk['news_files_missing']:,} news files, up to {lk['through']}.")
        if 0 < known < need and lk["last_price"] is not None:
            eta = lk["last_price"] + pd.offsets.BDay(need - known)
            notes.append(f"Enough days around {eta:%B %Y}, if news keeps arriving every trading day.")
        if notes:
            st.caption(" ".join(notes))


CHART_THEMES = {
    "Light": {"background": "#ffffff", "text": "#31333f", "grid": "#e6e9ef", "domain": "#bfc5d2"},
    "Dark": {"background": "#0e1117", "text": "#e6e6e6", "grid": "#262b36", "domain": "#4a5060"},
}
THEME_KEY = "chart_theme"


def themed(chart: alt.TopLevelMixin, name: str) -> alt.TopLevelMixin:
    """``chart`` with the light or dark colors applied to its background, axes and legend."""
    t = CHART_THEMES[name]
    return (chart.configure(background=t["background"])
            .configure_axis(labelColor=t["text"], titleColor=t["text"], gridColor=t["grid"],
                            domainColor=t["domain"], tickColor=t["domain"])
            .configure_legend(labelColor=t["text"], titleColor=t["text"])
            .configure_title(color=t["text"])
            .configure_view(stroke=None))


def show_chart(chart: alt.TopLevelMixin) -> None:
    """Draw ``chart`` in the theme picked in the sidebar (Light by default)."""
    name = st.session_state.get(THEME_KEY, "Light")
    st.altair_chart(themed(chart, name if name in CHART_THEMES else "Light"), theme=None)


def stress_spans(stress: pd.Series) -> pd.DataFrame:
    """Start and end date of each unbroken run of stress days."""
    days = stress.index.to_series()[stress]
    group = (~stress).cumsum()[stress]
    return days.groupby(group).agg(start="min", end="max").reset_index(drop=True)


def _line_chart(
    frame: pd.DataFrame, spans: pd.DataFrame, column: str, title: str, fmt: str, limit: str | None = None,
    height: int = 170, zero: bool = True,
) -> alt.LayerChart:
    """One series with stress periods shaded, an optional dashed limit, and a hover crosshair."""
    data = frame.rename_axis("date").reset_index()
    x = alt.X("date:T", title=None)
    y = alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format=fmt, tickCount=4), scale=alt.Scale(zero=zero))
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
    tips = [alt.Tooltip("date:T", title="Date"), alt.Tooltip(f"{column}:Q", title=title, format=fmt)]
    layers = [
        alt.Chart(spans).mark_rect(color="#888888", opacity=0.25).encode(x=alt.X("start:T", title=None),
                                                                         x2="end:T"),
        alt.Chart(data).mark_line(color="#338ced", strokeWidth=2).encode(x=x, y=y),
    ]
    if limit:
        tips.append(alt.Tooltip(f"{limit}:Q", title="Alert threshold", format=fmt))
        layers.append(alt.Chart(data).mark_line(color="#888888", strokeWidth=1.5, strokeDash=[5, 4],
                                                interpolate="step-after").encode(x=x, y=f"{limit}:Q"))
        last = data.dropna(subset=[limit]).tail(1)
        layers.append(alt.Chart(last).mark_text(text="alert line", color="#888888", align="left", dx=4)
                      .encode(x=x, y=f"{limit}:Q"))
    layers.append(alt.Chart(data).mark_rule(color="#888888").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.8), alt.value(0)), tooltip=tips
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height)


MODEL_HELP = {
    "vol_spike_20d": "How unusual SPY's 20-day volatility is compared with the past year.",
    "hankel_dmd_shift": "How unusual the change in the assets' joint movement, as fitted by DMD, "
                        "is compared with the past year.",
    "dmd_recon_error": "How unusual today's DMD fit error is compared with the past year.",
}
RESEARCH_TABS = ["Overview", "Warning models", "Research findings", "Volatility", "News test", "Health",
                 "Runs & data"]
log = logging.getLogger(__name__)
PLUGIN_GROUP = "regime_net.dashboard_tabs"   # installed packages may register an extra tab here


def _entry_points() -> list[Any]:
    return list(importlib.metadata.entry_points(group=PLUGIN_GROUP))


def load_plugin() -> Any:
    """The first extra-tab module registered under ``PLUGIN_GROUP``, or None if there is none.

    A plugin provides ``TAB_LABEL`` and ``show(db_path)``. Without one the dashboard shows the
    research tabs only.
    """
    for ep in _entry_points():
        try:
            return ep.load()
        except Exception:   # a broken plugin must never take down the research dashboard
            log.warning("could not load dashboard plugin %s", ep.name)
    return None


def tab_labels(plugin: Any) -> list[str]:
    """The research tabs, with a plugin's tab (if any) just before "Runs & data"."""
    return RESEARCH_TABS[:-1] + ([plugin.TAB_LABEL] if plugin else []) + RESEARCH_TABS[-1:]


PLUGIN = load_plugin()
TABS = tab_labels(PLUGIN)


def window_words(days: int) -> str:
    """``252`` -> ``1-year``, ``21`` -> ``21-day``: a trading-day window in plain words."""
    return f"{days // labels.TRADING_DAYS}-year" if days % labels.TRADING_DAYS == 0 else f"{days}-day"


def stress_rule(spec: labels.LabelSpec = labels.FROZEN_SPEC) -> str:
    """The stress rule in words, built from the frozen label spec so the text can't drift from it."""
    return (f"Stress means {spec.reference_symbol} is {-spec.drawdown_threshold:.0%} or more below its "
            f"{window_words(spec.drawdown_lookback)} high, or its {spec.vol_window}-day volatility is "
            f"{spec.vol_threshold:.0%} or more.")


def shift_rule(spec: labels.LabelSpec = labels.FROZEN_SPEC) -> str:
    """What counts as a shift into stress, and how far ahead the models look, from the frozen spec."""
    return (f"A shift is the first stress day after at least {spec.onset_cooldown} calm days. "
            f"The models try to warn of a shift within the next {spec.horizon} trading days.")


DB_BUSY_MARKERS = ("lock", "in use", "being used", "conflicting")


def db_is_busy(exc: BaseException) -> bool:
    """True when DuckDB could not open the file because another process holds it."""
    msg = str(exc).lower()
    return isinstance(exc, duckdb.IOException) and any(m in msg for m in DB_BUSY_MARKERS)


def show_db_busy(key: str) -> None:
    """Friendly notice plus a Retry button that reruns the page."""
    st.warning("The database is busy: another command (such as `make data`) is writing to it. "
               "Wait for it to finish, then press Retry.")
    if st.button("Retry", key=key):
        st.rerun()


def show_status(lab: pd.DataFrame, preds: dict[str, pd.DataFrame],
                spec: labels.LabelSpec = labels.FROZEN_SPEC) -> None:
    """Today's market state and each model's alert, as two rows of cards."""
    last = lab.iloc[-1]
    st.caption(f"Prices through {lab.index[-1]:%d %B %Y}. Run `make data` to update.")
    market = st.columns(3)
    market[0].metric(f"Market state ({spec.reference_symbol})", "Stress" if last["stress"] else "Calm",
                     border=True, help=f"{stress_rule(spec)} {shift_rule(spec)}")
    market[1].metric(f"Drop from {window_words(spec.drawdown_lookback)} high", f"{last['drawdown']:.1%}",
                     border=True, help=f"Stress starts at {spec.drawdown_threshold:.0%}.")
    market[2].metric(f"{spec.vol_window}-day volatility", f"{last['realized_vol']:.0%}", border=True,
                     help=f"Annualized. Stress starts at {spec.vol_threshold:.0%}.")
    models = st.columns(len(preds))
    for col, (name, p) in zip(models, preds.items(), strict=True):
        if p.empty:
            col.metric(MODEL_NAMES[name], "No data yet", border=True, help=MODEL_HELP[name])
            continue
        row = p.iloc[-1]
        col.metric(MODEL_NAMES[name], "Alert" if row["alert"] else "No alert", border=True,
                   help=f"{MODEL_HELP[name]} Today's score is {row['score']:.2f}; "
                        f"it alerts above {row['threshold']:.2f}.")


def show_metrics(metrics: dict[str, dict[str, float]], chance: pd.DataFrame | None = None) -> None:
    table = pd.DataFrame({
        MODEL_NAMES[name]: {
            "AUC (0.5 = chance)": f"{m['auc']:.2f} ({m['auc_lo']:.2f} to {m['auc_hi']:.2f})",
            "Alert days followed by a shift":
                f"{m['precision']:.1%} ({m['precision_lo']:.1%} to {m['precision_hi']:.1%})",
            "Days with an alert": f"{m['alert_rate']:.1%}",
            "Shifts caught": shifts_caught(name, m, chance),
        } for name, m in metrics.items()
    }).T
    st.dataframe(table)
    base = next(iter(metrics.values()))["base_rate"]
    st.caption(f"For comparison, {base:.1%} of all scored days were followed by a shift. "
               "Brackets show 95% ranges. With so few shifts, even those are rough.")
    if chance is not None:
        st.caption(CHANCE_CAPTION)


def _auc_scored(m: dict[str, float] | None) -> bool:
    """True when the AUC and its 95% range are all present and finite."""
    return m is not None and all(pd.notna(m.get(k)) for k in ("auc", "auc_lo", "auc_hi"))


def auc_verdict(m: dict[str, float] | None) -> str:
    """Plain-language caption for a model's AUC card, from its 95% range."""
    if not _auc_scored(m):
        return "Not enough data to score."
    rng = f"(range {m['auc_lo']:.2f}–{m['auc_hi']:.2f})"
    if m["auc_lo"] > 0.5:
        return f"✅ Better than a coin flip {rng}."
    if m["auc_hi"] < 0.5:
        return f"⚠️ Worse than a coin flip {rng}."
    return f"➖ Not clearly better than a coin flip {rng}."


def show_auc_cards(metrics: dict[str, dict[str, float]]) -> None:
    for col, (name, label) in zip(st.columns(3), MODEL_NAMES.items(), strict=True):
        m = metrics.get(name)
        value = f"AUC {m['auc']:.2f}" if _auc_scored(m) else "–"
        col.metric(label, value, border=True, help=MODEL_HELP[name])
        col.caption(auc_verdict(m))


def gain_verdict(name: str, m: dict[str, Any]) -> str:
    """``gain_pct`` is the percent lower loss than the baseline, so a range above 0 is better."""
    if name == volatility.BASELINE:
        return "Baseline"
    if m["gain_pct_lo"] > 0:
        return "✅ Better"
    if m["gain_pct_hi"] < 0:
        return "⚠️ Worse"
    return "➖ No clear difference"


def volatility_table(vol: dict[str, dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        FORECAST_NAMES[name]: {
            "Forecast loss (lower is better)": f"{m['qlike']:.3f}",
            "Improvement on baseline": "–" if name == volatility.BASELINE else
                f"{m['gain_pct']:.0f}% ({m['gain_pct_lo']:.0f}% to {m['gain_pct_hi']:.0f}%)",
            "Verdict": gain_verdict(name, m),
        } for name, m in vol.items()
    }).T.rename_axis("Forecast")


def _gain_chart(vol: dict[str, dict[str, Any]]) -> alt.LayerChart:
    """Each forecast's improvement on the baseline as a dot with its 95% range."""
    rows = pd.DataFrame([
        {"Forecast": FORECAST_NAMES[name], "gain": m["gain_pct"],
         "lo": m["gain_pct_lo"], "hi": m["gain_pct_hi"]}
        for name, m in vol.items() if name != volatility.BASELINE
    ])
    order = [FORECAST_NAMES[n] for n in FORECAST_NAMES if n in vol and n != volatility.BASELINE]
    y = alt.Y("Forecast:N", sort=order, title=None)
    x_title = "Improvement on baseline (%)"
    tips = [alt.Tooltip("Forecast:N"), alt.Tooltip("gain:Q", title="Improvement", format=".1f"),
            alt.Tooltip("lo:Q", title="95% low", format=".1f"),
            alt.Tooltip("hi:Q", title="95% high", format=".1f")]
    base = alt.Chart(rows)
    return alt.layer(
        alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#888888", strokeDash=[4, 3])
        .encode(x="zero:Q"),
        base.mark_rule(color="#888888", strokeWidth=2).encode(
            x=alt.X("lo:Q", title=x_title), x2="hi:Q", y=y, tooltip=tips),
        base.mark_point(filled=True, size=80, color="#338ced", opacity=1).encode(
            x=alt.X("gain:Q", title=x_title), y=y, tooltip=tips),
    ).properties(height=40 * len(rows) + 30)


def show_volatility(vol: dict[str, dict[str, Any]]) -> None:
    if not vol:
        st.info("Not enough price history yet to test volatility forecasts.")
        return
    st.markdown("**Does adding DMD improve the forecast?** Each dot shows how much lower the forecast "
                "loss is than the baseline's. Right of zero = better; the gray line is the 95% range.")
    if any(name != volatility.BASELINE for name in vol):
        show_chart(_gain_chart(vol))
    else:
        st.info("No DMD forecasts to compare yet.")
    st.dataframe(volatility_table(vol))
    m = next(iter(vol.values()))
    st.caption("Forecast loss (QLIKE) penalizes forecasts that miss actual volatility, especially ones "
               f"that are too low. {m['n_days']:,} days tested, about {m['n_separate_windows']} "
               "separate 20-day windows. Brackets show 95% ranges. A range that includes 0% means no "
               "clear difference.")


STATUS_ICONS = {"ok": "✅ ok", "failed": "❌ failed", "running": "⏳ running"}


def _when(ts: Any, fmt: str = "%d %b %Y") -> str:
    return "None yet" if ts is None or pd.isna(ts) else f"{pd.Timestamp(ts):{fmt}}"


def show_runs(fresh: dict[str, Any], runs: pd.DataFrame, today: date | None = None) -> None:
    """Data freshness cards, the last good run of each kind, and the 20 most recent runs."""
    st.subheader("Is the data up to date?")
    cards = st.columns(3)
    cards[0].metric("Last price date", _when(fresh["last_price"]), border=True,
                    help="Latest SPY daily bar in the database.")
    cards[1].metric("Last headline collected", _when(fresh["last_headline"]),
                    delta=f"{fresh['n_headlines']:,} headlines stored", delta_color="off", border=True,
                    help="Counts and times only; no news content or scores are shown.")
    cards[2].metric("Last news download", _when(fresh["last_download"], "%d %b %Y, %H:%M"), border=True)
    last = fresh["last_price"]
    if last is not None and not pd.isna(last):
        age = ((today or date.today()) - pd.Timestamp(last).date()).days
        if age > 4:
            st.warning(f"⚠️ Prices are {age} days old. Run `make data` to update.")
        else:
            st.success("✅ Prices are current.")

    st.subheader("Recent runs")
    st.caption("Last successful run of each kind, then the 20 most recent runs.")
    if runs.empty:
        st.info("No runs logged yet. Run `make evaluate` to create one.")
        return
    last_ok = fresh["last_ok"].rename(columns={"kind": "Kind", "last_ok": "Last successful run"})
    st.dataframe(last_ok, hide_index=True, column_config={
        "Last successful run": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})
    if fresh["failed_recent"]:
        st.error(f"{fresh['failed_recent']} of the last 20 runs failed.")
    table = pd.DataFrame({
        "Started": runs["started_at"], "Kind": runs["kind"], "Model": runs["model"],
        "Status": runs["status"].map(lambda s: STATUS_ICONS.get(s, s)),
        "Code version": runs["git_sha"].str[:7], "Test starts": runs["test_start"],
    })
    st.dataframe(table, hide_index=True, column_config={
        "Started": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
        "Test starts": st.column_config.DateColumn(),
    })


BACKUP_MAX_AGE = 7   # calendar days before the newest backup counts as old


def health_rows(s: freshness.Status, installed: bool) -> list[tuple[bool, str]]:
    """(ok, sentence) for each Health check, in the order shown."""
    rows = []
    if s.latest is None:
        rows.append((False, f"No price data could be read ({s.db_error or 'empty database'})."))
    elif s.behind == 0:
        rows.append((True, f"Prices are up to date (latest {s.latest:%d %b %Y})."))
    else:
        days = f"{s.behind} trading day{'s' if s.behind != 1 else ''}"
        rows.append((not s.stale, f"Prices are {days} behind (latest {s.latest:%d %b %Y})."))
    when = f" on {s.refreshed_at:%d %b %Y, %H:%M}" if s.refreshed_at else ""
    if s.exit_code is None:
        rows.append((False, "No scheduled refresh has recorded a result yet."))
    elif s.refresh_errored:
        rows.append((False, f"The last scheduled refresh{when} failed (exit code {s.exit_code}). "
                            "See the daily-refresh log."))
    else:
        rows.append((True, f"The last scheduled refresh{when} finished without errors."))
    schedule = launchagent.schedule_words()
    rows.append((True, f"The daily refresh is installed and runs {schedule}.") if installed else
                (False, f"The daily refresh is not installed. `make daily-refresh-install` runs it "
                        f"{schedule}."))
    rows.append((False, "The latest price day looks suspect: " + "; ".join(s.suspect) + ".") if s.suspect
                else (True, "The latest price day passed the data-quality checks."))
    n = len(s.suspect_recent)
    if n:
        dates = ", ".join(f"{d:%d %b}" for d, _ in s.suspect_recent)
        rows.append((False, f"{n} suspect price day{'s' if n != 1 else ''} in the last "
                            f"{freshness.SUSPECT_WINDOW} days: {dates}."))
    else:
        rows.append((True, f"No suspect price days in the last {freshness.SUSPECT_WINDOW} days."))
    if s.backup is None:
        rows.append((False, "No backup found yet."))
    else:
        age = (s.today - s.backup_date).days if s.backup_date else None
        made = f" ({s.backup_date:%d %b %Y})" if s.backup_date else ""
        rows.append((age is not None and age <= BACKUP_MAX_AGE, f"Newest backup: {s.backup}{made}."))
    return rows


def show_health(db_path: Path, home: Path | None = None, today: date | None = None) -> None:
    """Read-only checks of the refresh pipeline, one plain sentence each."""
    home = home or Path.home()
    s = freshness.status(db_path, today, home)
    st.subheader("Is the refresh pipeline healthy?")
    st.caption("Read-only checks. The daily refresh alerts on your Mac when prices fall more than "
               f"{freshness.MAX_BEHIND} trading days behind or the refresh fails.")
    for ok, text in health_rows(s, launchagent.plist_path(home).exists()):
        st.markdown(f"{'✅' if ok else '⚠️'} {text}")


def main() -> None:
    settings = Settings.from_env()
    st.set_page_config(page_title="Regime Narrative Net", layout="wide")
    st.title("Market Regime & Narrative Network")

    path = Path(settings.db_path)
    if not path.exists():
        st.info(f"No database at `{path}`. Run `make data` first.")
        return

    st.sidebar.markdown("**What is this?** A research dashboard that scores market stress from "
                        "prices with open, reproducible models. It is not trading advice.")
    period = st.sidebar.selectbox("Period shown", list(PERIODS), index=1)
    st.sidebar.radio("Chart theme", list(CHART_THEMES), key=THEME_KEY, horizontal=True,
                     help="Colors of the charts only. The page's own theme is set in Streamlit's settings.")
    with st.sidebar.form("dmd_window"):
        window = st.slider("DMD window (days)", 20, 250, 60, step=5)
        st.form_submit_button("Apply")
    st.sidebar.caption("Results are logged with 60 days. Choosing the window that scores best here "
                       "would be tuning on the test period.")
    cfg = evaluate.WalkForwardConfig(dmd_window=window, test_start=settings.eval_start)
    key = (str(path), path.stat().st_mtime, settings.universe, cfg, settings.data_start)
    try:
        today = load_today(*key)     # the Today box first: no metrics or chance levels needed
        if today is not None:
            show_today(today_summary(today["last_price"], today["preds"], date.today()),
                       today_chart(today["close"], today["alerts"]))
        result = None if today is None else load_analysis(*key)
    except duckdb.IOException as exc:
        if db_is_busy(exc):
            show_db_busy("retry_analysis")
        else:
            st.warning("The database is in use by another command. Reload this page when it finishes.")
        return
    if result is None:
        st.warning("The database has no SPY prices yet. Run `make data`.")
        return
    if not result["metrics"]:
        st.warning("Not enough price history to test the models with these settings.")
        return

    lab, preds = result["labels"], result["preds"]
    years = PERIODS[period]
    end = lab.index[-1]
    start = end - pd.DateOffset(years=years) if years else next(iter(preds.values())).index[0]
    shown = lab.loc[start:]
    spans = stress_spans(shown["stress"])
    spec = labels.FROZEN_SPEC
    overview,warnings, findings, vol, news, health, *plugin_tab, runs = st.tabs(TABS)

    with overview:
        st.markdown("This dashboard tracks whether the market is calm or under stress, and whether "
                    f"three early-warning models expect a shift into stress within {spec.horizon} "
                    "trading days. "
                    "Read the cards first, then the chart; the other tabs show how well each model "
                    "has done on data it never saw.")
        show_status(lab, preds)
        st.subheader(f"{spec.reference_symbol} drop from its {window_words(spec.drawdown_lookback)} high")
        st.caption(f"Gray bands mark stress. {stress_rule(spec)}")
        show_chart(_line_chart(shown[["drawdown"]], spans, "drawdown", "Drop", ".0%"))

    with warnings:
        st.subheader("Which model warns best?")
        st.caption("Each model was tested only on days it never saw. AUC measures how well its score "
                   "ranks days before a shift above other days: 0.5 = coin flip, 1.0 = perfect.")
        st.caption(PERF_CAPTION)
        show_auc_cards(result["metrics"])
        st.subheader("Details")
        show_metrics(result["metrics"], result.get("chance"))
        st.subheader("Scores over time")
        st.caption("Blue line: the model's score. Dashed gray line: its alert threshold, learned from "
                   "earlier data only. Gray bands: stress periods.")
        for i, (name, p) in enumerate(preds.items()):
            with st.expander(MODEL_NAMES[name], expanded=(i == 0)):
                show_chart(_line_chart(p.loc[start:, ["score", "threshold"]], spans,
                                            "score", "Score", ".2f", "threshold", height=200))
        show_history(result)

    with findings:
        st.markdown("Two pre-declared research questions, answered from the data in this database.")
        try:
            show_findings(load_findings(str(path), path.stat().st_mtime, settings.universe,
                                        settings.eval_start, data_start=settings.data_start))
        except duckdb.IOException as exc:
            if db_is_busy(exc):
                show_db_busy("retry_findings")
            else:
                st.warning("The database is in use by another command. Reload this page when it finishes.")

    with vol:
        st.subheader("Predicting SPY volatility over the next 20 days")
        st.caption(PERF_CAPTION)
        show_volatility(result["vol"])

    with news:
        st.markdown("Does negative news predict SPY volatility beyond a price-only model? The rules "
                    "were fixed in advance in `docs/TEST_PLAN.md`, so this tab shows progress only: "
                    "no news scores or results are shown here. Run `make news-test` for details.")
        try:
            show_news_progress(load_news_progress(str(path), path.stat().st_mtime, settings.universe,
                                                  data_start=settings.data_start))
        except duckdb.IOException as exc:
            if db_is_busy(exc):
                show_db_busy("retry_news")
            else:
                st.warning("The database is in use by another command. Reload this page when it finishes.")
        except duckdb.CatalogException:
            st.info("This database has no news tables yet. Run `make news` to collect headlines.")

    with health:
        show_health(path)

    if PLUGIN:
        with plugin_tab[0]:
            try:
                PLUGIN.show(path)
            except duckdb.IOException as exc:
                if db_is_busy(exc):
                    show_db_busy("retry_plugin")
                else:
                    st.warning("The database is in use by another command. "
                               "Reload this page when it finishes.")

    with runs:
        show_runs(result["fresh"], result["runs"])


if __name__ == "__main__":
    main()
