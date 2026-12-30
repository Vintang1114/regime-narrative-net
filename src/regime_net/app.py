"""Streamlit dashboard. Run with ``make app``.

Shows today's stress status, each model's score against its walk-forward alert threshold, and how
the models compare out of sample. It opens DuckDB read-only and never writes to ``runs``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from regime_net import db, evaluate, labels, volatility
from regime_net.config import Settings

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


@st.cache_data(show_spinner="Scoring models…", max_entries=8)
def load_analysis(
    db_path: str, modified: float, universe: tuple[str, ...], cfg: evaluate.WalkForwardConfig
) -> dict[str, Any] | None:
    """Labels, out-of-sample predictions and metrics. ``modified`` refreshes the cache on new data."""
    spec = labels.FROZEN_SPEC
    con = db.connect(db_path, read_only=True)
    try:
        returns = db.load_log_returns(con, universe)
        runs = con.execute(
            "SELECT started_at, kind, json_extract_string(config_json, '$.model') AS model, status, "
            "git_sha, test_start FROM runs ORDER BY started_at DESC LIMIT 20"
        ).df()
    finally:
        con.close()
    if returns.empty or spec.reference_symbol not in returns:
        return None
    lab = labels.build_labels(returns[spec.reference_symbol], spec)
    preds, metrics = {}, {}
    scores = evaluate.model_scores(returns, cfg, spec.reference_symbol)
    for name, score in scores.items():
        preds[name], _ = evaluate.walk_forward(
            score, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start
        )
        if len(preds[name]):
            metrics[name] = evaluate.score_predictions(preds[name], lab["onset"], spec.horizon)
    if len(metrics) == len(preds):
        evaluate.add_ranges(preds, metrics)
    vol = volatility.evaluate_signals(
        returns, volatility.dmd_signals(scores), volatility.vol_config(cfg), spec.reference_symbol
    )
    return {"labels": lab, "preds": preds, "metrics": metrics, "runs": runs, "vol": vol}


def stress_spans(stress: pd.Series) -> pd.DataFrame:
    """Start and end date of each unbroken run of stress days."""
    days = stress.index.to_series()[stress]
    group = (~stress).cumsum()[stress]
    return days.groupby(group).agg(start="min", end="max").reset_index(drop=True)


def _line_chart(
    frame: pd.DataFrame, spans: pd.DataFrame, column: str, title: str, fmt: str, limit: str | None = None
) -> alt.LayerChart:
    """One series with stress periods shaded, an optional dashed limit, and a hover crosshair."""
    data = frame.rename_axis("date").reset_index()
    x = alt.X("date:T", title=None)
    y = alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format=fmt, tickCount=4))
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
    layers.append(alt.Chart(data).mark_rule(color="#888888").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.8), alt.value(0)), tooltip=tips
    ).add_params(hover))
    return alt.layer(*layers).properties(height=170)


def show_status(lab: pd.DataFrame, preds: dict[str, pd.DataFrame]) -> None:
    last = lab.iloc[-1]
    st.caption(f"Prices through {lab.index[-1]:%d %B %Y}. Run `make data` to update.")
    cols = st.columns(2 + len(preds))
    cols[0].metric("Market state (SPY)", "Stress" if last["stress"] else "Calm")
    cols[1].metric("Drop from 1-year high", f"{last['drawdown']:.1%}")
    for col, (name, p) in zip(cols[2:], preds.items(), strict=True):
        row = p.iloc[-1]
        col.metric(MODEL_NAMES[name], "Alert" if row["alert"] else "No alert",
                   help=f"Score {row['score']:.2f}, alert threshold {row['threshold']:.2f}")


def show_metrics(metrics: dict[str, dict[str, float]]) -> None:
    table = pd.DataFrame({
        MODEL_NAMES[name]: {
            "AUC (0.5 = chance)": f"{m['auc']:.2f} ({m['auc_lo']:.2f} to {m['auc_hi']:.2f})",
            "Alert days followed by a shift":
                f"{m['precision']:.1%} ({m['precision_lo']:.1%} to {m['precision_hi']:.1%})",
            "Days with an alert": f"{m['alert_rate']:.1%}",
            "Shifts caught": f"{m['event_recall'] * m['n_events']:.0f} of {m['n_events']}"
                             if m["n_events"] else "none in period",
        } for name, m in metrics.items()
    }).T
    st.dataframe(table)
    base = next(iter(metrics.values()))["base_rate"]
    st.caption(f"For comparison, {base:.1%} of all scored days were followed by a shift. "
               "Brackets show 95% ranges. With so few shifts, even those are rough.")


def show_volatility(vol: dict[str, dict[str, Any]]) -> None:
    if not vol:
        st.info("Not enough price history yet to test volatility forecasts.")
        return
    table = pd.DataFrame({
        FORECAST_NAMES[name]: {
            "Forecast loss (lower is better)": f"{m['qlike']:.3f}",
            "Improvement on baseline": "–" if name == volatility.BASELINE else
                f"{m['gain_pct']:.0f}% ({m['gain_pct_lo']:.0f}% to {m['gain_pct_hi']:.0f}%)",
        } for name, m in vol.items()
    }).T
    st.dataframe(table)
    m = next(iter(vol.values()))
    st.caption(f"{m['n_days']:,} days tested, about {m['n_separate_windows']} separate 20-day windows. "
               "Brackets show 95% ranges. A range that includes 0% means no clear difference.")


def main() -> None:
    settings = Settings.from_env()
    st.set_page_config(page_title="Regime Narrative Net", layout="wide")
    st.title("Market Regime & Narrative Network")

    path = Path(settings.db_path)
    if not path.exists():
        st.info(f"No database at `{path}`. Run `make data` first.")
        return

    period = st.sidebar.selectbox("Period shown", list(PERIODS), index=1)
    window = st.sidebar.slider("DMD window (days)", 20, 250, 60, step=5)
    st.sidebar.caption("Results are logged with 60 days. Choosing the window that scores best here "
                       "would be tuning on the test period.")
    cfg = evaluate.WalkForwardConfig(dmd_window=window, test_start=settings.eval_start)
    try:
        result = load_analysis(str(path), path.stat().st_mtime, settings.universe, cfg)
    except duckdb.IOException:
        st.warning("The database is in use by another command. Reload this page when it finishes.")
        return
    if result is None:
        st.warning("The database has no SPY prices yet. Run `make data`.")
        return
    if not result["metrics"]:
        st.warning("Not enough price history to test the models with these settings.")
        return

    lab, preds = result["labels"], result["preds"]
    show_status(lab, preds)

    years = PERIODS[period]
    end = lab.index[-1]
    start = end - pd.DateOffset(years=years) if years else next(iter(preds.values())).index[0]
    shown = lab.loc[start:]
    spans = stress_spans(shown["stress"])

    st.subheader("SPY drop from its 1-year high")
    st.caption("Gray bands mark stress: a drop of 10% or more, or 21-day volatility of 30% or more.")
    st.altair_chart(_line_chart(shown[["drawdown"]], spans, "drawdown", "Drop", ".0%"))

    st.subheader("Warning scores")
    st.caption("A model raises an alert when its score is above the dashed line, "
               "which is learned from earlier data only.")
    for name, p in preds.items():
        st.markdown(f"**{MODEL_NAMES[name]}**")
        st.altair_chart(_line_chart(p.loc[start:, ["score", "threshold"]], spans,
                                    "score", "Score", ".1f", "threshold"))

    st.subheader("Predicting market shifts")
    show_metrics(result["metrics"])
    st.subheader("Predicting SPY volatility over the next 20 days")
    show_volatility(result["vol"])
    with st.expander("Logged runs"):
        st.dataframe(result["runs"], hide_index=True)


if __name__ == "__main__":
    main()
