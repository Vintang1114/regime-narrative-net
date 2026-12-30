"""EXPLORATORY: do the warning models catch sudden crashes and slow grinds alike?

Rule, declared in ``docs/HOLDOUT_LOG.md`` (idea ``episode-speed``) before any output was seen:

* SPY level = ``exp(cumsum(log returns))``. Inside each episode of :data:`evaluate.EPISODES` (its
  trading days, first to last, inclusive) the drawdown on each day is the level over its running
  maximum since the episode's first trading day, minus 1. The trough is the first day with the most
  negative drawdown.
* ``"sudden"`` if the trough is at most :data:`SUDDEN_DAYS` (15) trading days after the episode's first
  trading day (offset 0..15), otherwise ``"slow"``.
* Per class: each model's episode warn rate from :func:`evaluate.episode_table` ("yes" over "yes" or
  "no"; episodes not in the test period are left out) and the median lead days over warned episodes
  (trading days from the model's first alert to the onset).

Only days up to :data:`holdout.DEFAULT_END` are used. There are only 4 episodes: nothing here is
evidence, and no strategy is built from it. Run with ``python -m regime_net.episodes``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, labels
from regime_net.config import Settings
from regime_net.evaluate import (
    EPISODES,
    PERSIST_BASE,
    PERSIST_MODEL,
    REPORTED,
    WalkForwardConfig,
    episode_table,
    model_scores,
    persistence_predictions,
    vol_spike_score,
    walk_forward,
)
from regime_net.holdout import DEFAULT_END, data_start_for

log = logging.getLogger(__name__)

IDEA_ID = "episode-speed"
DEFAULT_CFG = WalkForwardConfig()
SUDDEN_DAYS = 15
CLASSES = ("sudden", "slow")
LABEL = "EXPLORATORY: only 4 episodes; rule fixed in advance; no strategy from it."


# --------------------------------------------------------------------------- classification


def classify_episode(ref_returns: pd.Series, start: str, stop: str,
                     sudden_days: int = SUDDEN_DAYS) -> dict[str, Any]:
    """Trough offset, max drawdown and class (``sudden`` / ``slow``) of one episode.

    Returns ``speed = "no data"`` when the episode has no trading days in ``ref_returns``.
    """
    level = np.exp(ref_returns.fillna(0.0).cumsum())
    inside = level[(level.index >= pd.Timestamp(start)) & (level.index <= pd.Timestamp(stop))]
    episode = f"{start} to {stop}"
    if inside.empty:
        return {"episode": episode, "trough": "none", "trough_offset": None,
                "max_drawdown": float("nan"), "speed": "no data"}
    dd = inside / inside.cummax() - 1.0
    offset = int(np.argmin(dd.to_numpy()))      # first day with the most negative drawdown
    return {"episode": episode, "trough": dd.index[offset].date().isoformat(), "trough_offset": offset,
            "max_drawdown": float(dd.iloc[offset]),
            "speed": "sudden" if offset <= sudden_days else "slow"}


def classify_episodes(ref_returns: pd.Series, episodes: Sequence[tuple[str, str]] = EPISODES,
                      sudden_days: int = SUDDEN_DAYS) -> pd.DataFrame:
    return pd.DataFrame([classify_episode(ref_returns, a, b, sudden_days) for a, b in episodes]
                        ).set_index("episode")


# --------------------------------------------------------------------------- summary


def lead_days(table: pd.DataFrame, models: Sequence[str], trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Per episode and model: trading days from the first alert to the onset, for warned episodes only."""
    out = pd.DataFrame(index=table.index, columns=list(models), dtype=float)
    for ep, row in table.iterrows():
        for m in models:
            if row.get(f"{m} warned") != "yes":
                continue
            onset = trading_days.get_loc(pd.Timestamp(row["onset"]))
            first = trading_days.get_loc(pd.Timestamp(row[f"{m} first alert"]))
            out.loc[ep, m] = float(onset - first)
    return out


def speed_summary(table: pd.DataFrame, speeds: pd.DataFrame, models: Sequence[str],
                  trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per (class, model): episodes, episodes judged, warned, warn rate and median lead days."""
    leads = lead_days(table, models, trading_days)
    rows = []
    for cls in CLASSES:
        eps = speeds.index[speeds["speed"] == cls]
        for m in models:
            marks = table.loc[table.index.intersection(eps), f"{m} warned"]
            judged = marks.isin(["yes", "no"])
            warned = int((marks == "yes").sum())
            lead = leads.loc[marks.index[marks == "yes"], m].dropna()
            rows.append({
                "class": cls, "model": m, "n_episodes": len(eps), "n_judged": int(judged.sum()),
                "n_warned": warned,
                "warn_rate": warned / int(judged.sum()) if judged.any() else float("nan"),
                "median_lead_days": float(lead.median()) if len(lead) else float("nan"),
            })
    return pd.DataFrame(rows).set_index(["class", "model"])


# --------------------------------------------------------------------------- orchestration


def oos_predictions(returns: pd.DataFrame, lab: pd.DataFrame, cfg: WalkForwardConfig,
                    spec: labels.LabelSpec) -> dict[str, pd.DataFrame]:
    """Out-of-sample predictions for every model evaluate reports, built the same way evaluate does."""
    scores = model_scores(returns, cfg, spec.reference_symbol)
    preds: dict[str, pd.DataFrame] = {}
    for name, score in scores.items():
        preds[name], _ = walk_forward(score, lab["target"], spec.horizon, cfg.min_train, cfg.step,
                                      cfg.test_start)
        if name == PERSIST_BASE and not preds[name].empty:
            raw = vol_spike_score(returns[spec.reference_symbol], cfg.vol_window, cfg.score_lookback,
                                  cfg.score_min_periods)
            preds[PERSIST_MODEL] = persistence_predictions(raw, preds[name])
    return {m: preds[m] for m in REPORTED if m in preds}


def run_episodes(
    returns: pd.DataFrame,
    cfg: WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    end: date = DEFAULT_END,
    episodes: Sequence[tuple[str, str]] = EPISODES,
) -> dict[str, Any]:
    """The declared sudden-vs-slow breakdown on returns up to ``end`` (never past :data:`DEFAULT_END`)."""
    if end > DEFAULT_END:
        raise ValueError(f"end {end} is past {DEFAULT_END}; this analysis never reads the holdout")
    returns = returns.loc[returns.index <= pd.Timestamp(end)]
    if spec.reference_symbol not in returns:
        raise ValueError(f"reference symbol {spec.reference_symbol} not in returns")
    ref = returns[spec.reference_symbol]
    lab = labels.build_labels(ref, spec)
    preds = oos_predictions(returns, lab, cfg, spec)
    table = episode_table(preds, lab["onset"], episodes)
    speeds = classify_episodes(ref, episodes)
    models = list(preds)
    return {"idea": IDEA_ID, "end": end.isoformat(), "sudden_days": SUDDEN_DAYS, "speeds": speeds,
            "episodes": table, "leads": lead_days(table, models, lab.index),
            "summary": speed_summary(table, speeds, models, lab.index)}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.episodes",
                                     description="EXPLORATORY: warn rate and lead by sudden vs slow episode")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--delays", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=504)
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--test-start", type=date.fromisoformat, default=settings.eval_start)
    args = parser.parse_args(argv)
    cfg = WalkForwardConfig(min_train=args.min_train, step=args.step, test_start=args.test_start,
                            dmd_window=args.window, dmd_delays=args.delays)
    spec = labels.FROZEN_SPEC
    con = db.connect(args.db)
    try:
        returns = db.load_log_returns(con, settings.universe, start=data_start_for(IDEA_ID))
        if returns.empty:
            raise SystemExit("No prices in DB. Run `make data` first.")
        config = {"idea": IDEA_ID, "walk_forward": asdict(cfg), "label_spec": asdict(spec),
                  "label_fingerprint": spec.fingerprint(), "episodes": [list(e) for e in EPISODES],
                  "sudden_days": SUDDEN_DAYS, "universe": list(returns.columns),
                  "end": DEFAULT_END.isoformat(),
                  "first_data_date": returns.index.min().date().isoformat()}
        run_id = db.start_run(con, "episode_speed", config, test_start=cfg.test_start)
        try:
            res = run_episodes(returns, cfg, spec)
        except Exception:
            db.finish_run(con, run_id, {"idea": IDEA_ID}, status="failed")
            raise
        db.finish_run(con, run_id, {
            "idea": IDEA_ID,
            "speeds": res["speeds"].reset_index().to_dict(orient="records"),
            "summary": res["summary"].reset_index().to_dict(orient="records"),
        })
    finally:
        con.close()

    print(LABEL)
    print(f"Idea {IDEA_ID}: 'sudden' if SPY's max drawdown inside the episode is reached within "
          f"{SUDDEN_DAYS} trading days of its start; data to {DEFAULT_END}")
    print(res["speeds"].round(3).to_string())
    print("\nWarned (alert in the warning span up to the onset) and lead days, out-of-sample only")
    print(res["episodes"].to_string())
    print(res["leads"].to_string())
    print(f"\n{LABEL}")
    print("By class: warn rate = warned / judged; median lead over warned episodes")
    print(res["summary"].round(3).to_string())


if __name__ == "__main__":
    main()
