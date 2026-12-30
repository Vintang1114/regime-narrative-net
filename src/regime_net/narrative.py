"""The news signal, and the test described in ``docs/TEST_PLAN.md``.

``python -m regime_net.narrative`` shows progress only. ``--look 1`` or ``--look 2`` runs a planned look,
and refuses while any headline that look depends on is still unscored, so there are no early results.
A finished look is stored in ``runs`` and shown again from there instead of being recomputed.

Each trading day ``t`` runs until 21:00 UTC. A headline belongs to the first trading day whose cutoff is
at or after the moment it became available, so weekend news counts toward Monday.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_net import db, gdelt, labels, uncertainty, volatility
from regime_net.config import Settings
from regime_net.test_plan import PLAN, TestPlan

log = logging.getLogger(__name__)

RUN_KIND = "narrative_test"
NEWS_MODEL = "vol_har+news"


class NotReadyError(RuntimeError):
    """The look cannot run yet, because days, news files or scores are missing."""


@dataclass(frozen=True)
class Data:
    """Everything a look needs, read from the database in one go."""

    returns: pd.DataFrame
    # Columns article_id, available_at, value and state ('scored', 'failed' or 'waiting').
    headlines: pd.DataFrame
    pending_batches: list[datetime]


# --------------------------------------------------------------------------- signal


def assign_days(available_at: pd.Series, trading_days: pd.DatetimeIndex, cutoff_utc: str) -> np.ndarray:
    """Position of the trading day each headline belongs to; ``len(trading_days)`` if none yet."""
    hours, minutes = map(int, cutoff_utc.split(":"))
    cutoffs = trading_days.to_numpy("datetime64[ns]") + np.timedelta64(hours * 60 + minutes, "m")
    return np.searchsorted(cutoffs, available_at.to_numpy("datetime64[ns]"), side="left")


def news_signal(headlines: pd.DataFrame, trading_days: pd.DatetimeIndex, plan: TestPlan = PLAN) -> pd.Series:
    """Average daily ``relevance x (-sentiment)`` over the last few trading days, from the test start.

    ``headlines`` needs ``available_at`` and ``value``. Days with no headlines are skipped; if none of
    the days in the window has any, the signal is missing for that day.
    """
    pos = assign_days(headlines["available_at"], trading_days, plan.daily_cutoff_utc)
    daily = headlines["value"].groupby(pos).mean().reindex(range(len(trading_days)))
    daily.index = trading_days
    daily = daily.loc[pd.Timestamp(plan.test_start):]
    return daily.rolling(plan.smoothing_days, min_periods=1).mean().dropna().rename("news")


# --------------------------------------------------------------------------- data


def load_data(path: str | Path, universe: Sequence[str], plan: TestPlan = PLAN) -> Data:
    """Read prices, headlines and scores, holding the database only briefly."""
    con = db.open_for_writing(path)          # waits its turn if headlines are being scored
    try:
        returns = db.load_log_returns(con, universe)
        headlines = con.execute(
            """
            SELECT n.article_id,
                   greatest(n.published_at, n.ingested_at) + to_minutes(?) AS available_at,
                   CASE WHEN s.article_id IS NOT NULL THEN 'scored'
                        WHEN f.article_id IS NOT NULL THEN 'failed' ELSE 'waiting' END AS state,
                   s.value
            FROM news_events n
            LEFT JOIN (SELECT article_id, any_value(regime_relevance * -sentiment) AS value
                       FROM sentiment_signals WHERE model = ? AND prompt_version = ?
                       GROUP BY article_id) s USING (article_id)
            LEFT JOIN (SELECT article_id FROM llm_failures
                       WHERE model = ? AND prompt_version = ?) f USING (article_id)
            WHERE n.source = ? AND n.ingested_at >= ?
            ORDER BY available_at, n.article_id
            """,
            [plan.embargo_minutes, plan.model, plan.prompt_version, plan.model, plan.prompt_version,
             gdelt.SOURCE, plan.test_start],
        ).df()
        if returns.empty:
            pending = []
        else:
            end = min(returns.index[-1].to_pydatetime() + timedelta(days=1), db.utcnow())
            times = gdelt.batch_times(datetime.fromisoformat(plan.test_start).date(), end,
                                      plan.batch_hours_utc)
            pending = gdelt.pending_batches(con, times)
    finally:
        con.close()
    return Data(returns, headlines, pending)


# --------------------------------------------------------------------------- looks


def _targets(data: Data) -> tuple[pd.Series, pd.Series, volatility.VolConfig]:
    ref = data.returns[labels.FROZEN_SPEC.reference_symbol]
    cfg = volatility.VolConfig()
    return volatility.future_log_variance(ref, cfg.horizon), volatility.har_forecast(ref, cfg), cfg


def look_days(data: Data, look: int, plan: TestPlan = PLAN) -> pd.DatetimeIndex:
    """The first ``plan.looks[look - 1]`` test days: those with a signal, a forecast and an outcome.

    Which days count depends only on whether headlines exist, never on their scores.
    """
    actual, har, _ = _targets(data)
    usable = data.headlines[data.headlines["state"] != "failed"].assign(value=0.0)
    has_signal = news_signal(usable, data.returns.index, plan).index
    known = pd.concat([actual, har], axis=1, join="inner").dropna().index
    return known.intersection(has_signal)[:plan.looks[look - 1]]


def readiness(data: Data, look: int, plan: TestPlan = PLAN) -> dict[str, Any]:
    """What a look still needs. Contains counts only, never anything computed from scores."""
    need = plan.looks[look - 1]
    days = look_days(data, look, plan)
    through = days[-1] if len(days) else pd.Timestamp(plan.test_start)
    pos = assign_days(data.headlines["available_at"], data.returns.index, plan.daily_cutoff_utc)
    used = data.headlines[pos <= data.returns.index.searchsorted(through)]
    counts = used["state"].value_counts()
    hours, minutes = map(int, plan.daily_cutoff_utc.split(":"))
    cutoff = through + pd.Timedelta(hours=hours, minutes=minutes)
    files = sum(t + timedelta(minutes=plan.embargo_minutes) <= cutoff for t in data.pending_batches)
    out = {"look": look, "days_needed": need, "days_known": len(days), "through": through.date(),
           "scored": int(counts.get("scored", 0)), "failed": int(counts.get("failed", 0)),
           "waiting": int(counts.get("waiting", 0)), "news_files_missing": files}
    out["ready"] = len(days) == need and not out["waiting"] and not files
    return out


def _verdict(lo: float, hi: float, last_look: bool) -> str:
    if lo > 0:
        return "news helps"
    if hi < 0:
        return "news points the wrong way"
    return "inconclusive" if last_look else "no conclusion yet; wait for the next look"


def _onset_cases(data: Data, signal: pd.Series, horizon: int) -> list[dict[str, Any]]:
    """For each regime-shift onset: how high was the signal in the days before, compared with all days?"""
    onset = labels.build_labels(data.returns[labels.FROZEN_SPEC.reference_symbol])["onset"]
    cases = []
    for pos in np.flatnonzero(onset.to_numpy()):
        day = onset.index[pos]
        before = signal.reindex(onset.index[max(pos - horizon, 0):pos]).dropna()
        if signal.index[0] < day <= signal.index[-1] and len(before):
            cases.append({"onset": str(day.date()), "days_before": len(before),
                          "average_percentile": float(100 * signal.rank(pct=True).loc[before.index].mean())})
    return cases


def run_look(data: Data, look: int, plan: TestPlan = PLAN) -> dict[str, Any]:
    """Run one planned look. Raises :class:`NotReadyError` if anything it needs is missing."""
    status = readiness(data, look, plan)
    if not status["ready"]:
        raise NotReadyError(describe(status))
    days = look_days(data, look, plan)
    scored = data.headlines[data.headlines["state"] == "scored"]
    signal = news_signal(scored, data.returns.index, plan).reindex(days)
    actual, har, cfg = _targets(data)

    main = volatility.signal_test(har, actual, signal, level=plan.range_level)
    forecasts = {volatility.BASELINE: har,
                 NEWS_MODEL: volatility.add_feature(har, actual, signal, cfg)}
    secondary = volatility.compare(actual, forecasts, cfg).get(NEWS_MODEL, {})
    return {
        "look": look, "plan": plan.version, "plan_fingerprint": plan.fingerprint(),
        "verdict": _verdict(main["corr_lo"], main["corr_hi"], look == len(plan.looks)),
        **main, "range_level": plan.range_level,
        "first_day": days[0], "last_day": days[-1],
        "headlines_scored": status["scored"], "headlines_left_out": status["failed"],
        "secondary_forecast": secondary, "secondary_onsets": _onset_cases(data, signal, plan.horizon_days),
    }


def stored_look(con, look: int, plan: TestPlan = PLAN) -> dict[str, Any] | None:
    """The first recorded result of this look under this exact plan, if there is one."""
    row = db.fetch_one(
        con,
        "SELECT metrics_json, git_sha, finished_at FROM runs WHERE kind = ? AND status = 'ok' "
        "AND json_extract_string(config_json, '$.plan_fingerprint') = ? "
        "AND CAST(json_extract(config_json, '$.look') AS INTEGER) = ? ORDER BY started_at LIMIT 1",
        [RUN_KIND, plan.fingerprint(), look])
    return None if row is None else {**json.loads(row[0]), "git_sha": row[1], "finished_at": row[2]}


# --------------------------------------------------------------------------- CLI


def describe(s: dict[str, Any]) -> str:
    if s["ready"]:
        return f"Look {s['look']}: ready ({s['days_needed']} test days, through {s['through']})."
    needs = []
    if s["days_known"] < s["days_needed"]:
        needs.append(f"{s['days_needed'] - s['days_known']} more test days with a known outcome")
    if s["news_files_missing"]:
        needs.append(f"{s['news_files_missing']} news files (run: make news)")
    if s["waiting"]:
        needs.append(f"{s['waiting']:,} headlines to be scored ({s['scored']:,} done)")
    return f"Look {s['look']}: not ready. Still needs {'; '.join(needs)}."


def report(r: dict[str, Any]) -> str:
    lines = [
        f"Look {r['look']} of test plan {r['plan']}: {r['verdict'].upper()}",
        f"Correlation of news signal with the baseline's errors: {r['corr']:+.2f} "
        f"({100 * r['range_level']:g}% range {r['corr_lo']:+.2f} to {r['corr_hi']:+.2f})",
        f"{r['n_days']} test days, {str(r['first_day'])[:10]} to {str(r['last_day'])[:10]}; "
        f"{r['headlines_scored']:,} headlines scored, {r['headlines_left_out']} left out",
        "", "Secondary results (these cannot change the verdict)",
    ]
    if r["secondary_forecast"]:
        f = r["secondary_forecast"]
        lines.append(f"Forecast loss vs. baseline when news is added: {f['gain_pct']:+.1f}% better "
                     f"(95% range {f['gain_pct_lo']:+.1f}% to {f['gain_pct_hi']:+.1f}%), {f['n_days']} days")
    for c in r["secondary_onsets"]:
        lines.append(f"Before the {c['onset']} shift, the signal averaged percentile "
                     f"{c['average_percentile']:.0f} (50 is typical)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, plan: TestPlan = PLAN) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-news-test", description=__doc__.split("\n\n")[0])
    parser.add_argument("--look", type=int, choices=range(1, len(plan.looks) + 1),
                        help="run this planned look; without it, only progress is shown")
    parser.add_argument("--rerun", action="store_true",
                        help="recompute a finished look after a bug fix; the first result is kept")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)

    if args.look and not args.rerun:
        con = db.open_for_writing(args.db)
        try:
            done = stored_look(con, args.look, plan)
        finally:
            con.close()
        if done:
            print(f"Recorded {str(done['finished_at'])[:16]} UTC, commit {done['git_sha']}\n{report(done)}")
            return

    data = load_data(args.db, settings.universe, plan)
    if data.returns.empty:
        raise SystemExit("No prices in the database. Run `make data` first.")
    if not args.look:
        for look in range(1, len(plan.looks) + 1):
            print(describe(readiness(data, look, plan)))
        return
    try:
        result = run_look(data, args.look, plan)
    except NotReadyError as exc:
        raise SystemExit(str(exc)) from None
    config = {"look": args.look, "plan_fingerprint": plan.fingerprint(), "plan": asdict(plan),
              "resamples": uncertainty.N_RESAMPLES, "rerun": args.rerun}
    con = db.open_for_writing(args.db)
    try:
        run_id = db.start_run(con, RUN_KIND, config, test_start=result["first_day"])
        db.finish_run(con, run_id, result)
    finally:
        con.close()
    print(report(result))


if __name__ == "__main__":
    main()
