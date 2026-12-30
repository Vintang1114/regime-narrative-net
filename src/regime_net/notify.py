"""Mac notifications when a warning model newly turns on. Research signal, not advice.

Run with ``make notify`` (or ``python -m regime_net.notify [--dry-run]``). It also runs at the end of
``regime-ingest prices`` when ``REGIME_NOTIFY=1``.

* Each model in :data:`regime_net.evaluate.REPORTED` is scored and thresholded exactly as the
  dashboard's status cards do it: :func:`evaluate.model_scores` and :func:`evaluate.walk_forward`
  (plus :func:`evaluate.persistence_predictions` for the persistence variant). Nothing new is fitted.
* A model "newly turns on" when it alerts on the latest DB date but not on the trading day before.
* ``notify_state.json`` next to the DB records every (model, date) already sent, so the same alert
  is never sent twice. ``--dry-run`` prints the messages and neither sends nor records them.
* Notifications go through ``osascript`` on macOS only; elsewhere :func:`send` does nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from regime_net import db, evaluate, labels
from regime_net.config import DEFAULT_DATA_START, Settings

log = logging.getLogger(__name__)

STATE_FILE = "notify_state.json"
TITLE = "Regime research alert"
DISCLAIMER = "Research signal, not advice."
MAX_STATE_KEYS = 500   # oldest keys are dropped past this; dates only move forward
DEFAULT_CFG = evaluate.WalkForwardConfig()   # the defaults `make evaluate` and the dashboard use


@dataclass(frozen=True)
class ModelAlert:
    model: str
    date: str          # latest DB date, ISO
    prev_date: str     # trading day before it, ISO
    on_today: bool
    on_prev: bool
    score: float
    threshold: float


# --------------------------------------------------------------------------- alerts


def predictions(
    returns: pd.DataFrame,
    cfg: evaluate.WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
) -> dict[str, pd.DataFrame]:
    """Out-of-sample predictions for every model in ``REPORTED``, built with evaluate's own functions."""
    ref = returns[spec.reference_symbol]
    lab = labels.build_labels(ref, spec)
    preds: dict[str, pd.DataFrame] = {}
    for name, score in evaluate.model_scores(returns, cfg, spec.reference_symbol).items():
        preds[name], _ = evaluate.walk_forward(
            score, lab["target"], spec.horizon, cfg.min_train, cfg.step, cfg.test_start)
    base = preds.get(evaluate.PERSIST_BASE)
    if base is not None and not base.empty:
        raw = evaluate.vol_spike_score(ref, cfg.vol_window, cfg.score_lookback, cfg.score_min_periods)
        preds[evaluate.PERSIST_MODEL] = evaluate.persistence_predictions(raw, base)
    return {name: preds[name] for name in evaluate.REPORTED if name in preds}


def alerts_from_predictions(preds: dict[str, pd.DataFrame]) -> list[ModelAlert]:
    """Alert state on the last two prediction days of each model (models with < 2 days are skipped)."""
    out = []
    for name in evaluate.REPORTED:
        p = preds.get(name)
        if p is None or len(p) < 2:
            continue
        prev, today = p.iloc[-2], p.iloc[-1]
        out.append(ModelAlert(
            model=name, date=p.index[-1].date().isoformat(), prev_date=p.index[-2].date().isoformat(),
            on_today=bool(today["alert"]), on_prev=bool(prev["alert"]),
            score=float(today["score"]), threshold=float(today["threshold"]),
        ))
    return out


def alerts_today(
    db_path: str | Path,
    universe: Sequence[str] | None = None,
    cfg: evaluate.WalkForwardConfig = DEFAULT_CFG,
    spec: labels.LabelSpec = labels.FROZEN_SPEC,
    data_start: date = DEFAULT_DATA_START,
) -> list[ModelAlert]:
    """For each reported model, whether it alerts on the latest DB date and on the trading day before."""
    con = db.connect(db_path, read_only=True)
    try:
        row = db.fetch_one(con, "SELECT count(*) FROM prices")
        if not row or not row[0]:
            return []
        returns = db.load_log_returns(con, universe, start=data_start)
    finally:
        con.close()
    if returns.empty or spec.reference_symbol not in returns:
        return []
    return alerts_from_predictions(predictions(returns, cfg, spec))


def new_alerts(alerts: Iterable[ModelAlert]) -> list[ModelAlert]:
    """Models that are on today but were off on the previous trading day."""
    return [a for a in alerts if a.on_today and not a.on_prev]


def message(alert: ModelAlert) -> str:
    return f"{alert.model} turned on ({alert.date}). {DISCLAIMER}"


# --------------------------------------------------------------------------- sending


def applescript_string(text: str) -> str:
    """``text`` as a quoted AppleScript string literal: backslashes and quotes escaped, no line breaks."""
    flat = " ".join(str(text).split())
    return '"' + flat.replace("\\", "\\\\").replace('"', '\\"') + '"'


def send(title: str, message: str) -> bool:
    """Post a macOS notification. Does nothing (returns False) on other systems or if osascript fails."""
    if sys.platform != "darwin":
        return False
    script = f"display notification {applescript_string(message)} with title {applescript_string(title)}"
    try:
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                                timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("notification not sent: %s", e)
        return False
    if result.returncode != 0:
        log.warning("notification not sent: osascript exited %d", result.returncode)
        return False
    return True


# --------------------------------------------------------------------------- state


def state_path(db_path: str | Path) -> Path:
    return Path(db_path).resolve().parent / STATE_FILE


def _key(alert: ModelAlert) -> str:
    return f"{alert.model}|{alert.date}"


def load_state(path: Path) -> list[str]:
    try:
        sent = json.loads(path.read_text(encoding="utf-8")).get("sent", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [s for s in sent if isinstance(s, str)] if isinstance(sent, list) else []


def save_state(path: Path, sent: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"sent": sent[-MAX_STATE_KEYS:]}, indent=1), encoding="utf-8")
    tmp.replace(path)


def notify_new(
    alerts: Iterable[ModelAlert],
    state_file: Path,
    *,
    dry_run: bool = False,
    sender: Callable[[str, str], bool] = send,
) -> list[str]:
    """Send one notification per new alert not yet in ``state_file``. Returns the messages."""
    sent = load_state(state_file)
    done = set(sent)
    messages = []
    for alert in new_alerts(alerts):
        if _key(alert) in done:
            continue
        msg = message(alert)
        messages.append(msg)
        if dry_run:
            continue
        if sender(TITLE, msg):   # a failed send is retried on the next run
            sent.append(_key(alert))
            done.add(_key(alert))
    if not dry_run and len(sent) > len(load_state(state_file)):
        save_state(state_file, sent)
    return messages


def run(db_path: str | Path, universe: Sequence[str] | None = None, *, dry_run: bool = False,
        sender: Callable[[str, str], bool] = send,
        data_start: date = DEFAULT_DATA_START) -> list[str]:
    """Score the DB and notify about models that newly turned on. Returns the messages."""
    alerts = alerts_today(db_path, universe, data_start=data_start)
    return notify_new(alerts, state_path(db_path), dry_run=dry_run, sender=sender)


def run_safely(db_path: str | Path, universe: Sequence[str] | None = None,
               data_start: date = DEFAULT_DATA_START) -> None:
    """:func:`run` for the ingest hook: every error is logged, never raised."""
    try:
        for msg in run(db_path, universe, data_start=data_start):
            log.info("notified: %s", msg)
    except Exception as e:  # noqa: BLE001 - a notification must never fail the ingest
        log.warning("notify skipped: %s", e)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-notify", description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--dry-run", action="store_true", help="print the alerts; send and record nothing")
    args = parser.parse_args(argv)
    if not args.db.exists():
        raise SystemExit(f"No database at {args.db}. Run `make data` first.")
    alerts = alerts_today(args.db, settings.universe, data_start=settings.data_start)
    if not alerts:
        print("No model has enough data to alert yet.")
        return
    for a in alerts:
        print(f"{a.model:<20} {a.prev_date}: {'on ' if a.on_prev else 'off'}  "
              f"{a.date}: {'on ' if a.on_today else 'off'}  "
              f"(score {a.score:.2f}, alert above {a.threshold:.2f})")
    messages = notify_new(alerts, state_path(args.db), dry_run=args.dry_run)
    verb = "Would send" if args.dry_run else "Sent"
    print("\n".join(f"{verb}: {m}" for m in messages) or "Nothing new to send.")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
