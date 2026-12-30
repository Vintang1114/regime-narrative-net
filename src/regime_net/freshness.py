"""Missed-refresh check: is the price data current, and did the last daily refresh succeed?

Run with ``python -m regime_net.freshness [--alert]``. The daily LaunchAgent runs it with ``--alert``
right after ``regime-ingest prices --yfinance``; the shell there writes the ingest's exit code to
``last-refresh-exit`` in the refresh log folder.

* :func:`status` reads the latest price date, how many US trading days it is behind, the last refresh
  exit code, suspect days (from :mod:`regime_net.quality`) and the newest file in ``backups/`` next to
  the DB. It only reads: the DB is opened read-only and no file is written.
* :func:`check_and_alert` posts one Mac notification (via :func:`regime_net.notify.send`) when the data
  is more than :data:`MAX_BEHIND` trading days behind or the last refresh failed. ``freshness_state.json``
  next to the DB records the days already alerted, so at most one alert is sent per day.
* Installed packages may add checks through the ``regime_net.health_checks`` entry-point group: each is a
  ``check(db_path) -> list[(ok, text)]``. :func:`plugin_rows` runs them (a check that raises gives a
  not-ok row) and the Health tab shows their rows. :func:`alert_health_checks` notifies once per day for
  each not-ok row, recorded in ``health_checks_state.json`` next to the DB.
* :func:`switch_rows` says whether the opt-in ``.env`` switches (REGIME_POST_INGEST, REGIME_NOTIFY,
  REGIME_BACKUP_DIR) are on. On/off only: no value or path is ever shown.

The trading calendar is weekdays minus a fixed list of NYSE full-day holidays (:data:`NYSE_HOLIDAYS`).
Dates outside that list's years count every weekday as a trading day.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

from regime_net import db, ingest, launchagent, notify, quality
from regime_net.config import Settings

log = logging.getLogger(__name__)

MAX_BEHIND = 2          # alert when the latest bar is more than this many trading days old
SUSPECT_WINDOW = 30     # calendar days of suspect history shown on the dashboard
BACKUP_DIR = "backups"
STATE_FILE = "freshness_state.json"
TITLE = "Regime data check"
HEALTH_CHECK_GROUP = "regime_net.health_checks"   # installed packages may register check(db_path) here
HEALTH_STATE_FILE = "health_checks_state.json"

# NYSE full-day closures. Early closes are trading days. Extend each year.
NYSE_HOLIDAYS: frozenset[date] = frozenset(date.fromisoformat(d) for d in (
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04",
    "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
))

_DATE_IN_NAME = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})")


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def trading_days_behind(latest: date, today: date) -> int:
    """Trading days after ``latest`` up to and including ``today`` (0 when ``latest`` is today or later)."""
    n, d = 0, latest + timedelta(days=1)
    while d <= today:
        n += is_trading_day(d)
        d += timedelta(days=1)
    return n


def exit_file(home: Path) -> Path:
    return launchagent.log_dir(home) / launchagent.EXIT_NAME


@dataclass(frozen=True)
class Status:
    today: date
    latest: date | None = None                 # latest bar date in prices
    behind: int | None = None                  # trading days behind ``today``
    exit_code: int | None = None               # last refresh exit code, None if never recorded
    refreshed_at: datetime | None = None       # when the exit code was written
    suspect: list[str] = field(default_factory=list)              # latest day, "SYMBOL: reason"
    suspect_recent: list[tuple[date, int]] = field(default_factory=list)  # (date, rows), last 30 days
    backup: str | None = None                  # newest backup file name
    backup_date: date | None = None
    db_error: str | None = None                # why the DB could not be read

    @property
    def refresh_errored(self) -> bool:
        return self.exit_code is not None and self.exit_code != 0

    @property
    def stale(self) -> bool:
        return self.behind is not None and self.behind > MAX_BEHIND


def read_exit(path: Path) -> tuple[int | None, datetime | None]:
    """The exit code in ``path`` and its modified time; an unreadable code counts as a failure (-1)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
        when = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None, None
    try:
        return int(text), when
    except ValueError:
        return -1, when


def newest_backup(folder: Path) -> tuple[str | None, date | None]:
    """Name and date of the most recently modified file in ``folder`` (date from the name if it has one)."""
    try:
        files = [p for p in folder.glob("*.duckdb") if p.is_file() and not p.name.startswith(".")]
    except OSError:
        return None, None
    if not files:
        return None, None
    newest = max(files, key=lambda p: p.stat().st_mtime)
    m = _DATE_IN_NAME.search(newest.name)
    if m:
        try:
            return newest.name, date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            pass
    return newest.name, datetime.fromtimestamp(newest.stat().st_mtime).date()


def _read_db(db_path: Path, today: date) -> dict:
    con = db.connect(db_path, read_only=True)
    try:
        row = db.fetch_one(con, "SELECT max(ts) FROM prices")
        latest = row[0].date() if row and row[0] is not None else None
        try:
            suspect = quality.latest_day_reasons(con)
            recent = con.execute(
                "SELECT date, count(*) FROM suspect_days WHERE date > ? GROUP BY date ORDER BY date",
                [today - timedelta(days=SUSPECT_WINDOW)]).fetchall()
        except duckdb.CatalogException:   # a database made before suspect_days existed
            suspect, recent = [], []
    finally:
        con.close()
    return {"latest": latest, "suspect": suspect, "suspect_recent": [(d, int(n)) for d, n in recent]}


def status(db_path: str | Path, today: date | None = None, home: Path | None = None) -> Status:
    """Freshness of ``db_path`` as of ``today``. Never raises for a missing or locked DB."""
    today = today or date.today()
    home = home or Path.home()
    db_path = Path(db_path)
    exit_code, refreshed_at = read_exit(exit_file(home))
    backup, backup_date = newest_backup(db_path.resolve().parent / BACKUP_DIR)
    info: dict = {}
    error = None
    if not db_path.exists():
        error = "no database"
    else:
        try:
            info = _read_db(db_path, today)
        except duckdb.Error as e:
            error = f"database not readable: {type(e).__name__}"
    latest = info.get("latest")
    return Status(
        today=today, latest=latest,
        behind=None if latest is None else trading_days_behind(latest, today),
        exit_code=exit_code, refreshed_at=refreshed_at,
        suspect=info.get("suspect", []), suspect_recent=info.get("suspect_recent", []),
        backup=backup, backup_date=backup_date, db_error=error,
    )


def problems(s: Status) -> list[str]:
    """Plain-language reasons to alert; empty when all is well."""
    out = []
    if s.stale:
        out.append(f"Prices are {s.behind} trading days behind (latest {s.latest:%d %b %Y}).")
    if s.refresh_errored:
        out.append(f"The last daily refresh failed (exit code {s.exit_code}).")
    return out


def state_path(db_path: str | Path) -> Path:
    return Path(db_path).resolve().parent / STATE_FILE


def check_and_alert(
    db_path: str | Path, today: date | None = None, home: Path | None = None,
    sender: Callable[[str, str], bool] | None = None,
) -> str | None:
    """Notify once per day when the data is stale or the refresh failed. Returns the message, if any."""
    s = status(db_path, today, home)
    issues = problems(s)
    if not issues:
        return None
    msg = " ".join(issues)
    path = state_path(db_path)
    sent = notify.load_state(path)
    key = s.today.isoformat()
    if key in sent:
        return None
    if (sender or notify.send)(TITLE, msg):   # a failed send is retried on the next run
        notify.save_state(path, [*sent, key])
    return msg


def _valid_rows(result: object) -> list[tuple[bool, str]] | None:
    if not isinstance(result, (list, tuple)):
        return None
    rows = []
    for row in result:
        if not (isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[1], str)):
            return None
        rows.append((bool(row[0]), row[1]))
    return rows


def plugin_results(db_path: str | Path) -> list[tuple[str, bool, str]]:
    """(check name, ok, text) for each row of each installed health check. Fails closed.

    A check that cannot be loaded, raises or returns something other than a list of (ok, text) gives one
    row ``(name, False, "<name> check failed: <ErrorType>")``.
    """
    out: list[tuple[str, bool, str]] = []
    for ep in importlib.metadata.entry_points(group=HEALTH_CHECK_GROUP):
        try:
            rows = _valid_rows(ep.load()(str(db_path)))
            if rows is None:
                raise TypeError("a health check must return a list of (ok, text)")
        except Exception as e:  # noqa: BLE001
            log.warning("health check %s failed: %s", ep.name, e)
            out.append((ep.name, False, f"{ep.name} check failed: {type(e).__name__}"))
            continue
        out.extend((ep.name, ok, text) for ok, text in rows)
    return out


def plugin_rows(db_path: str | Path) -> list[tuple[bool, str]]:
    """(ok, text) rows of the installed health checks, for the Health tab."""
    return [(ok, text) for _name, ok, text in plugin_results(db_path)]


def alert_health_checks(
    db_path: str | Path, today: date | None = None,
    sender: Callable[[str, str], bool] | None = None,
) -> list[str]:
    """Notify once per day for each not-ok health-check row. Returns the messages sent."""
    key_day = (today or date.today()).isoformat()
    bad = [(name, text) for name, ok, text in plugin_results(db_path) if not ok]
    if not bad:
        return []
    path = Path(db_path).resolve().parent / HEALTH_STATE_FILE
    sent = notify.load_state(path)
    out = []
    for name, text in bad:
        key = f"{key_day}|{name}|{text}"
        if key in sent:
            continue
        if (sender or notify.send)(TITLE, text):   # a failed send is retried on the next run
            sent.append(key)
            out.append(text)
    if out:
        notify.save_state(path, sent)
    return out


def switch_rows(settings: Settings | None = None, home: Path | None = None) -> list[tuple[bool, str]]:
    """(ok, text) for each opt-in switch: on/off only, never a value or path.

    Reads ``os.environ`` the way the ingest does; ``.env`` must already be loaded (``Settings.from_env()``).
    Post-ingest hooks off is a warning only when a hook is installed; Mac notifications off only when the
    daily-refresh LaunchAgent is installed. The second backup folder is informational.
    """
    settings = settings or Settings.from_env(load_dotenv_file=False)
    agent = launchagent.plist_path(home or Path.home()).exists()
    if ingest.post_ingest_on():
        post = (True, "Post-ingest hooks: on.")
    else:
        post = (not ingest.post_ingest_hooks_installed(),
                "Post-ingest hooks: off (add REGIME_POST_INGEST=1 to .env to run them after each refresh).")
    mac = ((True, "Mac notifications: on (REGIME_NOTIFY=1).") if settings.notify else
           (not agent, "Mac notifications: off (add REGIME_NOTIFY=1 to .env to get them)."))
    folder = "set" if settings.backup_dir is not None else "not set"
    return [post, mac, (True, f"Second backup folder: {folder} (REGIME_BACKUP_DIR).")]


def report(s: Status) -> list[str]:
    lines = [f"Latest price date: {s.latest or 'none'}"
             + ("" if s.behind is None else f" ({s.behind} trading days behind {s.today})")]
    if s.db_error:
        lines.append(f"Database: {s.db_error}")
    lines.append("Last refresh exit code: " + ("not recorded" if s.exit_code is None else str(s.exit_code)))
    lines.append("Latest day suspect: " + ("; ".join(s.suspect) or "no"))
    lines.append(f"Suspect days in the last {SUSPECT_WINDOW} days: {len(s.suspect_recent)}")
    lines.append("Newest backup: " + (f"{s.backup} ({s.backup_date})" if s.backup else "none"))
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m regime_net.freshness",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--alert", action="store_true",
                        help="send a Mac notification (once a day) if data is stale, the refresh failed "
                             "or an installed health check is not ok")
    args = parser.parse_args(argv)
    print("\n".join(report(status(args.db))))
    for ok, text in switch_rows(settings):
        print(f"{'ok' if ok else 'WARNING'}: {text}")
    for ok, text in plugin_rows(args.db):
        print(f"{'ok' if ok else 'NOT OK'}: {text}")
    if args.alert:
        msg = check_and_alert(args.db)
        print(f"Alert: {msg}" if msg else "No alert sent.")
        for text in alert_health_checks(args.db):
            print(f"Health check alert: {text}")


if __name__ == "__main__":
    main()
