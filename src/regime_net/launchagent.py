"""Opt-in daily price refresh on a Mac: ``make daily-refresh-install`` / ``make daily-refresh-uninstall``.

Writes a LaunchAgent plist to ``~/Library/LaunchAgents`` that runs ``regime-ingest prices --yfinance``
from the repo's virtualenv at 18:30 local time on weekdays, with the repo as the working directory so
the ingest loads ``.env`` itself (REGIME_NOTIFY, REGIME_POST_INGEST, ...). The ingest's exit code goes
to ``last-refresh-exit`` in the log folder, then ``python -m regime_net.freshness --alert`` sends a
missed-refresh notification if needed. The plist holds paths only, never an environment variable or a
secret. ``make mac-app`` never installs it.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shlex
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

LABEL = "com.regime-narrative-net.daily-refresh"
HOUR, MINUTE = 18, 30
WEEKDAYS = (1, 2, 3, 4, 5)   # launchd: 0 and 7 are Sunday
# Retries: the data source can publish a day's bar late (2026-12-30's bar was missing at 18:30 local).
# Each run is idempotent (prices are upserted, the post-ingest hooks skip a day already written), so a
# later run only fills what an earlier one missed. The 07:00 run, Tuesday to Saturday, catches the
# previous weekday's bar before the next session opens.
RUNS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
    (HOUR, MINUTE, WEEKDAYS),
    (22, 30, WEEKDAYS),
    (7, 0, (2, 3, 4, 5, 6)),
)
LOG_NAME = "daily-refresh.log"
EXIT_NAME = "last-refresh-exit"   # the ingest's exit code from the last scheduled run

Runner = Callable[..., subprocess.CompletedProcess]


def plist_path(home: Path) -> Path:
    return home / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def log_dir(home: Path) -> Path:
    return home / "Library" / "Logs" / "regime-narrative-net"


def schedule_words() -> str:
    return (f"weekdays at {HOUR}:{MINUTE:02d}, again at 22:30 and the next morning at 07:00 "
            "if a bar came late")


def refresh_command(venv: Path, home: Path) -> str:
    """The ``/bin/sh -c`` script: ingest, record its exit code, then the missed-refresh check."""
    q = shlex.quote
    bin_ = venv / "bin"
    return (f"{q(str(bin_ / 'regime-ingest'))} prices --yfinance; "
            f"echo $? > {q(str(log_dir(home) / EXIT_NAME))}; "
            f"{q(str(bin_ / 'python'))} -m regime_net.freshness --alert")


def build_plist(repo: Path, venv: Path, home: Path) -> dict[str, Any]:
    """The LaunchAgent as a dict: the template with this machine's absolute paths filled in."""
    log = str(log_dir(home) / LOG_NAME)
    return {
        "Label": LABEL,
        "ProgramArguments": ["/bin/sh", "-c", refresh_command(venv, home)],
        "WorkingDirectory": str(repo),
        "StartCalendarInterval": [
            {"Weekday": d, "Hour": h, "Minute": m} for h, m, days in RUNS for d in days
        ],
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "RunAtLoad": False,
        "ProcessType": "Background",
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install(repo: Path, venv: Path, home: Path, run: Runner = subprocess.run) -> Path:
    """Write the plist and (re)load it with launchctl. Returns the plist path."""
    exe = venv / "bin" / "regime-ingest"
    if not exe.exists():
        raise SystemExit(f"No {exe}; run 'make install' first.")
    path = plist_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    log_dir(home).mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        plistlib.dump(build_plist(repo, venv, home), fh)
    run(["launchctl", "bootout", _domain(), str(path)], check=False, capture_output=True)
    run(["launchctl", "bootstrap", _domain(), str(path)], check=True)
    return path


def uninstall(home: Path, run: Runner = subprocess.run) -> bool:
    """Unload and delete the plist. Returns False when it was not installed."""
    path = plist_path(home)
    if not path.exists():
        return False
    run(["launchctl", "bootout", _domain(), str(path)], check=False, capture_output=True)
    path.unlink()
    return True


def main(argv: Sequence[str] | None = None, run: Runner = subprocess.run) -> None:
    parser = argparse.ArgumentParser(prog="python -m regime_net.launchagent",
                                     description="Install or remove the daily price refresh.")
    parser.add_argument("action", choices=["install", "uninstall"])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--venv", type=Path, default=None)
    parser.add_argument("--home", type=Path, default=Path.home())
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    if args.action == "install":
        path = install(repo, (args.venv or repo / ".venv").absolute(), args.home, run)
        print(f"Installed: {path}\nRuns {schedule_words()}; "
              f"log in {log_dir(args.home) / LOG_NAME}")
    elif uninstall(args.home, run):
        print(f"Removed: {plist_path(args.home)}")
    else:
        print("The daily refresh was not installed.")


if __name__ == "__main__":
    main()
