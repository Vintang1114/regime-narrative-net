"""Say whether the latest GitHub Actions run of ``tests.yml`` on main is green and is for the current HEAD.

Read-only: it runs ``gh run list`` and ``git rev-parse HEAD`` and prints one line.

    python scripts/ci_status.py            # check once
    python scripts/ci_status.py --wait     # poll while pending or stale (default up to 15 minutes)

Exit codes: 0 green, 1 red, 2 pending or stale, 3 unavailable (gh or git could not answer).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GH_COMMAND = ["gh", "run", "list", "--branch", "main", "--workflow", "tests.yml", "-L", "1",
              "--json", "headSha,status,conclusion,url"]
COMMAND_TIMEOUT = 30  # seconds for each gh or git call
POLL_SECONDS = 30
EXIT_CODES = {"green": 0, "red": 1, "pending": 2, "stale": 2, "unavailable": 3}

Runner = Callable[..., subprocess.CompletedProcess]


class Unavailable(Exception):
    """gh or git could not give an answer."""


def _output(command: list[str], runner: Runner) -> str:
    try:
        proc = runner(command, cwd=ROOT, capture_output=True, text=True, timeout=COMMAND_TIMEOUT)
    except FileNotFoundError:
        raise Unavailable(f"{command[0]} is not installed") from None
    except subprocess.TimeoutExpired:
        raise Unavailable(f"{command[0]} did not answer within {COMMAND_TIMEOUT} s") from None
    except OSError as exc:
        raise Unavailable(f"{command[0]} could not run: {exc}") from None
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        reason = lines[0] if lines else f"exit code {proc.returncode}"
        hint = " (not logged in? try `gh auth login`)" if command[0] == "gh" else ""
        raise Unavailable(f"{command[0]} failed: {reason}{hint}")
    return proc.stdout


def check(runner: Runner | None = None) -> tuple[str, str]:
    """One look at CI: ``(state, line to print)``, with state a key of :data:`EXIT_CODES`."""
    runner = runner or subprocess.run
    try:
        head = _output(["git", "rev-parse", "HEAD"], runner).strip()
        raw = _output(GH_COMMAND, runner)
        try:
            runs = json.loads(raw)
            if not isinstance(runs, list):
                raise TypeError
            if not runs:
                return "stale", f"stale: no run of tests.yml on main yet, HEAD is {head[:7]}"
            sha, status, conclusion, url = (runs[0][k] for k in ("headSha", "status", "conclusion", "url"))
            if not all(isinstance(v, str) and v for v in (sha, status, url)):
                raise TypeError
        except (ValueError, TypeError, KeyError):
            raise Unavailable("gh returned output that is not the expected JSON") from None
    except Unavailable as exc:
        return "unavailable", f"unavailable: {exc}"

    if sha != head:
        return "stale", f"stale: latest run is for {sha[:7]}, not HEAD {head[:7]}: {url}"
    if status != "completed":
        return "pending", f"pending: run for {head[:7]} is {status}: {url}"
    if conclusion != "success":
        return "red", f"red: run for {head[:7]} ended with {conclusion or 'no conclusion'}: {url}"
    return "green", f"green: run for {head[:7]} succeeded"


def wait(timeout: float, runner: Runner | None = None, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.monotonic) -> tuple[str, str]:
    """Check every :data:`POLL_SECONDS` while pending or stale, for at most ``timeout`` seconds."""
    deadline = clock() + timeout
    while True:
        state, line = check(runner)
        remaining = deadline - clock()
        if state not in ("pending", "stale") or remaining <= 0:
            return state, line
        sleep(min(POLL_SECONDS, remaining))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wait", action="store_true", help="poll every 30 s while pending or stale")
    parser.add_argument("--timeout", type=float, default=15, help="minutes to wait with --wait (default 15)")
    args = parser.parse_args(argv)
    state, line = wait(args.timeout * 60) if args.wait else check()
    print(line)
    return EXIT_CODES[state]


if __name__ == "__main__":
    raise SystemExit(main())
