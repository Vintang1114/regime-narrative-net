"""Native Mac window for the dashboard: ``python -m regime_net.macapp``.

Starts Streamlit on a free localhost port, waits for it to answer, and shows it in a
pywebview window. Closing the window (or Cmd-Q) stops Streamlit. If Streamlit dies while the
window is open it is restarted (see ``Watchdog``). Build the clickable
app with ``make mac-app``. The menu bar has a "Dashboard" menu: Refresh data (runs the price
ingest, then reloads), Reload (Cmd-R) and Open data folder. pywebview is the optional ``mac``
extra and is imported only when the window opens, so this module imports fine without it.
"""

from __future__ import annotations

import atexit
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

TITLE = "Regime Dashboard"
APP = Path(__file__).with_name("app.py")
STARTING_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
background:#14122b;color:#d8d4f5;font:16px -apple-system,BlinkMacSystemFont,sans-serif}
.dot{width:10px;height:10px;border-radius:50%;background:#8f7cff;margin-right:12px;
animation:p 1s ease-in-out infinite alternate}@keyframes p{to{opacity:.2}}
</style></head><body><div class="dot"></div>Starting the Regime Dashboard&hellip;</body></html>"""
FAILED_HTML = """<!doctype html><html><body style="font:15px -apple-system,sans-serif;
background:#14122b;color:#f5d4d4;padding:40px">The dashboard did not start.
See ~/Library/Logs/RegimeDashboard.log for details.</body></html>"""
STOPPED_HTML = """<!doctype html><html><body style="font:15px -apple-system,sans-serif;
background:#14122b;color:#f5d4d4;padding:40px">The dashboard stopped and could not be restarted.
See ~/Library/Logs/RegimeDashboard.log for details, or press Cmd-R to try again.</body></html>"""

POLL_SECONDS = 3.0
BACKOFF_SECONDS = (1.0, 2.0, 4.0)   # one restart attempt after each wait
STABLE_SECONDS = 60.0               # a restart that lasts this long earns the attempts back
STDERR_LINES = 5

MENU_TITLE = "Dashboard"
SHORTCUTS = {"Reload": "r"}   # menu item title -> Cmd key equivalent

_proc: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_stopping = threading.Event()   # set once the app is closing; nothing is restarted after that


def free_port() -> int:
    """Return a localhost TCP port that is free right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def streamlit_cmd(port: int) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.headless", "true",
        "--server.address", "127.0.0.1",
        "--server.port", str(port),
        "--browser.gatherUsageStats", "false",
    ]


def start_streamlit(port: int) -> subprocess.Popen:
    global _proc
    extra: dict[str, Any] = {}
    if set(STOP_SIGNALS) & signal.pthread_sigmask(signal.SIG_BLOCK, []):
        # A restart runs after main() blocked these; the child must still obey terminate().
        extra["preexec_fn"] = lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
    _proc = subprocess.Popen(streamlit_cmd(port), **extra)
    return _proc


def restart_streamlit(port: int) -> subprocess.Popen | None:
    """Start Streamlit again, unless the app is closing."""
    with _proc_lock:
        return None if _stopping.is_set() else start_streamlit(port)


def wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 60.0) -> bool:
    """Poll Streamlit's health endpoint until it answers, the process dies, or time runs out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def stop_streamlit(timeout: float = 5.0) -> None:
    """Terminate Streamlit, then kill it if it has not exited after ``timeout`` seconds."""
    _stopping.set()
    with _proc_lock:   # waits out a restart in progress, so its child is the one stopped
        proc = _proc
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Watchdog:
    """Restart Streamlit on the same port if it dies while the window is open.

    Gives up after ``len(BACKOFF_SECONDS)`` failed attempts and shows an error page;
    ``revive`` (the Reload menu item) then allows a fresh round.
    """

    def __init__(self, window: Any, url: str, port: int, proc: Any, *,
                 start: Any = restart_streamlit, healthy: Any = wait_healthy,
                 stopping: threading.Event | None = None, clock: Any = time.monotonic) -> None:
        self.window, self.url, self.port, self.proc = window, url, port, proc
        self.start, self.healthy, self.clock = start, healthy, clock
        self.stopping = _stopping if stopping is None else stopping
        self.gave_up = threading.Event()
        self._revive = threading.Event()
        self.attempts = 0
        self._since = clock()

    def run(self) -> None:
        while not self.stopping.wait(POLL_SECONDS):
            self.check()

    def revive(self) -> None:
        self._revive.set()

    def check(self) -> None:
        """One poll: do nothing while Streamlit runs, otherwise try to bring it back."""
        if self.gave_up.is_set():
            if not self._revive.is_set():
                return
            self.gave_up.clear()
            self.attempts = 0
        elif self.proc.poll() is None:
            return
        elif self.clock() - self._since >= STABLE_SECONDS:
            self.attempts = 0
        self._revive.clear()
        while self.attempts < len(BACKOFF_SECONDS):
            if self.stopping.wait(BACKOFF_SECONDS[self.attempts]):
                return
            self.attempts += 1
            print(f"Streamlit stopped; restart attempt {self.attempts}", file=sys.stderr, flush=True)
            try:
                proc = self.start(self.port)
            except OSError as exc:
                print(f"restart failed: {type(exc).__name__}", file=sys.stderr, flush=True)
                continue
            if proc is None:   # closing
                return
            self.proc = proc
            if self.healthy(self.url, proc):
                self._since = self.clock()
                if not self.stopping.is_set():
                    self.window.load_url(self.url)
                return
            if proc.poll() is None:   # hung: free the port before the next attempt
                proc.kill()
                proc.wait()
        if not self.stopping.is_set():
            self.gave_up.set()
            self.window.load_html(STOPPED_HTML)


STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


def _watch_signals() -> None:
    """Stop Streamlit and exit on SIGTERM/SIGHUP/SIGINT.

    The Cocoa run loop owns the main thread, so Python-level handlers would never run.
    Instead the signals are blocked everywhere and collected here with sigwait.
    """
    signum = signal.sigwait(STOP_SIGNALS)
    stop_streamlit()
    os._exit(128 + signum)


def ingest_cmd() -> list[str]:
    """The price download ``make data`` runs (``regime_net.ingest prices --yfinance``)."""
    return [sys.executable, "-m", "regime_net.ingest", "prices", "--yfinance"]


def data_folder() -> Path:
    """The folder holding the DuckDB file (``REGIME_DB_PATH``), or the working folder if it is missing."""
    from regime_net.config import Settings

    folder = Settings.from_env(load_dotenv_file=False).db_path.resolve().parent
    return folder if folder.is_dir() else Path.cwd()


def redact(text: str) -> str:
    """Hide environment values and anything that looks like a credential."""
    values = sorted((v for v in os.environ.values() if len(v) >= 6), key=len, reverse=True)
    for value in values:
        text = text.replace(value, "[hidden]")
    text = re.sub(r"(?i)((?:key|token|secret|password)[\w-]*[\"']?\s*[=:]\s*)[^\s&,]+",
                  r"\1[hidden]", text)
    text = re.sub(r"(://)[^/\s@]+@", r"\1[hidden]@", text)
    return re.sub(r"(?<![\w-])(?:sk-|AIza)?[A-Za-z0-9_-]{24,}(?![\w-])", "[hidden]", text)


def failure_reason(stderr: str) -> str:
    """One plain sentence for the common causes of a failed refresh."""
    low = stderr.lower()
    if "could not set lock" in low or "conflicting lock" in low:
        return "the database is busy"
    if any(s in low for s in ("could not resolve", "connectionerror", "connection refused",
                              "network is unreachable", "timed out", "nodename nor servname")):
        return "no network connection"
    return "see the log"


class MenuActions:
    """What the Dashboard menu items do. pywebview calls each one on its own thread."""

    def __init__(self, window: Any, url: str, run: Any = subprocess.run) -> None:
        self.window, self.url, self.run = window, url, run
        self.watchdog: Watchdog | None = None
        self._refreshing = threading.Lock()

    def refresh_data(self) -> None:
        """Download new prices in a subprocess, then reload the page. Ignored while one is running."""
        if not self._refreshing.acquire(blocking=False):
            return
        try:
            self.window.set_title(f"{TITLE} — refreshing data…")
            try:
                done = self.run(ingest_cmd(), check=False, stderr=subprocess.PIPE,
                                text=True, errors="replace")
                code, err = done.returncode, done.stderr or ""
            except OSError as exc:
                code, err = None, f"{type(exc).__name__}: {exc.strerror}"
            if err:
                print(err, file=sys.stderr, end="", flush=True)   # keep it in the log
            if code == 0:
                self.window.set_title(TITLE)
                self.reload()
                return
            reason = failure_reason(err)
            self.window.set_title(f"{TITLE} — refresh failed: {reason}")
            self.reload()
            self._alert(code, reason, err)
        finally:
            self._refreshing.release()

    def _alert(self, code: int | None, reason: str, err: str) -> None:
        tail = [line[:200] for line in redact(err).splitlines() if line.strip()][-STDERR_LINES:]
        status = "the download could not start" if code is None else f"exit code {code}"
        message = "\n".join([f"Refresh failed ({status}): {reason}.", *tail])
        self.window.create_confirmation_dialog(TITLE, message)

    def reload(self) -> None:
        if self.watchdog is not None and self.watchdog.gave_up.is_set():
            self.watchdog.revive()
        else:
            self.window.load_url(self.url)

    def open_data_folder(self) -> None:
        self.run(["open", str(data_folder())], check=False)


def build_menu(actions: MenuActions) -> list[Any]:
    from webview.menu import Menu, MenuAction, MenuSeparator  # optional `mac` extra

    return [Menu(MENU_TITLE, [
        MenuAction("Refresh data", actions.refresh_data),
        MenuAction("Reload", actions.reload),
        MenuSeparator(),
        MenuAction("Open data folder", actions.open_data_folder),
    ])]


def _add_shortcuts() -> None:
    """Best effort: give our menu items Cmd shortcuts (pywebview's MenuAction has no shortcut)."""
    try:
        from AppKit import NSApplication  # type: ignore[import-not-found]
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]
    except ImportError:
        return

    def apply() -> None:
        main_menu = NSApplication.sharedApplication().mainMenu()
        top = main_menu.itemWithTitle_(MENU_TITLE) if main_menu is not None else None
        sub = top.submenu() if top is not None else None
        for title, key in SHORTCUTS.items():
            item = sub.itemWithTitle_(title) if sub is not None else None
            if item is not None:
                item.setKeyEquivalent_(key)

    AppHelper.callAfter(apply)


def _brand_app() -> None:
    """Best effort: show our name and icon in the menu bar and Dock instead of Python's."""
    try:
        from AppKit import NSApplication, NSImage  # type: ignore[import-not-found]
        from Foundation import NSBundle  # type: ignore[import-not-found]
    except ImportError:
        return
    info = NSBundle.mainBundle().infoDictionary()
    if info is not None:
        info["CFBundleName"] = TITLE
    icon = os.environ.get("REGIME_APP_ICON")
    if icon and Path(icon).is_file():
        image = NSImage.alloc().initWithContentsOfFile_(icon)
        if image is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(image)


def main() -> int:
    import webview  # optional `mac` extra; imported lazily on purpose

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    atexit.register(stop_streamlit)
    proc = start_streamlit(port)  # first, so Streamlit does not inherit the blocked mask below
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)  # before any other thread starts
    threading.Thread(target=_watch_signals, daemon=True, name="signals").start()

    window = webview.create_window(TITLE, html=STARTING_HTML, width=1400, height=900,
                                   resizable=True, min_size=(800, 500))
    window.events.closed += lambda: stop_streamlit()
    window.events.loaded += lambda: _add_shortcuts()   # the menu bar is built once the window shows
    actions = MenuActions(window, url)
    menu = build_menu(actions)

    def load() -> None:
        if wait_healthy(url, proc):
            window.load_url(url)
            actions.watchdog = Watchdog(window, url, port, proc)
            threading.Thread(target=actions.watchdog.run, daemon=True, name="watchdog").start()
        else:
            window.load_html(FAILED_HTML)

    _brand_app()
    webview.start(load, menu=menu)
    stop_streamlit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
