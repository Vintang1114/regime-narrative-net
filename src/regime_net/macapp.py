"""Native Mac window for the dashboard: ``python -m regime_net.macapp``.

Starts Streamlit on a free localhost port, waits for it to answer, and shows it in a
pywebview window. Closing the window (or Cmd-Q) stops Streamlit. Build the clickable
app with ``make mac-app``. pywebview is the optional ``mac`` extra and is imported only
when the window opens, so this module imports fine without it.
"""

from __future__ import annotations

import atexit
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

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

_proc: subprocess.Popen | None = None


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
    _proc = subprocess.Popen(streamlit_cmd(port))
    return _proc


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
    proc = _proc
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


def _watch_signals() -> None:
    """Stop Streamlit and exit on SIGTERM/SIGHUP/SIGINT.

    The Cocoa run loop owns the main thread, so Python-level handlers would never run.
    Instead the signals are blocked everywhere and collected here with sigwait.
    """
    signum = signal.sigwait(STOP_SIGNALS)
    stop_streamlit()
    os._exit(128 + signum)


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

    def load() -> None:
        if wait_healthy(url, proc):
            window.load_url(url)
        else:
            window.load_html(FAILED_HTML)

    _brand_app()
    webview.start(load)
    stop_streamlit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
