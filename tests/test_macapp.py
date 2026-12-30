"""Offline checks for the native Mac app (`make mac-app`); no window is opened."""

import builtins
import importlib
import os
import plistlib
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "build_mac_app.sh"
TEMPLATES = ROOT / "scripts" / "mac-app"
PLIST = TEMPLATES / "Info.plist"
LAUNCHER = TEMPLATES / "RegimeDashboard"
ICON = ROOT / "scripts" / "make_icon.py"


def test_macapp_imports_without_pywebview(monkeypatch):
    real_import = builtins.__import__

    def no_webview(name, *args, **kwargs):
        if name == "webview" or name.startswith("webview."):
            raise ImportError("no pywebview")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "webview", raising=False)
    monkeypatch.delitem(sys.modules, "regime_net.macapp", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_webview)
    mod = importlib.import_module("regime_net.macapp")
    assert mod.TITLE == "Regime Dashboard"
    assert mod.APP.name == "app.py" and mod.APP.is_file()


def test_free_port_is_bindable():
    from regime_net.macapp import free_port

    port = free_port()
    assert 1024 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", port))


def test_streamlit_cmd_is_local_and_headless():
    from regime_net.macapp import streamlit_cmd

    cmd = " ".join(streamlit_cmd(8765))
    for flag in ("--server.headless true", "--server.address 127.0.0.1", "--server.port 8765",
                 "--browser.gatherUsageStats false"):
        assert flag in cmd


def test_stop_streamlit_terminates_child(monkeypatch):
    from regime_net import macapp

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(macapp, "_proc", proc)
    macapp.stop_streamlit(timeout=5)
    assert proc.poll() is not None


@pytest.mark.parametrize("script", [BUILD, LAUNCHER])
def test_mac_scripts_bash_syntax_ok(script):
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert os.access(script, os.X_OK)


def test_info_plist_template_is_valid():
    info = plistlib.loads(PLIST.read_bytes())
    assert info["CFBundleIdentifier"] == "io.github.regime-narrative-net.dashboard"
    assert info["CFBundleExecutable"] == LAUNCHER.name
    assert info["CFBundleIconFile"] == "AppIcon"
    assert info["CFBundlePackageType"] == "APPL"
    assert info["LSMinimumSystemVersion"] == "12.0"
    assert info["NSHighResolutionCapable"] is True
    assert info["CFBundleName"] == info["CFBundleDisplayName"] == "Regime Dashboard"


@pytest.mark.parametrize("path", [BUILD, PLIST, LAUNCHER, ICON, ROOT / "src/regime_net/macapp.py"])
def test_mac_files_have_no_personal_paths_or_secrets(path):
    text = path.read_text()
    assert "/Users/" not in text and "/home/" not in text
    assert not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text)  # no email address
    assert not re.search(r"(AIza|sk-ant-|sk-)[\w-]{10,}", text)  # no API key
    assert not re.search(r"(?<!\.v)\.env\b", text.replace(".venv", ""))  # never reads .env


@pytest.mark.skipif(sys.platform != "darwin", reason="builds a macOS .app bundle")
def test_build_mac_app_bundle(tmp_path):
    env = dict(os.environ, DEST=str(tmp_path), VENV=str(Path(sys.executable).parents[1]),
               REGIME_SKIP_PIP="1")
    subprocess.run(["bash", str(BUILD)], env=env, check=True, capture_output=True, timeout=180)
    app = tmp_path / "Regime Dashboard.app" / "Contents"
    launcher = app / "MacOS" / "RegimeDashboard"
    assert os.access(launcher, os.X_OK)
    text = launcher.read_text()
    assert "@@" not in text and str(ROOT) in text
    info = plistlib.loads((app / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "RegimeDashboard"
    icns = app / "Resources" / "AppIcon.icns"
    assert icns.stat().st_size > 10_000 and icns.read_bytes()[:4] == b"icns"


class _FakeWindow:
    def __init__(self):
        self.calls = []

    def set_title(self, title):
        self.calls.append(("title", title))

    def load_url(self, url):
        self.calls.append(("load", url))


def _fake_run(code, calls):
    def run(cmd, check=False):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, code)
    return run


@pytest.mark.parametrize("code", [0, 1])
def test_refresh_data_runs_ingest_then_reloads(code):
    from regime_net import macapp

    window, cmds = _FakeWindow(), []
    actions = macapp.MenuActions(window, "http://127.0.0.1:9999", run=_fake_run(code, cmds))
    actions.refresh_data()
    assert cmds == [macapp.ingest_cmd()]
    assert cmds[0][1:] == ["-m", "regime_net.ingest", "prices", "--yfinance"]
    assert window.calls[0] == ("title", "Regime Dashboard — refreshing data…")
    assert window.calls[-1] == ("load", "http://127.0.0.1:9999")
    final = window.calls[-2][1]
    assert (final == "Regime Dashboard") == (code == 0) and (code == 0 or "failed" in final)


def test_refresh_is_ignored_while_one_runs():
    from regime_net import macapp

    window, cmds = _FakeWindow(), []
    actions = macapp.MenuActions(window, "http://x", run=_fake_run(0, cmds))
    actions._refreshing.acquire()
    actions.refresh_data()
    assert cmds == [] and window.calls == []


def test_reload_and_open_data_folder(tmp_path, monkeypatch):
    from regime_net import macapp

    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "sub" / "x.duckdb"))
    (tmp_path / "sub").mkdir()
    window, cmds = _FakeWindow(), []
    actions = macapp.MenuActions(window, "http://x", run=_fake_run(0, cmds))
    actions.reload()
    actions.open_data_folder()
    assert window.calls == [("load", "http://x")]
    assert cmds == [["open", str((tmp_path / "sub").resolve())]]
    monkeypatch.setenv("REGIME_DB_PATH", str(tmp_path / "missing" / "x.duckdb"))
    assert macapp.data_folder() == Path.cwd()


def test_menu_has_the_three_items():
    pytest.importorskip("webview")
    from webview.menu import Menu, MenuAction, MenuSeparator

    from regime_net import macapp

    actions = macapp.MenuActions(_FakeWindow(), "http://x", run=_fake_run(0, []))
    (menu,) = macapp.build_menu(actions)
    assert isinstance(menu, Menu) and menu.title == macapp.MENU_TITLE
    items = [i.title for i in menu.items if isinstance(i, MenuAction)]
    assert items == ["Refresh data", "Reload", "Open data folder"]
    assert any(isinstance(i, MenuSeparator) for i in menu.items)
    assert set(macapp.SHORTCUTS) <= set(items) and macapp.SHORTCUTS["Reload"] == "r"
