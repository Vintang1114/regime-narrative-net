"""The opt-in daily refresh LaunchAgent. launchctl is never called: every test passes a fake runner."""

import plistlib
import re
import subprocess
from pathlib import Path

import pytest

from regime_net import launchagent as la

ROOT = Path(__file__).resolve().parents[1]


class FakeRun:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)


@pytest.fixture
def setup(tmp_path):
    repo, home = tmp_path / "repo", tmp_path / "home"
    exe = repo / ".venv" / "bin" / "regime-ingest"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    return repo, repo / ".venv", home


def test_plist_runs_ingest_weekdays_at_1830(setup):
    repo, venv, home = setup
    p = la.build_plist(repo, venv, home)
    assert p["Label"] == "com.regime-narrative-net.daily-refresh"
    assert p["ProgramArguments"][:2] == ["/bin/sh", "-c"] and len(p["ProgramArguments"]) == 3
    script = p["ProgramArguments"][2]
    assert script == (f"{venv}/bin/regime-ingest prices --yfinance; "
                      f"echo $? > {home}/Library/Logs/regime-narrative-net/last-refresh-exit; "
                      f"{venv}/bin/python -m regime_net.freshness --alert")
    assert p["WorkingDirectory"] == str(repo)
    times = p["StartCalendarInterval"]
    assert times[:5] == [{"Weekday": d, "Hour": 18, "Minute": 30} for d in range(1, 6)]
    late = [{"Weekday": d, "Hour": 22, "Minute": 30} for d in range(1, 6)]
    morning = [{"Weekday": d, "Hour": 7, "Minute": 0} for d in range(2, 7)]
    assert [t for t in times if t["Hour"] == 22] == late
    assert [t for t in times if t["Hour"] == 7] == morning
    log = home / "Library" / "Logs" / "regime-narrative-net" / "daily-refresh.log"
    assert p["StandardOutPath"] == p["StandardErrorPath"] == str(log)
    assert p["RunAtLoad"] is False


def test_plist_has_no_environment_or_secrets(setup, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "should-never-appear")
    repo, venv, home = setup
    p = la.build_plist(repo, venv, home)
    assert "EnvironmentVariables" not in p
    assert b"should-never-appear" not in plistlib.dumps(p)


def test_install_writes_valid_plist_and_bootstraps(setup):
    repo, venv, home = setup
    run = FakeRun()
    path = la.install(repo, venv, home, run)
    assert path == home / "Library" / "LaunchAgents" / f"{la.LABEL}.plist"
    assert plistlib.loads(path.read_bytes()) == la.build_plist(repo, venv, home)
    assert la.log_dir(home).is_dir()
    assert [c[:2] for c in run.calls] == [["launchctl", "bootout"], ["launchctl", "bootstrap"]]
    assert all(c[-1] == str(path) and c[2].startswith("gui/") for c in run.calls)


def test_install_refuses_without_venv(tmp_path):
    run = FakeRun()
    with pytest.raises(SystemExit, match="make install"):
        la.install(tmp_path, tmp_path / ".venv", tmp_path / "home", run)
    assert not run.calls and not la.plist_path(tmp_path / "home").exists()


def test_uninstall_boots_out_and_removes(setup):
    repo, venv, home = setup
    run = FakeRun()
    la.install(repo, venv, home, run)
    run.calls.clear()
    assert la.uninstall(home, run) is True
    assert not la.plist_path(home).exists()
    assert run.calls[0][:2] == ["launchctl", "bootout"]
    assert la.uninstall(home, run) is False and len(run.calls) == 1


def test_main_install_and_uninstall(setup, capsys):
    repo, venv, home = setup
    run = FakeRun()
    la.main(["install", "--repo", str(repo), "--home", str(home)], run=run)
    assert la.plist_path(home).exists() and "Installed" in capsys.readouterr().out
    la.main(["uninstall", "--home", str(home)], run=run)
    assert not la.plist_path(home).exists() and "Removed" in capsys.readouterr().out


def test_mac_app_does_not_install_the_agent():
    makefile = (ROOT / "Makefile").read_text()
    mac_app = re.search(r"^mac-app:.*?(?=^\S)", makefile, re.S | re.M).group(0)
    assert "launchagent" not in mac_app and "daily-refresh" not in mac_app
    assert "launchagent" not in (ROOT / "scripts" / "build_mac_app.sh").read_text()
    assert re.search(r"^daily-refresh-install:.*\n\t.*launchagent install", makefile, re.M)
    assert re.search(r"^daily-refresh-uninstall:.*\n\t.*launchagent uninstall", makefile, re.M)


def test_refresh_script_quotes_paths_and_records_exit_code(tmp_path):
    """Run the real /bin/sh script against stand-in executables in a path with spaces and a quote."""
    venv, home = tmp_path / "my venv's dir", tmp_path / "home dir"
    bin_ = venv / "bin"
    bin_.mkdir(parents=True)
    la.log_dir(home).mkdir(parents=True)
    calls = tmp_path / "calls.txt"
    (bin_ / "regime-ingest").write_text(f"#!/bin/sh\necho ingest \"$@\" >> '{calls}'\nexit 3\n")
    (bin_ / "python").write_text(f"#!/bin/sh\necho python \"$@\" >> '{calls}'\n")
    for exe in bin_.iterdir():
        exe.chmod(0o755)
    args = la.build_plist(tmp_path, venv, home)["ProgramArguments"]
    subprocess.run(args, check=True, timeout=10)
    assert (la.log_dir(home) / la.EXIT_NAME).read_text().strip() == "3"
    assert calls.read_text().splitlines() == ["ingest prices --yfinance",
                                              "python -m regime_net.freshness --alert"]
