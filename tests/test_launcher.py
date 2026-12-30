"""Offline checks for the one-click Mac launcher (no browser, no server)."""

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "Regime Dashboard.command"
PLACEHOLDER = "@@REGIME_NET_HOME@@"


def test_launcher_bash_syntax_ok():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_launcher_is_executable_on_disk_and_in_git():
    assert os.access(SCRIPT, os.X_OK)
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-s", "--", str(SCRIPT.relative_to(ROOT))],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    if not out:
        pytest.skip("launcher not yet added to git")
    assert out.startswith("100755"), out


def test_launcher_has_no_personal_paths_or_secrets():
    text = SCRIPT.read_text()
    assert "/Users/" not in text and "/home/" not in text
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)  # no email address
    assert not re.search(r"(AIza|sk-ant-|sk-)[\w-]{10,}", text)  # no API key
    assert ".env" not in text  # never sources or prints .env
    assert PLACEHOLDER in text
    assert "timeout " not in text  # macOS has no `timeout` command
    assert "127.0.0.1" in text and "headless true" in text


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_make_launcher_installs_executable_copy_with_repo_path(tmp_path):
    dest = tmp_path / "My Desk" / "Regime Dashboard.command"
    dest.parent.mkdir()
    subprocess.run(
        ["make", "-s", "launcher", f"DEST={dest}"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    text = dest.read_text()
    assert PLACEHOLDER not in text
    assert f'BAKED="{ROOT}"' in text
    assert dest.stat().st_mode & stat.S_IXUSR
    subprocess.run(["bash", "-n", str(dest)], check=True)
