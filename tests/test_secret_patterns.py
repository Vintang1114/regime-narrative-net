"""The shared secret-pattern list, the leak scan and the versioned pre-push hook.

Every fake key is built at runtime by string concatenation, so no literal key is ever in the repo.
All git repos live in tmp_path; the "remote" is a local bare repo, so nothing touches the network.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ROOT / "scripts" / "secret_patterns.txt"
LEAK_SCAN = ROOT / "scripts" / "leak_scan.sh"
HOOK = ROOT / "scripts" / "pre-push"
MAKEFILE = ROOT / "Makefile"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")


def _fake_keys() -> dict[str, str]:
    """One fake key per format, assembled from pieces so the source never holds a key."""
    alnum = "aB3dE5gH7jK9mN1pQ2rS4tU6vW8xY0zC"  # 32 characters
    return {
        "google": "AI" + "za" + "Sy" + alnum + "_-x",
        "anthropic": "sk-" + "ant-" + "api03-" + alnum,
        "openai": "sk" + "-" + alnum + "Zz12",
        "github": "gh" + "p_" + alnum + "Qq99",
        "aws": "AK" + "IA" + "ABCDEFGH23456789",
        "slack": "xo" + "xb-" + "1234567890-abcdefghij",
        "private_key": "-----BEGIN " + "RSA PRIVATE " + "KEY-----",
    }


def _patterns() -> list[str]:
    lines = PATTERNS.read_text().splitlines()
    return [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def _git_env(home: Path) -> dict[str, str]:
    """A git environment that ignores the owner's config and any repo the tests run inside."""
    # GITHUB_ACTIONS is dropped too: the scan adds a ::error:: line under Actions, tested separately.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k != "GITHUB_ACTIONS"}
    env.update(
        HOME=str(home),
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.invalid",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.invalid",
    )
    return env


def _run(args: list[str], cwd: Path, env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, env=env, check=check, capture_output=True, text=True, timeout=60)


def _git(cwd: Path, env: dict[str, str], *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return _run(["git", *args], cwd, env, check)


def _copy_tooling(repo: Path) -> None:
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    for src in (PATTERNS, LEAK_SCAN, HOOK):
        shutil.copy2(src, repo / "scripts" / src.name)
    shutil.copy2(MAKEFILE, repo / "Makefile")


def _new_repo(path: Path, env: dict[str, str]) -> Path:
    path.mkdir(parents=True)
    _git(path, env, "init", "-q", "-b", "main")
    return path


# --- The pattern list -----------------------------------------------------------------------------


def test_pattern_list_has_all_seven_formats():
    pats = _patterns()
    assert len(pats) == 7
    for prefix in ("AIza", "sk-ant-", "sk-[", "gh[pousr]_", "AKIA", "xox[baprs]-", "-----BEGIN "):
        assert any(p.startswith(prefix) for p in pats), prefix


@pytest.mark.parametrize("kind", sorted(_fake_keys()))
def test_each_fake_key_matches_a_pattern(kind, tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text(f"value = {_fake_keys()[kind]}\n")
    pat_file = tmp_path / "pats"
    pat_file.write_text("\n".join(_patterns()) + "\n")
    proc = subprocess.run(["grep", "-qE", "-f", str(pat_file), str(sample)], timeout=30)
    assert proc.returncode == 0, kind


def test_pattern_file_does_not_match_itself(tmp_path):
    pat_file = tmp_path / "pats"
    pat_file.write_text("\n".join(_patterns()) + "\n")
    proc = subprocess.run(
        ["grep", "-nE", "-f", str(pat_file), str(PATTERNS)], capture_output=True, timeout=30
    )
    assert proc.returncode == 1, proc.stdout


# --- The leak scan (make leak-scan and CI) --------------------------------------------------------


@needs_git
@pytest.mark.parametrize("kind", sorted(_fake_keys()))
def test_leak_scan_catches_each_fake_key(kind, tmp_path):
    env = _git_env(tmp_path)
    repo = _new_repo(tmp_path / "repo", env)
    _copy_tooling(repo)
    (repo / "config.py").write_text(f'TOKEN = "{_fake_keys()[kind]}"\n')
    _git(repo, env, "add", ".")
    proc = _run(["sh", "scripts/leak_scan.sh"], repo, env, check=False)
    assert proc.returncode == 1, (kind, proc.stdout, proc.stderr)
    assert proc.stdout.strip() == "config.py:1"  # file:line only, never the key
    assert _fake_keys()[kind] not in proc.stdout + proc.stderr


@needs_git
def test_leak_scan_adds_an_actions_error_line_under_ci(tmp_path):
    env = {**_git_env(tmp_path), "GITHUB_ACTIONS": "true"}
    repo = _new_repo(tmp_path / "repo", env)
    _copy_tooling(repo)
    key = _fake_keys()["aws"] if "aws" in _fake_keys() else next(iter(_fake_keys().values()))
    (repo / "config.py").write_text(f'TOKEN = "{key}"\n')
    _git(repo, env, "add", ".")
    proc = _run(["sh", "scripts/leak_scan.sh"], repo, env, check=False)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1 and "config.py:1" in out and "::error::" in out
    assert key not in out


@needs_git
def test_leak_scan_passes_on_clean_repo_holding_the_pattern_file(tmp_path):
    env = _git_env(tmp_path)
    repo = _new_repo(tmp_path / "repo", env)
    _copy_tooling(repo)
    (repo / "README.md").write_text("Nothing secret here; see scripts/secret_patterns.txt.\n")
    _git(repo, env, "add", ".")
    proc = _run(["sh", "scripts/leak_scan.sh"], repo, env, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "no matches" in proc.stdout


@needs_git
@needs_make
def test_make_leak_scan_passes_on_the_real_tree():
    proc = subprocess.run(["make", "-s", "leak-scan"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_ci_and_make_use_the_shared_scan():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    assert "sh scripts/leak_scan.sh" in workflow
    assert "sh scripts/leak_scan.sh" in MAKEFILE.read_text()
    assert "secret_patterns.txt" in LEAK_SCAN.read_text()
    assert "secret_patterns.txt" in HOOK.read_text()


def test_ci_and_make_audit_the_locked_dependencies():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    command = "-m pip_audit -r requirements.txt --no-deps --disable-pip --ignore-vuln CVE-2026-137940"
    assert f"run: python {command}\n" in workflow
    assert f"\n\t$(PY) {command}\n" in MAKEFILE.read_text()
    pin = re.search(r'"pip-audit==[0-9.]+"', (ROOT / "pyproject.toml").read_text()).group(0)
    assert f"python -m pip install {pin}" in workflow


# --- The pre-push hook ----------------------------------------------------------------------------


@pytest.fixture
def clone(tmp_path):
    """A clone of a bare remote with the hook installed by `make hooks`."""
    if shutil.which("git") is None or shutil.which("make") is None:
        pytest.skip("git and make are needed")
    env = _git_env(tmp_path)
    remote = tmp_path / "remote.git"
    _git(tmp_path, env, "init", "-q", "--bare", "-b", "main", str(remote))
    seed = _new_repo(tmp_path / "seed", env)
    _copy_tooling(seed)
    (seed / ".env.example").write_text("GEMINI_API_KEY=\n")
    _git(seed, env, "add", ".")
    _git(seed, env, "commit", "-q", "-m", "seed")
    _git(seed, env, "push", "-q", str(remote), "main")
    work = tmp_path / "work"
    _git(tmp_path, env, "clone", "-q", str(remote), str(work))
    proc = _run(["make", "-s", "hooks"], work, env)
    hook = work / ".git" / "hooks" / "pre-push"
    assert hook.read_text() == HOOK.read_text(), proc.stdout
    assert os.access(hook, os.X_OK)
    return work, env


def _commit_and_push(work: Path, env: dict[str, str], name: str, text: str, msg: str = "change"):
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    _git(work, env, "add", "-f", name)
    _git(work, env, "commit", "-q", "-m", msg)
    return _git(work, env, "push", "origin", "HEAD:main", check=False)


def _remote_head(work: Path, env: dict[str, str]) -> str:
    return _git(work, env, "ls-remote", "origin", "refs/heads/main").stdout.split()[0]


def test_hook_allows_a_clean_push(clone):
    work, env = clone
    before = _remote_head(work, env)
    proc = _commit_and_push(work, env, "notes.md", "plain text\n")
    assert proc.returncode == 0, proc.stderr
    assert _remote_head(work, env) != before


@pytest.mark.parametrize("kind", sorted(_fake_keys()))
def test_hook_blocks_a_fake_key(clone, kind):
    work, env = clone
    before = _remote_head(work, env)
    key = _fake_keys()[kind]
    proc = _commit_and_push(work, env, "src/settings.py", f'KEY = "{key}"\n')
    assert proc.returncode != 0
    assert "possible secret in src/settings.py" in proc.stderr
    assert key not in proc.stderr
    assert _remote_head(work, env) == before


def test_hook_blocks_a_key_added_then_removed(clone):
    work, env = clone
    before = _remote_head(work, env)
    (work / "a.txt").write_text(_fake_keys()["github"] + "\n")
    _git(work, env, "add", "a.txt")
    _git(work, env, "commit", "-q", "-m", "add")
    proc = _commit_and_push(work, env, "a.txt", "gone\n")
    assert proc.returncode != 0
    assert _remote_head(work, env) == before


@pytest.mark.parametrize("name", [".env", "sub/.env", ".env.local", "data/regime.duckdb"])
def test_hook_blocks_env_and_duckdb_files(clone, name):
    work, env = clone
    before = _remote_head(work, env)
    proc = _commit_and_push(work, env, name, "X=1\n")
    assert proc.returncode != 0
    assert name in proc.stderr
    assert _remote_head(work, env) == before


def test_hook_allows_env_example(clone):
    work, env = clone
    proc = _commit_and_push(work, env, ".env.example", "GEMINI_API_KEY=\nGEMINI_MODEL=\n")
    assert proc.returncode == 0, proc.stderr


def test_hook_blocks_a_term_from_blocked_terms(clone):
    work, env = clone
    info = work / ".git" / "info"
    info.mkdir(exist_ok=True)
    (info / "blocked-terms").write_text("# local only\n\nexample-private-term\n")
    before = _remote_head(work, env)
    proc = _commit_and_push(work, env, "doc.md", "Mentions EXAMPLE-Private-Term in passing.\n")
    assert proc.returncode != 0
    assert "blocked private term in doc.md" in proc.stderr
    assert _remote_head(work, env) == before


def test_hook_blocks_a_term_in_the_commit_message(clone):
    work, env = clone
    (work / ".git" / "info").mkdir(exist_ok=True)
    (work / ".git" / "info" / "blocked-terms").write_text("example-private-term\n")
    proc = _commit_and_push(work, env, "doc.md", "clean\n", msg="about example-private-term")
    assert proc.returncode != 0
    assert "commit message" in proc.stderr


def test_hook_without_blocked_terms_file_allows_the_term(clone):
    work, env = clone
    proc = _commit_and_push(work, env, "doc.md", "example-private-term\n")
    assert proc.returncode == 0, proc.stderr


def test_hook_checks_a_new_branch(clone):
    work, env = clone
    _git(work, env, "checkout", "-q", "-b", "feature")
    (work / "k.txt").write_text(_fake_keys()["aws"] + "\n")
    _git(work, env, "add", "k.txt")
    _git(work, env, "commit", "-q", "-m", "k")
    proc = _git(work, env, "push", "origin", "feature", check=False)
    assert proc.returncode != 0
    assert "possible secret in k.txt" in proc.stderr


@needs_git
@needs_make
def test_make_hooks_keeps_an_existing_different_hook(tmp_path):
    env = _git_env(tmp_path)
    repo = _new_repo(tmp_path / "repo", env)
    _copy_tooling(repo)
    old = repo / ".git" / "hooks" / "pre-push"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("#!/bin/sh\nexit 0\n")
    _run(["make", "-s", "hooks"], repo, env)
    assert old.read_text() == HOOK.read_text()
    backups = list(old.parent.glob("pre-push.bak.*"))
    assert len(backups) == 1 and backups[0].read_text() == "#!/bin/sh\nexit 0\n"
    _run(["make", "-s", "hooks"], repo, env)  # same hook again: no second backup
    assert len(list(old.parent.glob("pre-push.bak.*"))) == 1
