import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ci_status", ROOT / "scripts" / "ci_status.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

HEAD = "a" * 40
OLD = "b" * 40
URL = "https://github.com/example/repo/actions/runs/1"


def _run(sha=HEAD, status="completed", conclusion="success"):
    return json.dumps([{"headSha": sha, "status": status, "conclusion": conclusion, "url": URL}])


def _fake(*gh_answers):
    """A stand-in for ``subprocess.run``: git answers HEAD, gh gives each answer in turn (then repeats).

    An answer is the stdout text, a ``(returncode, stderr)`` pair, or an exception to raise.
    """
    answers = list(gh_answers)

    def runner(command, **kwargs):
        assert kwargs["timeout"] == ci.COMMAND_TIMEOUT
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 0, HEAD + "\n", "")
        assert command == ci.GH_COMMAND
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, tuple):
            return subprocess.CompletedProcess(command, answer[0], "", answer[1])
        return subprocess.CompletedProcess(command, 0, answer, "")

    return runner


@pytest.mark.parametrize(
    ("answer", "state", "code"),
    [
        (_run(), "green", 0),
        (_run(conclusion="failure"), "red", 1),
        (_run(conclusion="cancelled"), "red", 1),
        (_run(status="in_progress", conclusion=""), "pending", 2),
        (_run(status="queued", conclusion=""), "pending", 2),
        (_run(sha=OLD), "stale", 2),
        (_run(sha=OLD, status="in_progress", conclusion=""), "stale", 2),
        ("[]", "stale", 2),
        (FileNotFoundError("gh"), "unavailable", 3),
        (subprocess.TimeoutExpired("gh", 30), "unavailable", 3),
        ((4, "To get started with GitHub CLI, please run: gh auth login\n"), "unavailable", 3),
        ("not json", "unavailable", 3),
        ('{"headSha": "x"}', "unavailable", 3),
        ('[{"headSha": "x"}]', "unavailable", 3),
        ("[null]", "unavailable", 3),
    ],
)
def test_states_and_exit_codes(answer, state, code, monkeypatch, capsys):
    monkeypatch.setattr(ci.subprocess, "run", _fake(answer))
    assert ci.main([]) == code
    out = capsys.readouterr().out
    assert out.startswith(f"{state}: ") and out.count("\n") == 1
    if state == "red":
        assert URL in out


def _clock():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    return sleep, lambda: now[0]


def test_wait_polls_through_stale_and_pending_until_done():
    sleep, clock = _clock()
    runner = _fake(_run(sha=OLD), _run(status="queued", conclusion=""), _run())
    assert ci.wait(900, runner, sleep, clock)[0] == "green"
    assert clock() == 2 * ci.POLL_SECONDS


def test_wait_stops_at_the_timeout():
    sleep, clock = _clock()
    assert ci.wait(75, _fake(_run(sha=OLD)), sleep, clock)[0] == "stale"
    assert clock() == 75


@pytest.mark.parametrize("answer", [_run(conclusion="failure"), FileNotFoundError("gh")])
def test_wait_does_not_poll_a_final_answer(answer):
    sleep, clock = _clock()
    ci.wait(900, _fake(answer), sleep, clock)
    assert clock() == 0
