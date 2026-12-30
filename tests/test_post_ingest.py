"""Generic post-ingest hook group: runs registered hooks, never lets one fail the ingest."""
from __future__ import annotations

import importlib.metadata
import os
import types

import pytest

from regime_net import ingest


def _eps(monkeypatch, eps):
    monkeypatch.setattr(ingest.importlib.metadata, "entry_points",
                        lambda group: eps if group == ingest.POST_INGEST_GROUP else [])


def test_hooks_run_with_db_path(monkeypatch, tmp_path):
    seen = []
    ok_ep = types.SimpleNamespace(name="ok", load=lambda: seen.append)
    _eps(monkeypatch, [ok_ep])
    assert ingest.run_post_ingest_hooks(tmp_path / "x.duckdb") == 1
    assert seen == [str(tmp_path / "x.duckdb")]


def test_failing_hook_is_logged_not_raised(monkeypatch, tmp_path, caplog):
    def boom(_):
        raise RuntimeError("nope")
    seen = []
    _eps(monkeypatch, [types.SimpleNamespace(name="bad", load=lambda: boom),
                       types.SimpleNamespace(name="ok", load=lambda: seen.append)])
    assert ingest.run_post_ingest_hooks(tmp_path / "x.duckdb") == 1
    assert seen and "bad" in caplog.text


def test_no_hooks_is_fine(monkeypatch, tmp_path):
    _eps(monkeypatch, [])
    assert ingest.run_post_ingest_hooks(tmp_path / "x.duckdb") == 0


@pytest.fixture(scope="module")
def owner_machine():
    """An owner's setup: flag exported and a hook installed. Module scope precedes autouse isolation."""
    calls = []
    hook = types.SimpleNamespace(name="owner", load=lambda: calls.append)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("REGIME_POST_INGEST", "1")
        mp.setattr(importlib.metadata, "entry_points", lambda **_k: [hook])
        yield calls


def test_default_ingest_calls_no_owner_hook(owner_machine, tmp_path):
    assert "REGIME_POST_INGEST" not in os.environ
    assert importlib.metadata.entry_points(group=ingest.POST_INGEST_GROUP) == []
    csv = tmp_path / "p.csv"
    csv.write_text("date,symbol,open,high,low,close,adj_close,volume\n"
                   "2024-01-02,SPY,1,1,1,1,1,1\n")
    ingest.main(["prices", "--csv", str(csv), "--db", str(tmp_path / "x.duckdb")])
    assert owner_machine == []


def test_post_ingest_switch_and_installed(monkeypatch):
    for value, on in (("1", True), (" 1 ", True), ("0", False), ("", False), ("true", False)):
        monkeypatch.setenv("REGIME_POST_INGEST", value)
        assert ingest.post_ingest_on() is on
    _eps(monkeypatch, [])
    assert not ingest.post_ingest_hooks_installed()
    _eps(monkeypatch, [types.SimpleNamespace(name="x", load=lambda: pytest.fail("must not load"))])
    assert ingest.post_ingest_hooks_installed()
