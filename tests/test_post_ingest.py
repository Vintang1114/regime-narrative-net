"""Generic post-ingest hook group: runs registered hooks, never lets one fail the ingest."""
from __future__ import annotations

import types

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
