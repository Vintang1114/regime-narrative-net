"""Missed-refresh check. Synthetic DBs, fixed dates, and a fake sender: no notification is ever sent."""

import json
import os
from datetime import date

import pandas as pd
import pytest

from regime_net import db, freshness, launchagent, notify


class FakeSend:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def __call__(self, title, message):
        self.calls.append((title, message))
        return self.ok


@pytest.fixture(autouse=True)
def _no_real_send(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("a real notification was attempted")
    monkeypatch.setattr(notify, "send", boom)


def _db(path, days, suspects=()):
    con = db.connect(path)
    ts = pd.to_datetime(list(days))
    db.upsert_prices(con, pd.DataFrame({"symbol": "SPY", "ts": ts, "open": 1.0, "high": 1.0, "low": 1.0,
                                        "close": 1.0, "adj_close": 1.0, "volume": 1, "source": "synthetic"}))
    for d, sym, reason in suspects:
        con.execute("INSERT INTO suspect_days VALUES (?, ?, ?)", [date.fromisoformat(d), sym, reason])
    con.close()
    return path


def _exit(home, code):
    path = freshness.exit_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{code}\n")


def test_trading_days_skip_weekends_and_holidays():
    assert freshness.trading_days_behind(date(2026, 12, 29), date(2026, 12, 29)) == 0
    assert freshness.trading_days_behind(date(2026, 12, 30), date(2026, 12, 29)) == 0
    # Fri 2026-12-18 -> Tue 12-22: Mon and Tue
    assert freshness.trading_days_behind(date(2026, 12, 18), date(2026, 12, 22)) == 2
    # Thu 12-24 -> Mon 12-28: Christmas (Fri) and the weekend do not count
    assert freshness.trading_days_behind(date(2026, 12, 24), date(2026, 12, 28)) == 1
    assert not freshness.is_trading_day(date(2026, 7, 3))   # Independence Day observed
    assert freshness.is_trading_day(date(2026, 11, 27))      # early close is still a trading day


def test_holiday_list_is_weekdays_only():
    assert all(d.weekday() < 5 for d in freshness.NYSE_HOLIDAYS)


def test_status_reads_db_exit_code_suspects_and_backups(tmp_path):
    home = tmp_path / "home"
    path = _db(tmp_path / "data" / "r.duckdb", ["2026-12-21", "2026-12-22"],
               [("2026-12-22", "SPY", "zero or missing volume"), ("2026-11-01", "SPY", "old")])
    _exit(home, 0)
    backups = tmp_path / "data" / "backups"
    backups.mkdir()
    old, new = backups / "regime-2026-12-01.duckdb", backups / "regime-20261222.duckdb"
    old.write_text("x")
    new.write_text("x")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    s = freshness.status(path, date(2026, 12, 29), home)
    assert s.latest == date(2026, 12, 22) and s.behind == 4 and s.stale
    assert s.exit_code == 0 and not s.refresh_errored and s.refreshed_at is not None
    assert s.suspect == ["SPY: zero or missing volume"]
    assert s.suspect_recent == [(date(2026, 12, 22), 1)]
    assert (s.backup, s.backup_date) == ("regime-20261222.duckdb", date(2026, 12, 22))
    assert s.db_error is None


def test_status_without_db_exit_file_or_backups(tmp_path):
    s = freshness.status(tmp_path / "none.duckdb", date(2026, 12, 29), tmp_path / "home")
    assert s.latest is None and s.behind is None and s.db_error == "no database"
    assert s.exit_code is None and s.backup is None and not freshness.problems(s)


def test_unreadable_exit_code_counts_as_failure(tmp_path):
    home = tmp_path / "home"
    _exit(home, "garbage")
    assert freshness.status(tmp_path / "x.duckdb", date(2026, 12, 29), home).refresh_errored


def test_status_on_db_without_suspect_table(tmp_path):
    path = _db(tmp_path / "r.duckdb", ["2026-12-29"])
    con = db.connect(path)
    con.execute("DROP TABLE suspect_days")
    con.close()
    s = freshness.status(path, date(2026, 12, 29), tmp_path / "home")
    assert s.behind == 0 and s.suspect == [] and s.suspect_recent == []


def test_fresh_and_ok_sends_nothing(tmp_path):
    home, send = tmp_path / "home", FakeSend()
    path = _db(tmp_path / "r.duckdb", ["2026-12-24"])
    _exit(home, 0)
    # 2 trading days behind (28th, 29th) is still within the limit
    assert freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send) is None
    assert not send.calls and not freshness.state_path(path).exists()


def test_stale_data_alerts_once_per_day(tmp_path):
    home, send = tmp_path / "home", FakeSend()
    path = _db(tmp_path / "r.duckdb", ["2026-12-22"])
    msg = freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send)
    assert msg == "Prices are 4 trading days behind (latest 22 Dec 2026)."
    assert send.calls == [(freshness.TITLE, msg)]
    assert freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send) is None
    assert len(send.calls) == 1
    assert json.loads(freshness.state_path(path).read_text())["sent"] == ["2026-12-29"]
    freshness.check_and_alert(path, date(2026, 12, 30), home, sender=send)
    assert len(send.calls) == 2


def test_refresh_error_alerts_even_when_data_is_current(tmp_path):
    home, send = tmp_path / "home", FakeSend()
    path = _db(tmp_path / "r.duckdb", ["2026-12-29"])
    _exit(home, 1)
    msg = freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send)
    assert msg == "The last daily refresh failed (exit code 1)." and len(send.calls) == 1


def test_failed_send_is_not_recorded(tmp_path):
    home, send = tmp_path / "home", FakeSend(ok=False)
    path = _db(tmp_path / "r.duckdb", ["2026-12-01"])
    freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send)
    freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send)
    assert len(send.calls) == 2 and not freshness.state_path(path).exists()


def test_cli_alert_uses_db_and_home(tmp_path, monkeypatch, capsys):
    home, send = tmp_path / "home", FakeSend()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(freshness.notify, "send", send)
    path = _db(tmp_path / "r.duckdb", ["2020-01-02"])
    freshness.main(["--db", str(path), "--alert"])
    out = capsys.readouterr().out
    assert "Latest price date: 2020-01-02" in out and "Alert: Prices are" in out
    assert len(send.calls) == 1
    freshness.main(["--db", str(path)])
    assert "Alert" not in capsys.readouterr().out and len(send.calls) == 1


def test_exit_file_is_where_the_launchagent_writes_it(tmp_path):
    script = launchagent.refresh_command(tmp_path / "venv", tmp_path / "home")
    assert f"echo $? > {freshness.exit_file(tmp_path / 'home')};" in script


# --- installed health checks (regime_net.health_checks entry points), faked here ---------------------------

def _ep(name, fn):
    import types
    return types.SimpleNamespace(name=name, load=lambda: fn)


def _boom(_db_path):
    raise RuntimeError("secret detail")


def _install_checks(monkeypatch, eps):
    real = freshness.importlib.metadata.entry_points

    def fake(**kw):
        return eps if kw.get("group") == freshness.HEALTH_CHECK_GROUP else real(**kw)
    monkeypatch.setattr(freshness.importlib.metadata, "entry_points", fake)


def test_no_installed_checks_give_no_rows(tmp_path):
    assert freshness.plugin_rows(tmp_path / "r.duckdb") == []
    assert freshness.alert_health_checks(tmp_path / "r.duckdb", date(2026, 12, 30), FakeSend()) == []


def test_plugin_rows_ok_failing_and_raising(tmp_path, monkeypatch):
    seen = []
    def good(db_path):
        seen.append(db_path)
        return [(True, "Good thing is fine.")]
    _install_checks(monkeypatch, [
        _ep("good", good),
        _ep("bad", lambda _p: [(False, "Bad thing is behind.")]),
        _ep("raises", _boom),
        _ep("wrong", lambda _p: "not a list"),
    ])
    path = tmp_path / "r.duckdb"
    assert freshness.plugin_rows(path) == [
        (True, "Good thing is fine."), (False, "Bad thing is behind."),
        (False, "raises check failed: RuntimeError"), (False, "wrong check failed: TypeError")]
    assert seen == [str(path)]


def test_check_that_cannot_load_fails_closed(tmp_path, monkeypatch):
    import types

    def load():
        raise ImportError("gone")
    _install_checks(monkeypatch, [types.SimpleNamespace(name="missing", load=load)])
    assert freshness.plugin_rows(tmp_path / "r.duckdb") == [(False, "missing check failed: ImportError")]


def test_health_check_alerts_once_per_day_per_problem(tmp_path, monkeypatch):
    _install_checks(monkeypatch, [_ep("good", lambda _p: [(True, "fine")]),
                                  _ep("bad", lambda _p: [(False, "Bad thing is behind.")]),
                                  _ep("raises", _boom)])
    path, send = tmp_path / "r.duckdb", FakeSend()
    msgs = freshness.alert_health_checks(path, date(2026, 12, 30), send)
    assert msgs == ["Bad thing is behind.", "raises check failed: RuntimeError"]
    assert send.calls == [(freshness.TITLE, m) for m in msgs]
    assert freshness.alert_health_checks(path, date(2026, 12, 30), send) == []
    assert len(send.calls) == 2
    assert (tmp_path / freshness.HEALTH_STATE_FILE).exists()
    assert not freshness.state_path(path).exists()   # the freshness state is left alone
    assert len(freshness.alert_health_checks(path, date(2026, 12, 31), send)) == 2   # a new day alerts again


def test_failed_health_check_send_is_retried(tmp_path, monkeypatch):
    _install_checks(monkeypatch, [_ep("bad", lambda _p: [(False, "behind")])])
    path, send = tmp_path / "r.duckdb", FakeSend(ok=False)
    assert freshness.alert_health_checks(path, date(2026, 12, 30), send) == []
    assert freshness.alert_health_checks(path, date(2026, 12, 30), send) == []
    assert len(send.calls) == 2 and not (tmp_path / freshness.HEALTH_STATE_FILE).exists()


def test_health_check_alert_is_independent_of_freshness_alert(tmp_path, monkeypatch):
    home, send = tmp_path / "home", FakeSend()
    path = _db(tmp_path / "r.duckdb", ["2026-12-01"])
    _install_checks(monkeypatch, [_ep("bad", lambda _p: [(False, "behind")])])
    assert freshness.check_and_alert(path, date(2026, 12, 29), home, sender=send)
    assert freshness.alert_health_checks(path, date(2026, 12, 29), send) == ["behind"]
    assert len(send.calls) == 2


def test_cli_alert_runs_health_checks(tmp_path, monkeypatch, capsys):
    home, send = tmp_path / "home", FakeSend()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(freshness.notify, "send", send)
    _exit(home, 0)
    path = _db(tmp_path / "r.duckdb", [date.today().isoformat()])
    _install_checks(monkeypatch, [_ep("bad", lambda _p: [(False, "Something is behind.")])])
    freshness.main(["--db", str(path)])
    assert "NOT OK: Something is behind." in capsys.readouterr().out and not send.calls
    freshness.main(["--db", str(path), "--alert"])
    assert "Health check alert: Something is behind." in capsys.readouterr().out
    assert send.calls == [(freshness.TITLE, "Something is behind.")]


SECRET = "/secret/path-xyz"
SWITCHES = ("REGIME_POST_INGEST", "REGIME_NOTIFY", "REGIME_BACKUP_DIR")


def _switches(monkeypatch, tmp_path, post="", notify_on="", backup_dir="", hooks=False, agent=False):
    """Set all three switches (empty = off, so a real .env cannot fill them) and fake the installs."""
    for name, value in zip(SWITCHES, (post, notify_on, backup_dir), strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(freshness.ingest, "post_ingest_hooks_installed", lambda: hooks)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    if agent:
        launchagent.plist_path(home).parent.mkdir(parents=True, exist_ok=True)
        launchagent.plist_path(home).write_bytes(b"")
    return home


@pytest.mark.parametrize("post, hooks, ok", [("1", True, True), ("1", False, True),
                                             ("", True, False), ("", False, True), ("0", True, False)])
def test_post_ingest_switch(monkeypatch, tmp_path, post, hooks, ok):
    home = _switches(monkeypatch, tmp_path, post=post, hooks=hooks)
    row = freshness.switch_rows(home=home)[0]
    off = "Post-ingest hooks: off (add REGIME_POST_INGEST=1 to .env to run them after each refresh)."
    assert row == (ok, "Post-ingest hooks: on." if post == "1" else off)


@pytest.mark.parametrize("notify_on, agent, ok", [("1", True, True), ("1", False, True),
                                                  ("", True, False), ("", False, True)])
def test_notify_switch(monkeypatch, tmp_path, notify_on, agent, ok):
    home = _switches(monkeypatch, tmp_path, notify_on=notify_on, agent=agent)
    ok_row, text = freshness.switch_rows(home=home)[1]
    assert ok_row is ok and text.startswith(f"Mac notifications: {'on' if notify_on else 'off'}")
    assert "REGIME_NOTIFY=1" in text


@pytest.mark.parametrize("backup_dir, word", [(SECRET, "set"), ("", "not set")])
def test_backup_dir_switch_is_informational_and_hides_the_path(monkeypatch, tmp_path, backup_dir, word):
    home = _switches(monkeypatch, tmp_path, backup_dir=backup_dir, hooks=True, agent=True)
    rows = freshness.switch_rows(home=home)
    assert rows[2] == (True, f"Second backup folder: {word} (REGIME_BACKUP_DIR).")
    assert SECRET not in repr(rows) and "path-xyz" not in repr(rows)


def test_cli_shows_switches_without_values(tmp_path, monkeypatch, capsys):
    home = _switches(monkeypatch, tmp_path, post="1", notify_on="", backup_dir=SECRET, hooks=True, agent=True)
    _exit(home, 0)
    path = _db(tmp_path / "r.duckdb", [date.today().isoformat()])
    freshness.main(["--db", str(path)])
    out = capsys.readouterr().out
    assert "ok: Post-ingest hooks: on." in out
    assert "WARNING: Mac notifications: off" in out
    assert "ok: Second backup folder: set (REGIME_BACKUP_DIR)." in out
    assert "path-xyz" not in out and "/secret" not in out
