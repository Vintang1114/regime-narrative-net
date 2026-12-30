"""Offline tests for regime_net.notify: synthetic DB, subprocess mocked, state in tmp_path."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from regime_net import db, evaluate, ingest, notify
from regime_net.config import Settings


def _alert(model="vol_spike_20d", date="2026-12-29", on_today=True, on_prev=False):
    return notify.ModelAlert(model=model, date=date, prev_date="2026-12-28", on_today=on_today,
                             on_prev=on_prev, score=3.0, threshold=2.0)


def _long_prices(returns):
    prices = np.exp(returns.cumsum()) * 100
    long = prices.reset_index().melt(id_vars="ts", var_name="symbol", value_name="adj_close")
    return long.assign(open=long["adj_close"], high=long["adj_close"], low=long["adj_close"],
                       close=long["adj_close"], volume=1000, source="synthetic")


def _write_db(path, returns):
    long = _long_prices(returns)
    con = db.connect(path)
    try:
        ingest.ingest_prices(con, long)
    finally:
        con.close()


# --------------------------------------------------------------------------- alerts


def test_alerts_from_predictions_reads_last_two_days():
    idx = pd.bdate_range("2026-12-24", periods=3)
    def p(alerts):
        return pd.DataFrame({"score": [1.0, 2.0, 3.0], "threshold": 1.5, "alert": alerts}, index=idx)
    preds = {"vol_spike_20d": p([False, False, True]), "hankel_dmd_shift": p([True, True, True]),
             "dmd_recon_error": p([False, True, False]), "vol_spike_persist3": p([False, False, False])}
    alerts = notify.alerts_from_predictions(preds)
    assert [a.model for a in alerts] == list(evaluate.REPORTED)
    by = {a.model: a for a in alerts}
    assert by["vol_spike_20d"].date == idx[-1].date().isoformat()
    assert by["vol_spike_20d"].prev_date == idx[-2].date().isoformat()
    assert [a.model for a in notify.new_alerts(alerts)] == ["vol_spike_20d"]


def test_alerts_today_on_synthetic_db_matches_evaluate(tmp_path, synthetic_returns):
    returns = synthetic_returns(n=700, crash_at=640)
    path = tmp_path / "regime.duckdb"
    _write_db(path, returns)
    cfg = evaluate.WalkForwardConfig(min_train=300)
    alerts = notify.alerts_today(path, cfg=cfg)
    assert [a.model for a in alerts] == list(evaluate.REPORTED)
    con = db.connect(path, read_only=True)
    loaded = db.load_log_returns(con)
    con.close()
    preds = notify.predictions(loaded, cfg)
    for a in alerts:
        p = preds[a.model]
        assert a.date == p.index[-1].date().isoformat() == loaded.index[-1].date().isoformat()
        assert a.on_today == bool(p["alert"].iloc[-1]) and a.on_prev == bool(p["alert"].iloc[-2])
        assert a.threshold == pytest.approx(float(p["threshold"].iloc[-1]))
    persist = preds["vol_spike_persist3"]
    assert (persist["threshold"] == preds["vol_spike_20d"]["threshold"]).all()


def test_alerts_today_empty_db(tmp_path):
    path = tmp_path / "empty.duckdb"
    db.connect(path).close()
    assert notify.alerts_today(path) == []


def test_message_is_plain_and_says_research_only():
    msg = notify.message(_alert(date="2026-12-29"))
    assert msg == "vol_spike_20d turned on (2026-12-29). Research signal, not advice."


# --------------------------------------------------------------------------- escaping and send


@pytest.mark.parametrize("text, literal", [
    ('plain', '"plain"'),
    ('say "hi"', '"say \\"hi\\""'),
    ('back\\slash', '"back\\\\slash"'),
    ('\\" end', '"\\\\\\" end"'),
    ('two\nlines\t ok', '"two lines ok"'),
])
def test_applescript_string_escapes(text, literal):
    assert notify.applescript_string(text) == literal


def test_send_uses_argument_list(monkeypatch):
    calls = []

    def fake_run(args, **kw):
        calls.append((args, kw))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(notify.sys, "platform", "darwin")
    monkeypatch.setattr(notify.subprocess, "run", fake_run)
    assert notify.send('T "x"', 'a"; do shell script "rm -rf ~" --\\') is True
    (args, kw), = calls
    assert args[:2] == ["osascript", "-e"] and len(args) == 3
    assert args[2] == ('display notification "a\\"; do shell script \\"rm -rf ~\\" --\\\\" '
                       'with title "T \\"x\\""')
    assert "shell" not in kw


def test_send_noop_off_darwin(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("must not run")

    monkeypatch.setattr(notify.sys, "platform", "linux")
    monkeypatch.setattr(notify.subprocess, "run", boom)
    assert notify.send("t", "m") is False


@pytest.mark.parametrize("result", [OSError("no osascript"), subprocess.TimeoutExpired("osascript", 10),
                                    subprocess.CompletedProcess([], 1)])
def test_send_failures_return_false(monkeypatch, result):
    def fake_run(*_a, **_k):
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(notify.sys, "platform", "darwin")
    monkeypatch.setattr(notify.subprocess, "run", fake_run)
    assert notify.send("t", "m") is False


# --------------------------------------------------------------------------- dedup state


def test_state_dedups_same_model_and_date(tmp_path):
    state = tmp_path / notify.STATE_FILE
    sent = []
    def sender(t, m):
        return sent.append((t, m)) or True
    alerts = [_alert(), _alert("hankel_dmd_shift", on_prev=True), _alert("dmd_recon_error", on_today=False)]
    assert notify.notify_new(alerts, state, sender=sender) == [notify.message(alerts[0])]
    assert notify.notify_new(alerts, state, sender=sender) == []
    assert len(sent) == 1 and sent[0][0] == notify.TITLE
    assert json.loads(state.read_text())["sent"] == ["vol_spike_20d|2026-12-29"]
    # A new date for the same model is a new alert.
    assert notify.notify_new([_alert(date="2027-01-04")], state, sender=sender)
    assert len(sent) == 2


def test_dry_run_sends_and_records_nothing(tmp_path):
    state = tmp_path / notify.STATE_FILE
    def boom(*_a):
        raise AssertionError("must not send")
    assert notify.notify_new([_alert()], state, dry_run=True, sender=boom) == [notify.message(_alert())]
    assert not state.exists()


def test_failed_send_is_not_recorded(tmp_path):
    state = tmp_path / notify.STATE_FILE
    notify.notify_new([_alert()], state, sender=lambda t, m: False)
    assert notify.load_state(state) == []


def test_corrupt_state_is_ignored(tmp_path):
    state = tmp_path / notify.STATE_FILE
    state.write_text("{not json")
    assert notify.load_state(state) == []
    state.write_text('["a list"]')
    assert notify.load_state(state) == []


def test_state_path_is_next_to_db(tmp_path):
    expected = (tmp_path / "x" / "notify_state.json").resolve()
    assert notify.state_path(tmp_path / "x" / "regime.duckdb") == expected


# --------------------------------------------------------------------------- ingest hook


def test_regime_notify_setting_off_by_default(monkeypatch):
    monkeypatch.delenv("REGIME_NOTIFY", raising=False)
    assert Settings.from_env(load_dotenv_file=False).notify is False
    monkeypatch.setenv("REGIME_NOTIFY", "0")
    assert Settings.from_env(load_dotenv_file=False).notify is False
    monkeypatch.setenv("REGIME_NOTIFY", "1")
    assert Settings.from_env(load_dotenv_file=False).notify is True


def _csv(tmp_path, synthetic_returns):
    prices = _long_prices(synthetic_returns(n=30, crash_at=5, crash_len=5))
    prices = prices.drop(columns="source").rename(columns={"ts": "date"})
    path = tmp_path / "p.csv"
    prices.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("flag, expected", [("", 0), ("0", 0), ("1", 1)])
def test_ingest_calls_notify_only_when_enabled(monkeypatch, tmp_path, synthetic_returns, flag, expected):
    monkeypatch.setenv("REGIME_NOTIFY", flag)
    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")   # the CSV's symbols, so the guard passes
    monkeypatch.setattr("dotenv.load_dotenv", lambda **_k: False)
    calls = []
    monkeypatch.setattr(notify, "run_safely", lambda *a, **k: calls.append(a))
    csv = _csv(tmp_path, synthetic_returns)
    ingest.main(["prices", "--csv", str(csv), "--db", str(tmp_path / "r.duckdb")])
    assert len(calls) == expected


def test_notify_failure_never_fails_ingest(monkeypatch, tmp_path, synthetic_returns):
    monkeypatch.setenv("REGIME_NOTIFY", "1")
    monkeypatch.setattr("dotenv.load_dotenv", lambda **_k: False)

    def boom(*_a, **_k):
        raise RuntimeError("scoring broke")

    monkeypatch.setattr(notify, "run", boom)
    monkeypatch.setattr(notify, "send", boom)
    path = tmp_path / "r.duckdb"
    ingest.main(["prices", "--csv", str(_csv(tmp_path, synthetic_returns)), "--db", str(path)])
    con = db.connect(path, read_only=True)
    assert db.fetch_one(con, "SELECT count(*) FROM prices")[0] > 0
    con.close()
