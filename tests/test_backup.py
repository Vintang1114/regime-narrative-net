"""Offline tests for regime_net.backup, on temporary databases only."""

from __future__ import annotations

import stat
import subprocess
import sys
from datetime import date

import pytest

from regime_net import backup, db, ingest
from regime_net.config import Settings


def _write(path, key: str) -> None:
    con = db.connect(path)
    con.execute("INSERT OR REPLACE INTO schema_meta VALUES ('marker', ?)", [key])
    con.close()


def _read(path) -> str:
    con = db.connect(path, read_only=True)
    try:
        return db.fetch_one(con, "SELECT value FROM schema_meta WHERE key = 'marker'")[0]
    finally:
        con.close()


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "it's here" / "regime.duckdb"
    _write(p, "one")
    return p


def test_backup_is_private_and_same_day_overwrites(path):
    first = backup.backup(path)
    assert first == path.parent / "backups" / f"regime-{date.today().isoformat()}.duckdb"
    assert _read(first) == "one"
    assert (_mode(first), _mode(first.parent)) == (0o600, 0o700)
    _write(path, "two")
    assert backup.backup(path) == first
    assert _read(first) == "two"
    assert list(first.parent.iterdir()) == [first]


def test_retention_keeps_newest_and_ignores_other_files(path):
    folder = path.parent / "backups"
    folder.mkdir()
    for day in range(1, 10):
        (folder / f"regime-2020-01-0{day}.duckdb").touch()
    other = folder / "demo-2020-01-01.duckdb"
    other.touch()
    newest = backup.backup(path)
    kept = backup.list_backups(path)
    assert len(kept) == 7 and kept[-1] == newest and kept[0].name == "regime-2020-01-04.duckdb"
    assert other.exists()


def test_failed_backup_leaves_the_earlier_one(path):
    good = backup.backup(path)
    path.write_bytes(b"garbage" * 1000)
    with pytest.raises(Exception, match="not a valid DuckDB"):
        backup.backup(path)
    assert _read(good) == "one"
    assert list(good.parent.iterdir()) == [good]


def test_restore_saves_current_and_never_overwrites_a_saved_one(path):
    backup.backup(path)
    _write(path, "two")
    backup.restore_latest(path)
    assert _read(path) == "one" and _mode(path) == 0o600
    saved = path.with_name("regime.duckdb.before-restore")
    assert _read_copy(saved) == "two" and _mode(saved) == 0o600
    _write(path, "three")
    backup.restore_latest(path)
    assert _read_copy(saved) == "two"
    assert _read_copy(path.with_name("regime.duckdb.before-restore.2")) == "three"


def _read_copy(saved):
    copy = saved.with_name("check.duckdb")
    copy.write_bytes(saved.read_bytes())
    return _read(copy)


@pytest.mark.parametrize("read_only", [False, True])
def test_restore_refuses_when_open_in_this_process(path, read_only):
    backup.backup(path)
    con = db.connect(path, read_only=read_only)
    try:
        with pytest.raises(RuntimeError, match="open or locked"):
            backup.restore_latest(path)
    finally:
        con.close()
    assert not path.with_name("regime.duckdb.before-restore").exists()


def test_restore_refuses_when_another_process_reads(path):
    backup.backup(path)
    code = "import duckdb,sys; c=duckdb.connect(sys.argv[1], read_only=True); print(1, flush=True); input()"
    proc = subprocess.Popen([sys.executable, "-c", code, str(path)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "1"
        with pytest.raises(RuntimeError, match="open or locked"):
            backup.restore_latest(path)
    finally:
        proc.communicate("\n", timeout=10)
    assert _read(path) == "one"


def test_restore_replaces_a_damaged_database_and_keeps_it(path):
    backup.backup(path)
    path.write_bytes(b"garbage" * 1000)
    backup.restore_latest(path)
    assert _read(path) == "one"
    assert path.with_name("regime.duckdb.before-restore").read_bytes().startswith(b"garbage")


def test_restore_without_backups_changes_nothing(path):
    with pytest.raises(FileNotFoundError):
        backup.restore_latest(path)
    assert _read(path) == "one"


def test_cli(path):
    backup.main(["--db", str(path)])
    _write(path, "two")
    backup.main(["--db", str(path), "--restore-latest"])
    assert _read(path) == "one"
    with pytest.raises(SystemExit, match="no database"):
        backup.main(["--db", str(path.parent / "missing.duckdb")])


def _ingest(tmp_path, fixtures_dir):
    target = tmp_path / "regime.duckdb"
    ingest.main(["prices", "--db", str(target), "--csv", str(fixtures_dir / "prices_sample.csv")])
    return target


@pytest.mark.parametrize("suspect", [[], ["bad day"]])
def test_ingest_backs_up_before_other_hooks(tmp_path, fixtures_dir, monkeypatch, suspect):
    calls = []
    monkeypatch.setenv("REGIME_NOTIFY", "1")
    monkeypatch.setenv("REGIME_POST_INGEST", "1")
    monkeypatch.setattr(ingest, "guard_after_ingest", lambda *_a: suspect)
    monkeypatch.setattr(backup, "backup", lambda *_a: calls.append("backup"))
    monkeypatch.setattr(ingest, "notify_after_ingest", lambda *_a: calls.append("notify"))
    monkeypatch.setattr(ingest, "run_post_ingest_hooks", lambda *_a: calls.append("hooks"))
    _ingest(tmp_path, fixtures_dir)
    assert calls == (["backup"] if suspect else ["backup", "notify", "hooks"])


def test_ingest_backup_on_by_default_off_with_zero_and_never_fatal(tmp_path, fixtures_dir, monkeypatch):
    assert Settings.from_env().backup
    monkeypatch.setenv("REGIME_BACKUP", "0")
    target = _ingest(tmp_path, fixtures_dir)
    assert not backup.list_backups(target)
    monkeypatch.setenv("REGIME_BACKUP", "")
    _ingest(tmp_path, fixtures_dir)
    assert len(backup.list_backups(target)) == 1

    def _boom(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(backup, "backup", _boom)
    _ingest(tmp_path, fixtures_dir)
