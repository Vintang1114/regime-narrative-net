"""Offline tests for regime_net.backup, on temporary databases only."""

from __future__ import annotations

import stat
import subprocess
import sys
from datetime import date

import pytest

from regime_net import backup, db, freshness, ingest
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


def _rows(path, prices: int, journal: int | None = None) -> None:
    con = db.connect(path)
    con.execute("DELETE FROM prices")
    con.execute("INSERT INTO prices (symbol, ts, close, adj_close, source, ingested_at) "
                "SELECT 'SPY', DATE '2020-01-01' + i::INT, 1, 1, 'test', now() "
                f"FROM range({prices}) t(i)")
    con.execute("DROP TABLE IF EXISTS extra_rows")
    if journal is not None:
        con.execute(f"CREATE TABLE extra_rows AS SELECT * FROM range({journal})")
    con.close()


def _old_copies(path, folder, n=8):
    """``n`` older good copies of ``path`` in ``folder``."""
    folder.mkdir(exist_ok=True)
    for day in range(1, n + 1):
        (folder / f"regime-2020-01-0{day}.duckdb").write_bytes(path.read_bytes())


@pytest.mark.parametrize(("prices", "journal"), [(0, 3), (5, 2), (5, None)])
def test_shrunken_database_deletes_nothing_until_it_recovers(path, prices, journal):
    _rows(path, 5, 3)
    folder = path.parent / "backups"
    _old_copies(path, folder)
    _rows(path, prices, journal)
    for _ in range(2):  # the second run compares equal to the shrunken copy and must still keep all
        newest = backup.backup(path, keep=2)
        status = backup.backup_status(path)
        assert (status.newest, status.count) == (newest, 9)
        assert "lost rows" in status.shrink_warning
    _rows(path, 5, 3)
    backup.backup(path, keep=2)
    assert backup.backup_status(path)[1:] == (2, None)


def test_same_day_good_copy_is_not_overwritten_by_a_smaller_one(path):
    _rows(path, 5)
    today = backup.backup(path)
    _rows(path, 1)
    assert backup.backup(path) == today
    kept = backup.list_backups(path)
    assert [backup._row_counts(p)["prices"] for p in kept] == [5, 1] and kept[-1] == today


def test_growth_prunes_and_marker_is_not_taken_for_a_backup(path):
    _rows(path, 2)
    folder = path.parent / "backups"
    _old_copies(path, folder)
    _rows(path, 3, 1)
    backup.backup(path)
    assert backup.backup_status(path)[1:] == (7, None)
    (folder / backup.SHRINK_MARKER).write_text("x")
    assert freshness.newest_backup(folder)[0].endswith(".duckdb")


def test_second_location(path, tmp_path, fixtures_dir):
    second = tmp_path / "other disk"
    target = backup.backup(path, second_dir=second)
    copy = second / target.name
    assert _read(copy) == "one" and _mode(copy) == 0o600 and list(second.iterdir()) == [copy]
    _rows(path, 5)
    backup.backup(path, second_dir=second)
    _old_copies(path, second)
    _rows(path, 1)
    backup.backup(path, keep=2, second_dir=second)
    assert len(backup.list_backups(path, second)) == 10  # 8 old, today, and the set-aside good copy
    assert backup.backup_status(path, second_dir=second).shrink_warning


def test_second_location_from_env_and_never_fatal(tmp_path, fixtures_dir, monkeypatch):
    assert Settings.from_env().backup_dir is None
    second = tmp_path / "second"
    monkeypatch.setenv("REGIME_BACKUP_DIR", str(second))
    target = _ingest(tmp_path, fixtures_dir)
    assert len(backup.list_backups(target, second)) == 1
    blocked = tmp_path / "a file"
    blocked.touch()
    assert backup.backup(target, second_dir=blocked).is_file()


def _dated(path, folder, day: int):
    """Copy ``path`` as the backup dated 2020-01-0``day``."""
    folder.mkdir(exist_ok=True)
    copy = folder / f"regime-2020-01-0{day}.duckdb"
    copy.write_bytes(path.read_bytes())
    return copy


def _prices(path) -> int:
    return backup._row_counts(path)["prices"]


def test_restore_latest_skips_a_shrunk_copy(path, caplog):
    folder = path.parent / "backups"
    _rows(path, 5)
    good = _dated(path, folder, 1)
    _rows(path, 2)
    shrunk = _dated(path, folder, 2)
    _rows(path, 9)
    with caplog.at_level("INFO", logger="regime_net.backup"):
        assert backup.restore_latest(path) == good
    assert _prices(path) == 5
    assert f"skipping {shrunk.name}: fewer rows: prices 2 (largest kept 5)" in caplog.text
    assert f"restoring {good.name}" in caplog.text


def test_restore_latest_force_takes_the_newest(path, caplog):
    folder = path.parent / "backups"
    _rows(path, 5)
    _dated(path, folder, 1)
    _rows(path, 2)
    shrunk = _dated(path, folder, 2)
    with caplog.at_level("INFO", logger="regime_net.backup"):
        assert backup.restore_latest(path, force=True) == shrunk
    assert _prices(path) == 2 and "--force" in caplog.text and "skipping" not in caplog.text


def test_restore_latest_without_shrink_takes_the_newest(path, caplog):
    folder = path.parent / "backups"
    _rows(path, 2)
    _dated(path, folder, 1)
    _rows(path, 5, 1)
    newest = _dated(path, folder, 2)
    _rows(path, 0)
    with caplog.at_level("INFO", logger="regime_net.backup"):
        assert backup.restore_latest(path) == newest
    assert _prices(path) == 5 and "skipping" not in caplog.text


def test_restore_latest_refuses_when_every_copy_is_shrunk(path):
    folder = path.parent / "backups"
    _rows(path, 5, 1)
    _dated(path, folder, 1)
    _rows(path, 1, 5)
    _dated(path, folder, 2)
    _rows(path, 7)
    with pytest.raises(RuntimeError, match="every backup .* smaller .*--force"):
        backup.restore_latest(path)
    assert _prices(path) == 7
    assert not path.with_name("regime.duckdb.before-restore").exists()
    with pytest.raises(SystemExit, match="every backup"):
        backup.main(["--db", str(path), "--restore-latest"])
    backup.main(["--db", str(path), "--restore-latest", "--force"])
    assert _prices(path) == 1


def test_restore_latest_skips_an_unreadable_copy(path, caplog):
    folder = path.parent / "backups"
    good = _dated(path, folder, 1)
    (folder / "regime-2020-01-02.duckdb").write_bytes(b"garbage" * 100)
    with caplog.at_level("INFO", logger="regime_net.backup"):
        assert backup.restore_latest(path) == good
    assert "regime-2020-01-02.duckdb: cannot be read" in caplog.text


def test_force_needs_restore_latest(path):
    with pytest.raises(SystemExit):
        backup.main(["--db", str(path), "--force"])
