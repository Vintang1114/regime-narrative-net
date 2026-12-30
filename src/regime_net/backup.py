"""Nightly database backups.

``regime-ingest prices`` calls :func:`backup` after every successful load (``REGIME_BACKUP=0`` turns that
off). Copies are written by DuckDB itself (``COPY FROM DATABASE``), never as a raw file copy, to
``backups/<db name>-YYYY-MM-DD.duckdb`` next to the database.

CLI::

    python -m regime_net.backup                    # back up now
    python -m regime_net.backup --restore-latest   # put the newest backup back
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb

from regime_net.config import Settings

log = logging.getLogger(__name__)

KEEP = 7


def _backup_dir(db_path: Path, dest_dir: str | Path | None) -> Path:
    return Path(dest_dir) if dest_dir else db_path.parent / "backups"


def list_backups(db_path: str | Path, dest_dir: str | Path | None = None) -> list[Path]:
    """This database's dated backups, oldest first."""
    db_path = Path(db_path)
    pattern = re.compile(rf"{re.escape(db_path.stem)}-\d{{4}}-\d{{2}}-\d{{2}}\.duckdb")
    folder = _backup_dir(db_path, dest_dir)
    return sorted(p for p in folder.glob("*.duckdb") if pattern.fullmatch(p.name))


def _sql_str(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def backup(db_path: str | Path, dest_dir: str | Path | None = None, keep: int = KEEP) -> Path:
    """Copy the database to today's backup (replacing it) and keep only the newest ``keep``."""
    db_path = Path(db_path)
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if not db_path.is_file():
        raise FileNotFoundError(f"no database at {db_path}")
    folder = _backup_dir(db_path, dest_dir)
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    target = folder / f"{db_path.stem}-{date.today().isoformat()}.duckdb"
    # Written under a temporary name so a failed run never damages an earlier backup.
    partial = folder / f".{target.name}.partial"
    _remove(partial)
    try:
        con = duckdb.connect()
        try:
            con.execute(f"ATTACH {_sql_str(db_path)} AS src (READ_ONLY)")
            con.execute(f"ATTACH {_sql_str(partial)} AS dst")
            partial.chmod(0o600)
            con.execute("COPY FROM DATABASE src TO dst")
        finally:
            con.close()
        os.replace(partial, target)
    finally:
        _remove(partial)
    for old in list_backups(db_path, folder)[:-keep]:
        old.unlink()
    return target


def _wal(path: Path) -> Path:
    return path.with_name(path.name + ".wal")


def _remove(path: Path) -> None:
    path.unlink(missing_ok=True)
    _wal(path).unlink(missing_ok=True)


def _free_name(db_path: Path) -> Path:
    """``<name>.before-restore``, numbered if taken: an earlier saved database is never overwritten."""
    saved = db_path.with_name(db_path.name + ".before-restore")
    n = 1
    while saved.exists():
        n += 1
        saved = db_path.with_name(f"{db_path.name}.before-restore.{n}")
    return saved


def _save_current(db_path: Path) -> Path:
    """Move the current database aside, holding DuckDB's lock on it. Raises if someone else has it open."""
    con = duckdb.connect()
    try:
        try:
            con.execute(f"ATTACH {_sql_str(db_path)} AS current_db")
            con.execute("CHECKPOINT current_db")
        except duckdb.Error as e:
            message = str(e)
            if isinstance(e, duckdb.TransactionException) or any(
                s in message for s in ("Could not set lock", "Conflicting lock", "Unique file handle")
            ):
                raise RuntimeError(
                    f"{db_path} is open or locked; close the dashboard or other jobs and retry ({message})"
                ) from e
            log.warning("current database cannot be read (%s); saving it as it is", message)
        saved = _free_name(db_path)
        os.replace(db_path, saved)
    finally:
        con.close()
    if _wal(db_path).exists():  # only left over when the database could not be read
        os.replace(_wal(db_path), _wal(saved))
    saved.chmod(0o600)
    return saved


def restore_latest(db_path: str | Path, dest_dir: str | Path | None = None) -> Path:
    """Put the newest backup back at ``db_path``; returns the backup used.

    The current database is kept as ``<name>.before-restore``. Refuses if it is open or locked.
    """
    db_path = Path(db_path)
    backups = list_backups(db_path, dest_dir)
    if not backups:
        raise FileNotFoundError(f"no backups in {_backup_dir(db_path, dest_dir)}")
    newest = backups[-1]
    partial = db_path.with_name(f".{db_path.name}.restoring")
    try:
        shutil.copyfile(newest, partial)  # a closed file that nothing writes to
        partial.chmod(0o600)
        if db_path.exists():
            log.info("saved the current database as %s", _save_current(db_path))
        else:
            _wal(db_path).unlink(missing_ok=True)  # a stray log must not be replayed onto the backup
        os.replace(partial, db_path)
    finally:
        partial.unlink(missing_ok=True)
    return newest


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Back up or restore the DuckDB database.")
    parser.add_argument("--db", type=Path, default=Settings.from_env().db_path)
    parser.add_argument("--restore-latest", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.restore_latest:
            log.info("restored %s from %s", args.db, restore_latest(args.db))
        else:
            log.info("backed up %s to %s", args.db, backup(args.db))
    except (OSError, RuntimeError, duckdb.Error) as e:
        raise SystemExit(f"Error: {e}") from e


if __name__ == "__main__":
    main()
