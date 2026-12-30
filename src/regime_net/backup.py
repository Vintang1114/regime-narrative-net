"""Nightly database backups.

``regime-ingest prices`` calls :func:`backup` after every successful load (``REGIME_BACKUP=0`` turns that
off). Copies are written by DuckDB itself (``COPY FROM DATABASE``), never as a raw file copy, to
``backups/<db name>-YYYY-MM-DD.duckdb`` next to the database. ``REGIME_BACKUP_DIR`` adds a second copy in
another folder.

If any table in a new copy has fewer rows than in the previous one, nothing is deleted and
``SHRINK_WARNING`` is written beside the copies, until a copy is again no smaller than the largest kept one.
Deleting that file by hand accepts the smaller database.

Restoring skips such smaller copies: :func:`restore_latest` puts back the newest copy that has no table
smaller than the largest kept copy of it (and can be read), and logs why each newer copy was passed over.
If no copy qualifies it refuses; ``force=True`` (``--force``) restores the newest copy whatever its size.

CLI::

    python -m regime_net.backup                              # back up now
    python -m regime_net.backup --restore-latest             # put the newest full-size backup back
    python -m regime_net.backup --restore-latest --force     # put the newest backup back, even a smaller one
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import NamedTuple

import duckdb

from regime_net.config import Settings

log = logging.getLogger(__name__)

KEEP = 7
SHRINK_MARKER = "SHRINK_WARNING"


def _backup_dir(db_path: Path, dest_dir: str | Path | None) -> Path:
    return Path(dest_dir) if dest_dir else db_path.parent / "backups"


def list_backups(db_path: str | Path, dest_dir: str | Path | None = None) -> list[Path]:
    """This database's dated backups, oldest first."""
    db_path = Path(db_path)
    # ``.N`` marks a same-day copy set aside because its replacement was smaller.
    pattern = re.compile(rf"{re.escape(db_path.stem)}-(\d{{4}}-\d{{2}}-\d{{2}})(?:\.(\d+))?\.duckdb")
    folder = _backup_dir(db_path, dest_dir)
    found = [(m[1], int(m[2] or sys.maxsize), p) for p in folder.glob("*.duckdb")
             if (m := pattern.fullmatch(p.name))]
    return [p for *_, p in sorted(found)]


def _sql_str(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _row_counts(path: Path) -> dict[str, int] | None:
    """Rows in every table of the copy's main schema, or None if the file cannot be read."""
    try:
        con = duckdb.connect()
        try:
            con.execute(f"ATTACH {_sql_str(path)} AS b (READ_ONLY)")
            tables = sorted(r[0] for r in con.execute(
                "SELECT table_name FROM duckdb_tables() WHERE database_name = 'b' AND schema_name = 'main'"
            ).fetchall())
            return {t: con.execute(f'SELECT count(*) FROM b.main."{t}"').fetchone()[0] for t in tables}
        finally:
            con.close()
    except duckdb.Error:
        return None


def _smaller(new: dict[str, int], old: dict[str, int]) -> bool:
    """True if any table of ``old`` has fewer rows (or is missing) in ``new``."""
    return any(new.get(t, 0) < n for t, n in old.items())


def _largest(counts: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in counts:
        for t, n in c.items():
            out[t] = max(out.get(t, 0), n)
    return out


def _set_aside(path: Path) -> None:
    n = 1
    while (saved := path.with_name(f"{path.stem}.{n}.duckdb")).exists():
        n += 1
    os.replace(path, saved)


def _install(partial: Path, target: Path, db_path: Path, keep: int) -> None:
    """Move the finished copy to ``target``, then prune its folder unless rows have been lost."""
    folder = target.parent
    marker = folder / SHRINK_MARKER
    new = _row_counts(partial)
    if new is None:
        raise OSError(f"the new copy in {folder} cannot be read back")
    existing = list_backups(db_path, folder)
    previous = next((c for p in reversed(existing) if (c := _row_counts(p)) is not None), None)
    shrank = previous is not None and _smaller(new, previous)
    if target.exists() and (old := _row_counts(target)) is not None and _smaller(new, old):
        _set_aside(target)
    os.replace(partial, target)
    if shrank or marker.exists():
        counts = [c for p in list_backups(db_path, folder) if (c := _row_counts(p)) is not None]
        largest = _largest(counts)
        if _smaller(new, largest):
            detail = ", ".join(f"{t} {new.get(t, 0)} (largest kept {m})"
                               for t, m in largest.items() if new.get(t, 0) < m)
            message = f"{target.name} lost rows: {detail}. No backups in {folder} are being deleted."
            marker.write_text(message + "\n", encoding="utf-8")
            marker.chmod(0o600)
            log.warning("%s", message)
            return
        marker.unlink(missing_ok=True)
    for old_copy in list_backups(db_path, folder)[:-keep]:
        old_copy.unlink()


def _copy_to_second(source: Path, folder: Path, db_path: Path, keep: int) -> None:
    # An existing folder is the owner's (perhaps a synced one): its permissions are left alone.
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.samefile(source.parent):
        return
    partial = folder / f".{source.name}.partial"
    _remove(partial)
    try:
        partial.touch(mode=0o600)  # private before any data is in it
        partial.chmod(0o600)
        shutil.copyfile(source, partial)
        _install(partial, folder / source.name, db_path, keep)
    finally:
        _remove(partial)


def backup(db_path: str | Path, dest_dir: str | Path | None = None, keep: int = KEEP,
           second_dir: str | Path | None = None) -> Path:
    """Copy the database to today's backup (replacing it) and keep only the newest ``keep``.

    Nothing is deleted while rows are missing (see the module text). ``second_dir`` gets a copy under the
    same rules; a failure there is logged and does not undo the backup.
    """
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
        _install(partial, target, db_path, keep)
    finally:
        _remove(partial)
    if second_dir:
        try:
            _copy_to_second(target, Path(second_dir), db_path, keep)
        except OSError as e:
            log.warning("second backup copy to %s failed: %s", second_dir, e)
    return target


class BackupStatus(NamedTuple):
    newest: Path | None
    count: int
    shrink_warning: str | None


def backup_status(db_path: str | Path, dest_dir: str | Path | None = None,
                  second_dir: str | Path | None = None) -> BackupStatus:
    """Newest backup, how many are kept, and any shrink warning (from either location)."""
    db_path = Path(db_path)
    backups = list_backups(db_path, dest_dir)
    warning = None
    for folder in [_backup_dir(db_path, dest_dir), *([Path(second_dir)] if second_dir else [])]:
        try:
            warning = (folder / SHRINK_MARKER).read_text(encoding="utf-8").strip()
            break
        except OSError:
            pass
    return BackupStatus(backups[-1] if backups else None, len(backups), warning)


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


def _shrink_reason(counts: dict[str, int] | None, largest: dict[str, int]) -> str | None:
    """Why a copy with these row counts is not a full-size copy, or None if it is."""
    if counts is None:
        return "cannot be read"
    lost = [f"{t} {counts.get(t, 0)} (largest kept {m})" for t, m in largest.items() if counts.get(t, 0) < m]
    return "fewer rows: " + ", ".join(lost) if lost else None


def _choose_backup(backups: list[Path], force: bool) -> Path:
    """The newest copy with no table smaller than the largest kept one; the newest of all with ``force``."""
    newest = backups[-1]
    if force:
        log.info("--force: restoring the newest copy %s without checking its size", newest.name)
        return newest
    counts = {p: _row_counts(p) for p in backups}
    largest = _largest([c for c in counts.values() if c is not None])
    for p in reversed(backups):
        reason = _shrink_reason(counts[p], largest)
        if reason is None:
            log.info("restoring %s, the newest copy with no table smaller than in any kept copy", p.name)
            return p
        log.warning("skipping %s: %s", p.name, reason)
    raise RuntimeError(f"every backup in {newest.parent} is smaller than the largest kept copy or cannot be "
                       "read; nothing restored. Use --force (force=True) to restore the newest anyway")


def restore_latest(db_path: str | Path, dest_dir: str | Path | None = None, force: bool = False) -> Path:
    """Put the newest full-size backup back at ``db_path``; returns the backup used.

    A copy is skipped (and the reason logged) if it cannot be read or any table has fewer rows than in
    the largest kept copy; if every copy is skipped this raises ``RuntimeError``. ``force`` restores the
    newest copy regardless. The current database is kept as ``<name>.before-restore``. Refuses if it is
    open or locked.
    """
    db_path = Path(db_path)
    backups = list_backups(db_path, dest_dir)
    if not backups:
        raise FileNotFoundError(f"no backups in {_backup_dir(db_path, dest_dir)}")
    newest = _choose_backup(backups, force)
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
    settings = Settings.from_env()
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--restore-latest", action="store_true",
                        help="restore the newest backup with no table smaller than in any kept copy")
    parser.add_argument("--force", action="store_true",
                        help="with --restore-latest: restore the newest backup even if it is smaller")
    args = parser.parse_args(argv)
    if args.force and not args.restore_latest:
        parser.error("--force only applies to --restore-latest")
    try:
        if args.restore_latest:
            log.info("restored %s from %s", args.db, restore_latest(args.db, force=args.force))
        else:
            log.info("backed up %s to %s", args.db, backup(args.db, second_dir=settings.backup_dir))
    except (OSError, RuntimeError, duckdb.Error) as e:
        raise SystemExit(f"Error: {e}") from e


if __name__ == "__main__":
    main()
