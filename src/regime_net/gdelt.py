"""Load US market and macro headlines from the GDELT 2.0 Global Knowledge Graph.

Data: The GDELT Project (https://www.gdeltproject.org/), free to use and share with credit and a link.

GDELT publishes one English-language file every 15 minutes. We sample a few fixed batches a day,
keep headlines that match a frozen filter, and discard the rest. GDELT has no article text.

Keeping it leak-free:

* ``ingested_at`` is normally set by our own clock. For this archive it is the batch time, or the
  file's Last-Modified time if that is later, so a file GDELT added late is not treated as known early.
  ``news_batches.fetched_at`` records when we really downloaded it.
* ``published_at`` is set to the batch time too. Publisher times in GDELT mix time zones, and some
  fall after the batch that contains them.
* A repeated headline counts once per UTC day, at its first appearance.

Finished batches are recorded in ``news_batches``, so a rerun only fetches what is missing.
The database is open only while a group of batches is saved, so the dashboard stays usable.
"""

from __future__ import annotations

import argparse
import html
import io
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import duckdb
import pandas as pd

from regime_net import db
from regime_net.config import Settings

log = logging.getLogger(__name__)

SOURCE = "gdelt"
BASE_URL = "https://data.gdeltproject.org/gdeltv2"
# Overnight, before the US open, midday, and the last hour before the close (summer and winter time).
BATCH_HOURS_UTC: tuple[int, ...] = (0, 12, 16, 19)
# Change this whenever the filter changes, so results can be traced to the filter that chose the news.
FILTER_VERSION = "gdelt-headlines-v1"
PUBLISH_DELAY = timedelta(minutes=30)
MISSING_AFTER = timedelta(days=2)
MAX_BYTES = 200_000_000

# Column positions in a GKG 2.x row.
_URL, _LOCATIONS, _EXTRAS, _N_COLS = 4, 9, 26, 27
_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)

# Terms that are about US markets on their own.
_US_MARKET = re.compile(
    r"\bwall street\b|\bs&p 500\b|\bdow jones\b|\bnasdaq\b|\bfederal reserve\b|\bthe fed\b"
    r"|\bfed(?:'s)? (?:chair|rate|cut|hike|minutes|official|governor|meeting|decision|policy|hold|keep)"
    r"|\bfomc\b|\bu\.?s\.? (?:stocks?|treasur|econom|inflation|jobs|dollar|recession|gdp)"
    r"|\btreasury yields?\b|\bcboe\b|\bvix\b",
    re.IGNORECASE,
)
# Terms that count only when the article also mentions a US location.
_MACRO = re.compile(
    r"\bstock markets?\b|\bstocks (?:fall|drop|slip|slide|sink|tumble|plunge|rise|gain|climb|jump|rally"
    r"|surge|rebound|drift|slump|close|end|open)|\bsell-?off\b|\bmarket (?:crash|rout|turmoil|volatility)"
    r"|\binflation\b|\brecession\b|\binterest rates?\b|\brate (?:cut|hike)s?\b|\bbond (?:yields?|market)"
    r"|\btariffs?\b|\btrade war\b|\boil prices?\b|\bcrude\b|\bgold prices?\b|\bjobs report\b"
    r"|\bunemployment rate\b|\bpayrolls\b|\bconsumer (?:prices|confidence|sentiment)\b"
    r"|\bbank(?:ing)? (?:crisis|failure|collapse)|\bcredit (?:crunch|spreads?|downgrade)",
    re.IGNORECASE,
)
# Automated single-company posts, stock tips, and look-alikes such as local or utility news.
_SPAM = re.compile(
    r"\((?:nyse|nasdaq|otc\w*|tsx|lon|asx|nysearca|nyseamerican)\s*:"
    r"|\bshares (?:sold|bought|acquired|purchased) by\b|\bprice target\b|\bclass action\b"
    r"|\bshareholder alert\b|\binvestor alert\b|\b(?:stake|holdings|position) in\b"
    r"|\bwall street journal\b|\bstocks? to buy\b|\b(?:county|parish)\b.*\bunemployment\b"
    r"|\b(?:electricity|power|water|gas) tariffs?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Batch:
    """One downloaded GDELT file, already filtered."""

    ts: datetime
    status: str                              # 'ok' | 'missing'
    modified: datetime | None = None
    n_records: int = 0
    headlines: list[tuple[str, str]] = field(default_factory=list)   # (title, url)

    @property
    def available_at(self) -> datetime:
        return max(self.ts, self.modified) if self.modified else self.ts


# --------------------------------------------------------------------------- parsing


def clean_title(raw: str) -> str:
    """Decode entities, collapse spaces and drop a trailing site name."""
    title = " ".join(html.unescape(html.unescape(raw)).split())
    title = re.split(r"\s+\|\s+", title)[0]
    head, sep, tail = re.sub(r"\s[–—]\s", " - ", title).rpartition(" - ")
    return head if sep and len(tail.split()) <= 5 and len(head.split()) >= 4 else title


def is_relevant(title: str, mentions_us: bool) -> bool:
    if _SPAM.search(title):
        return False
    return bool(_US_MARKET.search(title) or (mentions_us and _MACRO.search(title)))


def headline_id(title: str, day: date) -> str:
    """Same wording on the same UTC day gives the same id, whichever site ran it."""
    key = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return db.make_article_id(SOURCE, f"{day.isoformat()}|{key}")


def parse_gkg(text: str) -> tuple[int, list[tuple[str, str]]]:
    """Return ``(records in file, matching (title, url) pairs)`` with repeats removed."""
    n, seen, out = 0, set(), []
    for line in text.split("\n"):
        cols = line.rstrip("\r").split("\t")
        if len(cols) < _N_COLS:
            continue
        n += 1
        match = _TITLE.search(cols[_EXTRAS])
        if not match:
            continue
        title = clean_title(match.group(1))
        # A V1 location is "type#name#country#..."; entries are separated by ";".
        mentions_us = any(loc.split("#")[2:3] == ["US"] for loc in cols[_LOCATIONS].split(";"))
        if title and title.lower() not in seen and is_relevant(title, mentions_us):
            seen.add(title.lower())
            out.append((title, cols[_URL]))
    return n, out


# --------------------------------------------------------------------------- download


def batch_times(start: date, end: datetime, hours: Sequence[int] = BATCH_HOURS_UTC) -> list[datetime]:
    """Sampled batch times from ``start`` up to ``end`` (naive UTC), oldest first."""
    days = (end.date() - start).days + 1
    times = [datetime(start.year, start.month, start.day) + timedelta(days=d, hours=h)
             for d in range(max(days, 0)) for h in sorted(hours)]
    return [t for t in times if t <= end]


def _read_url(url: str) -> tuple[bytes, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; research)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError(f"{url}: file is larger than {MAX_BYTES} bytes")
        return data, response.headers.get("Last-Modified")


def fetch_batch(ts: datetime, retries: int = 3) -> Batch | None:
    """Download and filter one batch. None means it failed and should be tried again on a later run."""
    url = f"{BASE_URL}/{ts:%Y%m%d%H%M%S}.gkg.csv.zip"
    for attempt in range(retries):
        try:
            data, modified = _read_url(url)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                text = archive.read(archive.namelist()[0]).decode("utf-8", errors="replace")
            n, headlines = parse_gkg(text)
            when = parsedate_to_datetime(modified) if modified else None
            if when is not None:
                when = when.astimezone(timezone.utc).replace(tzinfo=None)
            return Batch(ts, "ok", when, n, headlines)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return Batch(ts, "missing")
            error: Exception = exc
        except (OSError, zipfile.BadZipFile) as exc:
            error = exc
        if attempt < retries - 1:
            time.sleep(2 ** (attempt + 1))
    log.warning("batch %s failed: %s", ts, error)
    return None


# --------------------------------------------------------------------------- storage


def _open(path: str | Path, attempts: int = 20) -> duckdb.DuckDBPyConnection:
    """Open the database for writing, waiting briefly if something else is reading it."""
    for attempt in range(attempts):
        try:
            return db.connect(path)
        except duckdb.IOException:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)
    raise AssertionError("unreachable")


def pending_batches(con: duckdb.DuckDBPyConnection, times: Iterable[datetime]) -> list[datetime]:
    done = {r[0] for r in con.execute(
        "SELECT batch_ts FROM news_batches WHERE source = ?", [SOURCE]).fetchall()}
    return [t for t in times if t not in done]


def save_batch(con: duckdb.DuckDBPyConnection, batch: Batch) -> int:
    """Store one batch and mark it finished, both or neither. Returns the number of new headlines."""
    now = db.utcnow()
    if batch.status == "missing" and now - batch.ts < MISSING_AFTER:
        return 0                             # may still appear, so leave it pending
    rows = pd.DataFrame(
        [{"article_id": headline_id(title, batch.ts.date()), "source": SOURCE, "url": url, "title": title,
          "published_at": batch.ts, "ingested_at": batch.available_at} for title, url in batch.headlines]
    )
    con.execute("BEGIN")
    try:
        new = db.insert_news(con, rows.drop_duplicates("article_id")) if len(rows) else 0
        con.execute(
            "INSERT INTO news_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            [SOURCE, batch.ts, batch.status, batch.modified, batch.n_records, len(batch.headlines),
             FILTER_VERSION, now],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return new


def load(path: str | Path, times: Sequence[datetime], workers: int = 6, group: int = 40) -> dict[str, int]:
    """Fetch every unfinished batch in ``times`` and save the headlines, oldest first."""
    con = _open(path)
    try:
        todo = pending_batches(con, times)
    finally:
        con.close()
    totals = {"batches": 0, "missing": 0, "failed": 0, "headlines": 0}
    log.info("%d of %d batches to fetch", len(todo), len(times))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(todo), group):
            results = list(pool.map(fetch_batch, todo[i:i + group]))
            con = _open(path)
            try:
                for batch in results:
                    if batch is None:
                        totals["failed"] += 1
                        continue
                    totals["headlines"] += save_batch(con, batch)
                    totals["batches" if batch.status == "ok" else "missing"] += 1
            finally:
                con.close()
            log.info("%d/%d done, %d headlines", min(i + group, len(todo)), len(todo), totals["headlines"])
    return totals


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-news", description="Load GDELT headlines into DuckDB.")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="last day, included")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)

    end = db.utcnow() - PUBLISH_DELAY
    if args.end is not None:
        end = min(end, datetime(args.end.year, args.end.month, args.end.day, 23, 59))
    totals = load(args.db, batch_times(args.start, end), args.workers)
    log.info("finished: %s", totals)
    if totals["failed"]:
        raise SystemExit(f"{totals['failed']} batches failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
