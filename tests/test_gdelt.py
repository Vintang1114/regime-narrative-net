import io
import urllib.error
import zipfile
from datetime import date, datetime, timedelta

import pytest

from regime_net import db, gdelt

TS = datetime(2026, 4, 1, 12)


def _row(title, url="https://example.com/a", country="US"):
    cols = [""] * 27
    cols[1], cols[4], cols[9] = "20260401120000", url, f"1#Somewhere#{country}#{country}#0#0#X"
    cols[26] = f"<PAGE_TITLE>{title}</PAGE_TITLE>"
    return "\t".join(cols)


def _zip(*rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.gkg.csv", "\n".join(rows))
    return buf.getvalue()


def test_clean_title():
    assert gdelt.clean_title("Stocks fall &amp; oil jumps | News Site") == "Stocks fall & oil jumps"
    assert gdelt.clean_title("Oil prices rise as supply tightens - Daily Paper") == (
        "Oil prices rise as supply tightens")
    assert gdelt.clean_title("Rate cut - maybe") == "Rate cut - maybe"


@pytest.mark.parametrize(("title", "us", "expected"), [
    ("Wall Street slides on rate fears", False, True),
    ("Inflation rises again", True, True),
    ("Inflation rises again", False, False),
    ("Local team wins the cup", True, False),
    ("Wall Street Journal names new editor", True, False),
    ("Acme (NASDAQ:ACME) price target raised", True, False),
    ("Smith County unemployment rate drops", True, False),
])
def test_is_relevant(title, us, expected):
    assert gdelt.is_relevant(title, us) is expected


def test_parse_counts_records_and_drops_repeats():
    text = "\n".join([_row("Wall Street slides"), _row("Wall Street slides"),
                      _row("Inflation up", country="IN"), "short\trow"])
    n, found = gdelt.parse_gkg(text)
    assert n == 3 and [t for t, _ in found] == ["Wall Street slides"]


def test_batch_times_are_ordered_and_stop_at_end():
    times = gdelt.batch_times(date(2026, 4, 1), datetime(2026, 4, 2, 12, 30))
    assert times == sorted(times) and len(times) == 6 and times[-1] == datetime(2026, 4, 2, 12)


def test_fetch_batch_reads_last_modified(monkeypatch):
    reply = (_zip(_row("Wall Street slides")), "Wed, 01 Apr 2026 11:50:00 GMT")
    monkeypatch.setattr(gdelt, "_read_url", lambda url: reply)
    batch = gdelt.fetch_batch(TS)
    assert batch.modified == datetime(2026, 4, 1, 11, 50) and batch.available_at == TS


def test_fetch_batch_missing_and_failed(monkeypatch):
    def not_found(url):
        raise urllib.error.HTTPError(url, 404, "no", None, None)

    monkeypatch.setattr(gdelt, "_read_url", not_found)
    assert gdelt.fetch_batch(TS).status == "missing"
    monkeypatch.setattr(gdelt, "_read_url", lambda url: (b"not a zip", None))
    assert gdelt.fetch_batch(TS, retries=1) is None


def test_file_published_late_is_not_known_early(con):
    late = TS + timedelta(days=3)
    gdelt.save_batch(con, gdelt.Batch(TS, "ok", late, 1, [("Wall Street slides", "u")]))
    assert db.news_as_of(con, TS + timedelta(days=1)).empty
    assert len(db.news_as_of(con, late)) == 1


def test_repeat_headline_keeps_first_time_each_day(con):
    for ts in (TS, TS + timedelta(hours=4), TS + timedelta(days=1)):
        gdelt.save_batch(con, gdelt.Batch(ts, "ok", None, 1, [("Wall Street slides", "u")]))
    seen = con.execute("SELECT ingested_at FROM news_events ORDER BY 1").fetchall()
    assert seen == [(TS,), (TS + timedelta(days=1),)]


def test_recent_missing_batch_stays_pending(con):
    recent = db.utcnow().replace(microsecond=0)
    gdelt.save_batch(con, gdelt.Batch(recent, "missing"))
    gdelt.save_batch(con, gdelt.Batch(TS, "missing"))
    assert gdelt.pending_batches(con, [TS, recent]) == [recent]


def test_load_resumes_and_retries_failures(monkeypatch, tmp_path):
    path, times = tmp_path / "t.duckdb", [TS, TS + timedelta(hours=4)]
    calls = []

    def fetch(ts):
        calls.append(ts)
        return None if ts == times[1] and len(calls) <= 2 else gdelt.Batch(ts, "ok", None, 1, [("Fed", "u")])

    monkeypatch.setattr(gdelt, "fetch_batch", fetch)
    assert gdelt.load(path, times, workers=1)["failed"] == 1
    assert gdelt.load(path, times, workers=1)["failed"] == 0
    assert calls == [*times, times[1]]
