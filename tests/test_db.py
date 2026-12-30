from datetime import datetime, timedelta

import duckdb
import pandas as pd
import pytest

from regime_net import db


def test_schema_has_all_tables(con):
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    assert set(db.TABLES) <= tables


def test_init_schema_is_idempotent(con):
    db.init_schema(con)
    db.init_schema(con)


def test_news_events_has_both_timestamps(con):
    cols = {r[0] for r in con.execute("DESCRIBE news_events").fetchall()}
    assert {"published_at", "ingested_at"} <= cols


def _news(article_id, published, ingested, title="t"):
    return pd.DataFrame([{
        "article_id": article_id, "source": "test", "title": title,
        "published_at": published, "ingested_at": ingested, "symbols": ["SPY"],
    }])


def test_ingested_at_is_first_write_wins(con):
    t0 = datetime(2024, 3, 1, 12)
    assert db.insert_news(con, _news("a", t0, t0)) == 1
    # Re-ingesting later must NOT move ingested_at forward or backward.
    assert db.insert_news(con, _news("a", t0, t0 + timedelta(days=5), title="edited")) == 0
    row = con.execute("SELECT ingested_at, title FROM news_events WHERE article_id='a'").fetchone()
    assert row == (t0, "t")


def test_news_as_of_respects_both_clocks(con):
    t = datetime(2024, 3, 2, 0)
    db.insert_news(con, _news("on-time", t - timedelta(hours=5), t - timedelta(hours=4)))
    db.insert_news(con, _news("backfilled", t - timedelta(hours=5), t + timedelta(days=1)))
    db.insert_news(con, _news("future", t + timedelta(hours=1), t + timedelta(hours=1)))
    db.insert_news(con, _news("embargoed", t - timedelta(minutes=5), t - timedelta(minutes=5)))

    ids = set(db.news_as_of(con, t, embargo_minutes=15)["article_id"])
    assert ids == {"on-time"}


def test_timezone_aware_input_is_normalised_to_utc(con):
    db.insert_news(con, _news("tz", "2024-03-01T09:00:00-05:00", "2024-03-01T09:01:00-05:00"))
    published = con.execute("SELECT published_at FROM news_events").fetchone()[0]
    assert published == datetime(2024, 3, 1, 14, 0)


def test_cache_key_is_deterministic_and_sensitive():
    k = db.make_cache_key("m", "v1", "a")
    assert k == db.make_cache_key("m", "v1", "a")
    assert len({k, db.make_cache_key("m2", "v1", "a"), db.make_cache_key("m", "v2", "a"),
                db.make_cache_key("m", "v1", "b")}) == 4


def test_cache_roundtrip_never_overwrites(con):
    key = db.put_cached_response(con, model="m", prompt_version="v1", article_id="a",
                                 response_json='{"x": 1}')
    db.put_cached_response(con, model="m", prompt_version="v1", article_id="a",
                           response_json='{"x": 2}')
    assert db.get_cached_response(con, key) == '{"x": 1}'
    assert db.get_cached_response(con, "missing") is None


def test_sentiment_bounds_enforced(con):
    with pytest.raises(duckdb.ConstraintException):
        con.execute(
            "INSERT INTO sentiment_signals VALUES ('a','SPY','m','v',2.0,0.5,0.5,NULL,NULL,?,?)",
            [datetime(2024, 1, 1), datetime(2024, 1, 1)],
        )


def test_runs_lifecycle(con):
    run_id = db.start_run(con, "baseline", {"window": 60})
    db.finish_run(con, run_id, {"score": 1.0})
    status, metrics = con.execute(
        "SELECT status, metrics_json FROM runs WHERE run_id = ?", [run_id]
    ).fetchone()
    assert status == "ok" and '"score": 1.0' in metrics
