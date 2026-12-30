import pandas as pd
import pytest

from regime_net import db, ingest


def test_load_and_ingest_prices_csv(con, fixtures_dir):
    df = ingest.load_prices_csv(fixtures_dir / "prices_sample.csv")
    assert set(df["symbol"]) == {"SPY", "QQQ", "TLT", "GLD"}
    assert ingest.ingest_prices(con, df) == len(df)
    # Upserting again is idempotent.
    ingest.ingest_prices(con, df)
    assert con.execute("SELECT count(*) FROM prices").fetchone()[0] == len(df)

    rets = db.load_log_returns(con)
    assert list(rets.columns) == ["GLD", "QQQ", "SPY", "TLT"]
    assert len(rets) == df["ts"].nunique() - 1
    assert rets.notna().all().all()


def test_price_validation_rejects_duplicates(tmp_path, fixtures_dir):
    df = pd.read_csv(fixtures_dir / "prices_sample.csv")
    bad = tmp_path / "dupes.csv"
    pd.concat([df, df.head(1)]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        ingest.load_prices_csv(bad)


def test_price_validation_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("date,symbol,close\n2024-01-02,SPY,1\n")
    with pytest.raises(ValueError, match="missing columns"):
        ingest.load_prices_csv(bad)


def test_ingest_news_json(con, fixtures_dir):
    events = ingest.load_news_json(fixtures_dir / "news_sample.json")
    assert events[0].symbols == ["SPY", "TLT"]  # normalised + sorted
    assert ingest.ingest_news(con, events) == 3
    assert ingest.ingest_news(con, events) == 0  # first-write-wins
    syms = con.execute(
        "SELECT symbols FROM news_events WHERE article_id = 'fixture-001'"
    ).fetchone()[0]
    assert syms == ["SPY", "TLT"]


def test_cli_prices_csv(tmp_path, fixtures_dir):
    path = tmp_path / "cli.duckdb"
    ingest.main(["prices", "--csv", str(fixtures_dir / "prices_sample.csv"), "--db", str(path)])
    con = db.connect(path, read_only=True)
    assert con.execute("SELECT count(DISTINCT symbol) FROM prices").fetchone()[0] == 4
    con.close()
