

def test_cash_symbols_default_override_and_none(monkeypatch):
    from regime_net.config import DEFAULT_CASH_SYMBOLS, Settings
    monkeypatch.delenv("REGIME_CASH_SYMBOLS", raising=False)
    assert Settings.from_env(load_dotenv_file=False).cash_symbols == DEFAULT_CASH_SYMBOLS == ("BIL",)
    monkeypatch.setenv("REGIME_CASH_SYMBOLS", "shy, bil")
    assert Settings.from_env(load_dotenv_file=False).cash_symbols == ("SHY", "BIL")
    monkeypatch.setenv("REGIME_CASH_SYMBOLS", "none")
    assert Settings.from_env(load_dotenv_file=False).cash_symbols == ()


def test_download_symbols_adds_cash_but_universe_stays_the_same(monkeypatch):
    from regime_net import ingest
    from regime_net.config import DEFAULT_UNIVERSE, Settings
    monkeypatch.delenv("REGIME_CASH_SYMBOLS", raising=False)
    monkeypatch.delenv("REGIME_UNIVERSE", raising=False)
    s = Settings.from_env(load_dotenv_file=False)
    assert s.universe == DEFAULT_UNIVERSE and "BIL" not in s.universe
    assert ingest.download_symbols(s) == DEFAULT_UNIVERSE + ("BIL",)
