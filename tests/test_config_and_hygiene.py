import re
from datetime import date
from pathlib import Path

from regime_net.config import DEFAULT_UNIVERSE, Settings, require_secret

ROOT = Path(__file__).resolve().parents[1]


def test_settings_defaults_without_any_env(monkeypatch):
    for var in ("REGIME_UNIVERSE", "EVAL_START_DATE", "REGIME_DB_PATH"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env(load_dotenv_file=False)
    assert s.universe == DEFAULT_UNIVERSE
    assert 10 <= len(s.universe) <= 20
    assert s.gemini_api_key is None and s.anthropic_api_key is None


def test_settings_read_from_environ(monkeypatch):
    monkeypatch.setenv("REGIME_UNIVERSE", "spy, tlt ,gld")
    monkeypatch.setenv("EVAL_START_DATE", "2025-06-01")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    s = Settings.from_env(load_dotenv_file=False)
    assert s.universe == ("SPY", "TLT", "GLD")
    assert s.eval_start == date(2025, 6, 1)
    assert s.gemini_api_key.get_secret_value() == "dummy-not-a-real-key"
    assert "dummy" not in repr(s)  # SecretStr keeps keys out of logs
    assert require_secret("GEMINI_API_KEY") == "dummy-not-a-real-key"


def test_gitignore_covers_sensitive_paths():
    lines = set((ROOT / ".gitignore").read_text().splitlines())
    for pattern in (".env", "*.duckdb", "*.duckdb.wal", "__pycache__/", ".pytest_cache/", "*.log"):
        assert pattern in lines, pattern
    assert "!.env.example" in lines


def test_env_example_has_only_blank_secrets():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line.strip().endswith("_API_KEY=") or "_API_KEY" not in line:
            continue
        raise AssertionError(f"Non-blank secret in .env.example: {line.split('=')[0]}")


# Patterns are split so this file does not match itself.
_SECRET_PATTERNS = [re.compile(p) for p in ("AI" + "za[0-9A-Za-z_-]{30,}", "sk-" + "ant-[0-9A-Za-z_-]{20,}")]


def test_no_hardcoded_keys_in_source():
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/**/*")]:
        if path.is_file() and path.suffix in {".py", ".json", ".csv", ".toml"}:
            text = path.read_text(errors="ignore")
            for pat in _SECRET_PATTERNS:
                assert not pat.search(text), f"possible secret in {path}"
