"""Runtime configuration.

Every setting, and API keys in particular, is read only from ``os.environ``.
A local ``.env`` file (git-ignored) can fill the environment through
python-dotenv, but values are never hardcoded and never read from anywhere else.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr

DEFAULT_UNIVERSE: tuple[str, ...] = (
    # Equities
    "SPY", "QQQ", "IWM", "EFA", "EEM", "XLF", "XLE", "VNQ",
    # Rates & credit
    "TLT", "IEF", "HYG", "LQD",
    # Commodities & FX
    "GLD", "SLV", "USO", "UUP",
)

# A cash benchmark series (e.g. BIL) downloaded with the prices but kept out of the model universe.
DEFAULT_CASH_SYMBOLS: tuple[str, ...] = ("BIL",)

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"


class MissingSecretError(RuntimeError):
    """Raised when code needs an API key that is not in the environment."""


class UnpinnedModelError(ValueError):
    """Raised when an LLM model id is missing or is a floating alias."""


def _env(name: str, default: str = "") -> str:
    """Read ``name`` from ``os.environ``; blank values count as unset."""
    return os.environ.get(name, "").strip() or default


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    if not value:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_date(name: str) -> date | None:
    value = _env(name)
    return date.fromisoformat(value) if value else None


DEFAULT_DATA_START = date(2015, 1, 1)


class Settings(BaseModel):
    """Immutable, validated project settings."""

    model_config = ConfigDict(frozen=True)

    db_path: Path = Path("data/regime.duckdb")
    universe: tuple[str, ...] = DEFAULT_UNIVERSE
    cash_symbols: tuple[str, ...] = DEFAULT_CASH_SYMBOLS
    data_start: date = DEFAULT_DATA_START
    eval_start: date | None = Field(
        default=None,
        description="First date of the walk-forward test set. Must be after the LLM training cutoff.",
    )
    news_embargo_minutes: int = Field(default=15, ge=0)

    gemini_model: str | None = None  # no default: must be pinned, see require_pinned_model
    claude_model: str = DEFAULT_CLAUDE_MODEL
    enable_devils_advocate: bool = False
    notify: bool = False  # REGIME_NOTIFY=1: Mac notification after `regime-ingest prices` (regime_net.notify)
    backup: bool = True  # REGIME_BACKUP=0: no database copy after `regime-ingest prices` (regime_net.backup)
    backup_dir: Path | None = None  # REGIME_BACKUP_DIR: second folder that gets a copy of each backup

    gemini_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> Settings:
        """Build settings from ``os.environ``, filling it from ``.env`` first if one exists.

        ``load_dotenv`` never overrides variables already set in the real environment.
        """
        if load_dotenv_file:
            from dotenv import load_dotenv

            load_dotenv(override=False)

        universe_raw = _env("REGIME_UNIVERSE")
        universe = (
            tuple(s.strip().upper() for s in universe_raw.split(",") if s.strip())
            if universe_raw
            else DEFAULT_UNIVERSE
        )
        cash_raw = _env("REGIME_CASH_SYMBOLS")
        cash_symbols = (
            tuple(s.strip().upper() for s in cash_raw.split(",") if s.strip())
            if cash_raw and cash_raw.lower() != "none"
            else () if cash_raw.lower() == "none" else DEFAULT_CASH_SYMBOLS
        )
        gemini_key = _env("GEMINI_API_KEY")
        anthropic_key = _env("ANTHROPIC_API_KEY")

        return cls(
            db_path=Path(_env("REGIME_DB_PATH", "data/regime.duckdb")),
            universe=universe,
            cash_symbols=cash_symbols,
            data_start=_env_date("DATA_START_DATE") or DEFAULT_DATA_START,
            eval_start=_env_date("EVAL_START_DATE"),
            news_embargo_minutes=int(_env("NEWS_EMBARGO_MINUTES", "15")),
            gemini_model=_env("GEMINI_MODEL") or None,
            claude_model=_env("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
            enable_devils_advocate=_env_bool("ENABLE_DEVILS_ADVOCATE"),
            notify=_env_bool("REGIME_NOTIFY"),
            backup=_env_bool("REGIME_BACKUP", True),
            backup_dir=Path(_env("REGIME_BACKUP_DIR")).expanduser() if _env("REGIME_BACKUP_DIR") else None,
            gemini_api_key=SecretStr(gemini_key) if gemini_key else None,
            anthropic_api_key=SecretStr(anthropic_key) if anthropic_key else None,
        )


def require_pinned_model(model: str | None, env_var: str) -> str:
    """Return ``model``, or raise if it is blank or a floating ``latest`` alias.

    The model id is part of the ``llm_cache`` key. If an alias moved to a new model, the key would
    stay the same and one experiment would silently mix outputs from different models.
    """
    name = (model or "").strip()
    if not name:
        raise UnpinnedModelError(f"{env_var} is not set. Set it to an exact model id in .env.")
    if "latest" in name.lower():
        raise UnpinnedModelError(f"{env_var}={name!r} is a floating alias. Use an exact model id.")
    return name


def require_secret(name: str) -> str:
    """Return the API key ``name`` from ``os.environ``, or raise a clear error."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingSecretError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or export {name} in your shell."
        )
    return value
