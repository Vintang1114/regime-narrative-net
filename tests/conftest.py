"""Shared fixtures. Every test runs offline: no API keys, no network, in-memory DuckDB only."""

from __future__ import annotations

import importlib.metadata
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_net import db, freshness, ingest

FIXTURES = Path(__file__).parent / "fixtures"
SECRET_VARS = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY")


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove real keys from the environment and block outbound connections."""
    for var in SECRET_VARS:
        monkeypatch.delenv(var, raising=False)

    def _blocked(*_a, **_k):
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the owner's REGIME_* variables, ``.env``, installed post-ingest hooks and health checks out of
    every test.

    A test that needs one of these sets it itself.
    """
    for var in [v for v in os.environ if v.startswith("REGIME_")]:
        monkeypatch.delenv(var)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: False)

    real_entry_points = importlib.metadata.entry_points

    def _entry_points(**params):
        if params.get("group") in (ingest.POST_INGEST_GROUP, freshness.HEALTH_CHECK_GROUP):
            return []
        return real_entry_points(**params)

    monkeypatch.setattr(importlib.metadata, "entry_points", _entry_points)


@pytest.fixture
def con():
    connection = db.connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def llm_response_text() -> str:
    return json.dumps(json.loads((FIXTURES / "llm_response_sample.json").read_text()))


def make_synthetic_returns(
    n: int = 800, crash_at: int = 500, crash_len: int = 40, seed: int = 0
) -> pd.DataFrame:
    """Synthetic daily log returns for SPY/QQQ/TLT/GLD with one planted stress episode.

    Calm: about 8% annual vol with positive drift and weak coupling. Crash: a strong common bearish factor,
    about 45% vol, enough to cross both frozen label thresholds.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-02", periods=n, name="ts")
    betas = np.array([1.0, 1.2, -0.5, 0.2])
    common = rng.normal(0.0008, 0.003, n)
    idio = rng.normal(0, 0.004, (n, 4))
    crash = slice(crash_at, crash_at + crash_len)
    common[crash] = rng.normal(-0.008, 0.025, crash_len)
    idio[crash] *= 0.5
    rets = common[:, None] * betas + idio
    return pd.DataFrame(rets, index=idx, columns=["SPY", "QQQ", "TLT", "GLD"])


@pytest.fixture
def synthetic_returns():
    return make_synthetic_returns
