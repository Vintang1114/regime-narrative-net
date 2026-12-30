from datetime import datetime

import pytest

from regime_net import llm_scout
from regime_net.config import MissingSecretError, UnpinnedModelError


class FakeClient:
    """Offline stand-in for an LLM. Counts calls so tests can check the cache is used."""

    def __init__(self, reply: str, model: str = "fake-model") -> None:
        self.model = model
        self.reply = reply
        self.calls = 0

    def complete(self, prompt: str) -> llm_scout.Completion:
        self.calls += 1
        return llm_scout.Completion(self.reply, self.model, 10, 5)


@pytest.fixture
def article():
    return llm_scout.Article(
        article_id="fixture-001", title="Central bank signals slower pace of rate cuts",
        body="Synthetic.", symbols=["SPY", "TLT"],
        published_at=datetime(2024, 3, 1, 14), ingested_at=datetime(2024, 3, 1, 14, 5),
    )


def test_fake_client_satisfies_protocol(llm_response_text):
    assert isinstance(FakeClient(llm_response_text), llm_scout.LLMClient)


def test_parse_strips_markdown_fences(llm_response_text):
    assert llm_scout.parse_response(f"```json\n{llm_response_text}\n```").confidence == 0.7


def test_signals_stamped_with_available_at(con, article, llm_response_text):
    result = llm_scout.parse_response(llm_response_text)
    n = llm_scout.write_signals(con, article, result, "fake-model", embargo_minutes=15)
    assert n == 2
    ts = con.execute("SELECT DISTINCT available_at FROM sentiment_signals").fetchall()
    assert ts == [(datetime(2024, 3, 1, 14, 20),)]  # ingested_at + 15 min embargo


def test_real_clients_require_env_keys():
    with pytest.raises(MissingSecretError):
        llm_scout.GeminiClient("gemini-test")
    with pytest.raises(MissingSecretError):
        llm_scout.ClaudeClient("claude-test")


@pytest.mark.parametrize("model", [None, "", "  ", "gemini-flash-latest"])
def test_gemini_client_rejects_unpinned_model(monkeypatch, model):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    with pytest.raises(UnpinnedModelError, match="GEMINI_MODEL"):
        llm_scout.GeminiClient(model)


def test_gemini_client_accepts_pinned_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    assert llm_scout.GeminiClient("gemini-test-001").model == "gemini-test-001"
