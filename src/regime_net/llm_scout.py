"""Narrative layer: turn news into structured sentiment with an LLM, cached for reproducibility.

Week 1 status: the prompt, the response schema, the cache-first scoring loop and the
point-in-time signal writes all work, and tests drive them with a fake client.
The real provider calls (``GeminiClient.complete``, ``ClaudeClient.complete``) are
Week 3 stubs. API keys come from ``os.environ`` only.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from regime_net import db
from regime_net.config import require_pinned_model, require_secret

# Bump this whenever the prompt text or output schema changes. It is part of the cache key.
PROMPT_VERSION = "sentiment-v0.1.0"

PROMPT_TEMPLATE = """You are a macro market analyst. Read the article and answer ONLY with JSON:
{{"sentiment": <float -1..1, bearish..bullish>,
  "confidence": <float 0..1>,
  "regime_relevance": <float 0..1, how much this could shift cross-asset correlations>,
  "narrative": "<= 20 words naming the dominant market narrative"}}

Use only information in the article. Do not use knowledge of later events.

Tickers: {symbols}
Published: {published_at}
Title: {title}
Body: {body}
"""


class Article(BaseModel):
    article_id: str
    title: str
    body: str | None = None
    symbols: list[str] = Field(default_factory=list)
    published_at: datetime
    ingested_at: datetime


class SentimentResult(BaseModel):
    sentiment: float = Field(ge=-1, le=1)
    confidence: float = Field(ge=0, le=1)
    regime_relevance: float = Field(ge=0, le=1)
    narrative: str


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        """Return the model's raw text completion for ``prompt``."""
        ...


class GeminiClient:
    """Primary scorer (Gemini Flash): cheap and fast, run on every article."""

    def __init__(self, model: str | None) -> None:
        self.model = require_pinned_model(model, "GEMINI_MODEL")
        self._api_key = require_secret("GEMINI_API_KEY")

    def complete(self, prompt: str) -> str:  # pragma: no cover - Week 3
        raise NotImplementedError("Week 3: call google-genai with self._api_key")


class ClaudeClient:
    """Optional devil's advocate: challenges the primary score on high-relevance articles."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._api_key = require_secret("ANTHROPIC_API_KEY")

    def complete(self, prompt: str) -> str:  # pragma: no cover - Week 3
        raise NotImplementedError("Week 3: call the anthropic SDK with self._api_key")


def build_prompt(article: Article) -> str:
    return PROMPT_TEMPLATE.format(
        symbols=", ".join(article.symbols) or "n/a",
        published_at=article.published_at.isoformat(),
        title=article.title,
        body=(article.body or "")[:6000],
    )


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_response(raw: str) -> SentimentResult:
    """Parse and validate a model reply. Raises if it is malformed, so bad replies never get cached."""
    return SentimentResult.model_validate(json.loads(_FENCE.sub("", raw.strip())))


def score_article(
    con, client: LLMClient, article: Article, prompt_version: str = PROMPT_VERSION
) -> tuple[SentimentResult, bool]:
    """Score one article, checking the cache first. Returns ``(result, cache_hit)``."""
    key = db.make_cache_key(client.model, prompt_version, article.article_id)
    cached = db.get_cached_response(con, key)
    if cached is not None:
        return parse_response(cached), True

    result = parse_response(client.complete(build_prompt(article)))
    db.put_cached_response(
        con, model=client.model, prompt_version=prompt_version,
        article_id=article.article_id, response_json=result.model_dump_json(),
    )
    return result, False


def available_at(article: Article, embargo_minutes: int = 0) -> datetime:
    """Earliest moment a signal from this article could have existed live."""
    return max(article.published_at, article.ingested_at) + timedelta(minutes=embargo_minutes)


def write_signals(
    con,
    article: Article,
    result: SentimentResult,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    embargo_minutes: int = 0,
    critique: str | None = None,
) -> int:
    """Write one sentiment row per tagged symbol, stamped with ``available_at``."""
    ts = available_at(article, embargo_minutes)
    symbols = article.symbols or ["__MARKET__"]
    for sym in symbols:
        con.execute(
            "INSERT OR REPLACE INTO sentiment_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [article.article_id, sym, model, prompt_version, result.sentiment, result.confidence,
             result.regime_relevance, result.narrative, critique, ts, db.utcnow()],
        )
    return len(symbols)


def devils_advocate(
    client: LLMClient, article: Article, primary: SentimentResult
) -> str:  # pragma: no cover - Week 3
    """Week 3: ask a second model to argue against ``primary`` and return its critique."""
    raise NotImplementedError
