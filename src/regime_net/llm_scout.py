"""Narrative layer: turn news into structured sentiment with an LLM, cached for reproducibility.

``make score`` scores waiting headlines with Phi-4 on this computer (through Ollama), following
``docs/TEST_PLAN.md``. ``make score-gemini`` does the same with Gemini, for comparison only.

* Every reply must report which model version answered. If that is not the model we asked for, or it
  differs from earlier replies, scoring stops (:class:`ModelVersionError`).
* An invalid Gemini reply is retried up to three times. Phi-4 gives the same answer to the same request,
  so it gets one try. After that the headline is recorded in
  ``llm_failures`` and left out for good, so nobody can keep retrying until they like the answer.
* Connection, quota and key problems are not invalid replies. They stop the run, and the next run
  carries on from there.

API keys come from ``os.environ`` only. Tests use fake replies and never call a provider.
``ClaudeClient.complete`` is still a stub.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from regime_net import db
from regime_net.config import Settings, require_pinned_model, require_secret

log = logging.getLogger(__name__)

MAX_RETRIES = 3              # extra tries after a first invalid reply
MAX_OUTPUT_TOKENS = 4096     # includes thinking; stops a runaway reply from getting expensive
OLLAMA_URL = "http://localhost:11434"        # this computer only; headlines never leave it

# Bump this whenever the prompt text or output schema changes. It is part of the cache key.
PROMPT_VERSION = "sentiment-v0.2.0"

PROMPT_TEMPLATE = """You are a macro market analyst. Read the article and answer ONLY with JSON:
{{"sentiment": <float -1..1, what this news means for US stocks overall (S&P 500):
                -1 very bad, 0 neutral or unrelated, 1 very good>,
  "confidence": <float 0..1>,
  "regime_relevance": <float 0..1, how much this could shift cross-asset correlations>,
  "narrative": "<= 20 words naming the dominant market narrative"}}

If the article is about something else, such as oil, the dollar, bonds, another country or a single
company, still rate what it means for US stocks overall, not for that asset.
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


class ModelVersionError(RuntimeError):
    """The provider answered with a different model version than expected."""


@dataclass(frozen=True)
class Completion:
    """One raw reply. ``text`` is empty if the provider returned nothing, for example when blocked."""

    text: str
    model_version: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0                   # thinking included, because it is billed
    note: str = ""                           # why the reply ended, for error messages


@dataclass(frozen=True)
class Outcome:
    """What came back for one article after any retries. ``result`` is None if no reply was valid."""

    result: SentimentResult | None
    attempts: int
    model_version: str | None
    input_tokens: int
    output_tokens: int
    error: str = ""


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> Completion:
        """Send ``prompt`` and return the model's reply."""
        ...


class GeminiClient:
    """Primary scorer (Gemini Flash): cheap and fast, run on every article."""

    def __init__(self, model: str | None, thinking_level: str = "low", http_client: Any = None) -> None:
        """``http_client`` lets tests replace the network with canned replies."""
        self.model = require_pinned_model(model, "GEMINI_MODEL")
        api_key = require_secret("GEMINI_API_KEY")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError('google-genai not installed: pip install -e ".[llm]"') from exc

        self._client = genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=120_000,             # milliseconds
                retry_options=types.HttpRetryOptions(attempts=5),   # rate limits and server errors
                httpx_client=http_client,
            ),
        )
        # No temperature or seed: Gemini 3.8 Flash has deprecated the sampling settings.
        self._config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=SentimentResult.model_json_schema(),
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level.upper()),
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

    def complete(self, prompt: str) -> Completion:
        reply = self._client.models.generate_content(
            model=self.model, contents=prompt, config=self._config
        )
        usage = reply.usage_metadata
        if reply.candidates:
            reason = reply.candidates[0].finish_reason
        else:
            reason = reply.prompt_feedback.block_reason if reply.prompt_feedback else None
        return Completion(
            text=reply.text or "",
            model_version=reply.model_version,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0))
            if usage else 0,
            note=str(getattr(reason, "value", reason) or ""),
        )


def _ollama(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


class OllamaClient:
    """A fixed open model on this computer. ``digest`` identifies the exact model file.

    The file's digest is read again for every reply, so replacing the model stops the run.
    """

    def __init__(self, model: str, digest: str, context_tokens: int, max_output_tokens: int) -> None:
        self.model, self.digest = model, digest
        self._options = {"temperature": 0, "seed": 0, "num_ctx": context_tokens,
                         "num_predict": max_output_tokens}

    def installed_digest(self) -> str:
        try:
            models = _ollama("/api/tags")["models"]
        except OSError as exc:
            raise ConnectionError("Ollama is not running. Open the Ollama app and try again.") from exc
        found = {m["name"]: m["digest"] for m in models}
        if self.model not in found:
            raise ModelVersionError(f"{self.model} is not installed. Run: ollama pull {self.model}")
        return found[self.model]

    def complete(self, prompt: str) -> Completion:
        digest = self.installed_digest()
        if digest != self.digest:
            raise ModelVersionError(
                f"{self.model} on this computer is file {digest[:12]}, but the test plan uses "
                f"{self.digest[:12]}")
        reply = _ollama("/api/generate", {
            "model": self.model, "prompt": prompt, "stream": False,
            "format": SentimentResult.model_json_schema(), "options": self._options,
        })
        return Completion(reply.get("response", ""), f"{self.model}@{digest}",
                          reply.get("prompt_eval_count", 0), reply.get("eval_count", 0),
                          reply.get("done_reason", ""))


class ClaudeClient:
    """Optional devil's advocate: challenges the primary score on high-relevance articles."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._api_key = require_secret("ANTHROPIC_API_KEY")

    def complete(self, prompt: str) -> Completion:  # pragma: no cover - not built yet
        raise NotImplementedError("Not built yet: call the anthropic SDK with self._api_key")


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


def request_score(client: LLMClient, article: Article, max_retries: int = MAX_RETRIES) -> Outcome:
    """Ask for one score, retrying invalid replies. Touches no database, so it can run in a thread."""
    prompt = build_prompt(article)
    tokens_in = tokens_out = 0
    version, error = None, ""
    for attempt in range(1, max_retries + 2):
        reply = client.complete(prompt)
        tokens_in += reply.input_tokens
        tokens_out += reply.output_tokens
        if version is not None and reply.model_version != version:
            raise ModelVersionError(f"version changed from {version!r} to {reply.model_version!r}")
        version = reply.model_version
        try:
            result = parse_response(reply.text)
            return Outcome(result, attempt, version, tokens_in, tokens_out)
        except ValueError as exc:            # bad JSON and failed validation are both ValueErrors
            error = f"{type(exc).__name__} (reply ended: {reply.note or 'unknown'})"
    return Outcome(None, max_retries + 1, version, tokens_in, tokens_out, error)


def check_model_version(con, model: str, prompt_version: str, reported: str | None) -> None:
    """Raise unless ``reported`` is ``model`` itself and matches every earlier reply.

    A numbered release such as ``model-001`` or a file digest such as ``model@ab12…`` counts as the same
    model; ``model-lite`` does not.
    """
    if not reported:
        raise ModelVersionError(f"{model}: the reply did not say which model version answered")
    if not re.fullmatch(re.escape(model.removeprefix("models/")) + r"(-[\d-]+|@[0-9a-f]{64})?",
                        reported.removeprefix("models/")):
        raise ModelVersionError(f"asked for {model!r} but {reported!r} answered")
    earlier = {r[0] for table in ("llm_cache", "llm_failures") for r in con.execute(
        f"SELECT DISTINCT model_version FROM {table} "
        "WHERE model = ? AND prompt_version = ? AND model_version IS NOT NULL",
        [model, prompt_version]).fetchall()}
    if earlier - {reported}:
        raise ModelVersionError(
            f"{model}: earlier replies came from {sorted(earlier)}, this one from {reported!r}. "
            "The test plan says to stop scoring and write a new plan version.")


def save_outcome(
    con, model: str, article: Article, outcome: Outcome,
    prompt_version: str = PROMPT_VERSION, embargo_minutes: int = 0,
) -> None:
    """Check the model version, then store the score and its signals, or the failure, in one step."""
    check_model_version(con, model, prompt_version, outcome.model_version)
    con.execute("BEGIN")
    try:
        if outcome.result is not None:
            db.put_cached_response(
                con, model=model, prompt_version=prompt_version, article_id=article.article_id,
                response_json=outcome.result.model_dump_json(), input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens, model_version=outcome.model_version,
            )
            write_signals(con, article, outcome.result, model, prompt_version, embargo_minutes)
        else:
            con.execute(
                "INSERT INTO llm_failures VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [db.make_cache_key(model, prompt_version, article.article_id), model, prompt_version,
                 article.article_id, outcome.attempts, outcome.error, outcome.model_version,
                 outcome.input_tokens, outcome.output_tokens, db.utcnow()],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def unscored_articles(
    con, model: str, start: date, limit: int | None = None, prompt_version: str = PROMPT_VERSION
) -> list[Article]:
    """Articles available from ``start`` with neither a score nor a recorded failure, oldest first."""
    rows = con.execute(
        """
        SELECT article_id, title, body, symbols, published_at, ingested_at FROM news_events n
        WHERE ingested_at >= ?
          AND NOT EXISTS (SELECT 1 FROM llm_cache c WHERE c.article_id = n.article_id
                          AND c.model = ? AND c.prompt_version = ?)
          AND NOT EXISTS (SELECT 1 FROM llm_failures f WHERE f.article_id = n.article_id
                          AND f.model = ? AND f.prompt_version = ?)
        ORDER BY ingested_at, article_id LIMIT ?
        """,
        [start, model, prompt_version, model, prompt_version, 2**62 if limit is None else limit],
    ).fetchall()
    return [Article(article_id=r[0], title=r[1], body=r[2], symbols=r[3] or [], published_at=r[4],
                    ingested_at=r[5]) for r in rows]


def score_all(
    path: str | Path, client: LLMClient, start: date, *, limit: int | None = None,
    embargo_minutes: int = 0, workers: int = 4, group: int = 20, max_retries: int = MAX_RETRIES,
) -> dict[str, int]:
    """Score up to ``limit`` waiting articles, saving after each group.

    If a request fails, the finished replies in its group are saved before the error is raised.
    """
    con = db.open_for_writing(path)
    try:
        todo = unscored_articles(con, client.model, start, limit)
    finally:
        con.close()
    totals = {"scored": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0}
    log.info("%d headlines to score", len(todo))

    def attempt(article: Article) -> Outcome | Exception:
        try:
            return request_score(client, article, max_retries)
        except Exception as exc:             # kept, so that paid replies in the group get saved first
            return exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(todo), group):
            batch = todo[i:i + group]
            outcomes = list(pool.map(attempt, batch))
            con = db.open_for_writing(path)
            try:
                for article, outcome in zip(batch, outcomes, strict=True):
                    if isinstance(outcome, Exception):
                        continue
                    save_outcome(con, client.model, article, outcome, embargo_minutes=embargo_minutes)
                    totals["scored" if outcome.result else "failed"] += 1
                    totals["input_tokens"] += outcome.input_tokens
                    totals["output_tokens"] += outcome.output_tokens
            finally:
                con.close()
            log.info("%d/%d done: %s", min(i + group, len(todo)), len(todo), totals)
            for outcome in outcomes:
                if isinstance(outcome, Exception):
                    raise outcome
    return totals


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


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    from regime_net.test_plan import PLAN  # imported here because the plan pins this module's prompt

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="regime-score", description="Score headlines for the test plan.")
    amount = parser.add_mutually_exclusive_group()
    amount.add_argument("--limit", type=int, default=20, help="most headlines to score (default 20)")
    amount.add_argument("--all", action="store_true", help="score every waiting headline")
    parser.add_argument("--gemini", action="store_true",
                        help="use GEMINI_MODEL instead, for comparison; not part of the test plan")
    parser.add_argument("--start", type=date.fromisoformat, default=date.fromisoformat(PLAN.test_start),
                        help="skip headlines before this day")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    client: LLMClient
    if args.gemini:
        client, workers, retries = GeminiClient(settings.gemini_model), 4, MAX_RETRIES
    else:
        client = OllamaClient(PLAN.model, PLAN.model_digest, PLAN.context_tokens, PLAN.max_output_tokens)
        workers, retries = 1, PLAN.max_retries
    totals = score_all(args.db, client, args.start, limit=None if args.all else args.limit,
                       embargo_minutes=PLAN.embargo_minutes, workers=workers, max_retries=retries)
    log.info("finished: %s", totals)


if __name__ == "__main__":
    main()
