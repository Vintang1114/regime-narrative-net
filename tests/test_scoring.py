"""Headline scoring, end to end, with canned replies. Nothing here reaches the network."""

import json
from datetime import date, datetime

import pandas as pd
import pytest

from regime_net import db
from regime_net import llm_scout as scout
from regime_net.test_plan import PLAN

MODEL = "gemini-3.8-flash"
GOOD = json.dumps({"sentiment": -0.4, "confidence": 0.8, "regime_relevance": 0.5, "narrative": "Rates fear"})
START = date(2026, 4, 1)


class Fake:
    """Replies in order, then repeats the last one. An exception in the list is raised."""

    def __init__(self, *replies, version=MODEL):
        self.model, self.replies, self.version, self.calls = MODEL, list(replies), version, 0

    def complete(self, prompt):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, scout.Completion):
            return reply
        return scout.Completion(reply, self.version, 100, 20)


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "t.duckdb"
    con = db.connect(p)
    ts = [datetime(2026, 4, 1, 12), datetime(2026, 4, 1, 16), datetime(2026, 4, 2, 12)]
    db.insert_news(con, pd.DataFrame([
        {"article_id": f"a{i}", "source": "gdelt", "title": f"Headline {i}",
         "published_at": t, "ingested_at": t}
        for i, t in enumerate(ts)]))
    con.close()
    return p


def _rows(path, sql):
    con = db.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _score(path, client, **kw):
    return scout.score_all(path, client, START, workers=1, **kw)


def test_scores_are_saved_once_with_version_and_timing(path):
    client = Fake(GOOD)
    assert _score(path, client, limit=2, embargo_minutes=15) == {
        "scored": 2, "failed": 0, "input_tokens": 200, "output_tokens": 40}
    assert _rows(path, "SELECT DISTINCT model_version, input_tokens FROM llm_cache") == [(MODEL, 100)]
    assert _rows(path, "SELECT symbol, available_at FROM sentiment_signals WHERE article_id = 'a0'") == [
        ("__MARKET__", datetime(2026, 4, 1, 12, 15))]
    assert _score(path, client)["scored"] == 1       # only the one still waiting
    assert _score(path, client)["scored"] == 0 and client.calls == 3


def test_invalid_reply_is_retried_then_accepted(path):
    client = Fake("not json", '{"sentiment": 9}', GOOD)
    totals = _score(path, client, limit=1)
    assert totals["scored"] == 1 and client.calls == 3
    assert totals["input_tokens"] == 300             # failed tries are paid for, so they are counted


def test_headline_is_left_out_after_three_retries_and_never_retried(path):
    client = Fake(scout.Completion("", MODEL, 100, 0, "SAFETY"))
    assert _score(path, client, limit=1)["failed"] == 1
    assert client.calls == 4
    attempts, error = _rows(path, "SELECT attempts, error FROM llm_failures")[0]
    assert attempts == 4 and "SAFETY" in error
    assert not _rows(path, "SELECT * FROM llm_cache")
    con = db.connect(path)
    assert [a.article_id for a in scout.unscored_articles(con, MODEL, START)] == ["a1", "a2"]
    con.close()


def test_version_change_between_runs_stops_scoring(path):
    _score(path, Fake(GOOD, version=f"{MODEL}-001"), limit=1)
    with pytest.raises(scout.ModelVersionError, match="new plan version"):
        _score(path, Fake(GOOD, version=f"{MODEL}-002"), limit=1)
    assert len(_rows(path, "SELECT * FROM llm_cache")) == 1


@pytest.mark.parametrize("version", ["gemini-4-flash", f"{MODEL}-lite", None, ""])
def test_unexpected_or_missing_version_is_never_saved(path, version):
    with pytest.raises(scout.ModelVersionError):
        _score(path, Fake(GOOD, version=version))
    assert not _rows(path, "SELECT * FROM llm_cache") and not _rows(path, "SELECT * FROM sentiment_signals")


def test_outage_saves_finished_replies_and_is_not_a_failed_headline(path):
    with pytest.raises(ConnectionError):
        _score(path, Fake(GOOD, ConnectionError("down"), GOOD))
    assert _rows(path, "SELECT article_id FROM llm_cache ORDER BY 1") == [("a0",), ("a2",)]
    assert not _rows(path, "SELECT * FROM llm_failures")
    assert _score(path, Fake(GOOD))["scored"] == 1


def test_old_database_gains_the_version_column(tmp_path):
    import duckdb
    p = tmp_path / "old.duckdb"
    con = duckdb.connect(str(p))
    con.execute("CREATE TABLE llm_cache (cache_key VARCHAR PRIMARY KEY, model VARCHAR NOT NULL, "
                "prompt_version VARCHAR NOT NULL, article_id VARCHAR NOT NULL, "
                "response_json VARCHAR NOT NULL, input_tokens INTEGER, output_tokens INTEGER, "
                "created_at TIMESTAMP NOT NULL, "
                "UNIQUE (model, prompt_version, article_id))")
    con.execute("INSERT INTO llm_cache VALUES ('k','m','v','a','{}',1,2,now()::TIMESTAMP)")
    con.close()
    con = db.connect(p)
    assert db.get_cached_response(con, "k") == "{}"
    db.put_cached_response(con, model="m", prompt_version="v", article_id="b", response_json="{}",
                           model_version="m-1")
    assert con.execute("SELECT model_version FROM llm_cache ORDER BY article_id").fetchall() == [
        (None,), ("m-1",)]
    con.close()


# ------------------------------------------------------------- Phi-4 through Ollama


def _fake_ollama(monkeypatch, digest=PLAN.model_digest, text=GOOD):
    sent = []

    def reply(path, payload=None):
        if path == "/api/tags":
            return {"models": [{"name": PLAN.model, "digest": digest}]}
        sent.append(payload)
        return {"response": text, "prompt_eval_count": 200, "eval_count": 40, "done_reason": "stop"}

    monkeypatch.setattr(scout, "_ollama", reply)
    return sent


def test_command_scores_with_the_planned_model_and_settings(monkeypatch, path):
    sent = _fake_ollama(monkeypatch)
    scout.main(["--db", str(path), "--all"])         # no API key is set in tests
    assert _rows(path, "SELECT DISTINCT model, model_version FROM llm_cache") == [
        (PLAN.model, f"{PLAN.model}@{PLAN.model_digest}")]
    assert _rows(path, "SELECT available_at FROM sentiment_signals WHERE article_id = 'a0'") == [
        (datetime(2026, 4, 1, 12, PLAN.embargo_minutes),)]
    assert len(sent) == 3 and sent[0]["options"] == {
        "temperature": PLAN.temperature, "seed": PLAN.seed, "num_ctx": PLAN.context_tokens,
        "num_predict": PLAN.max_output_tokens}
    assert "sentiment" in sent[0]["format"]["required"] and "Headline 0" in sent[0]["prompt"]


def test_replaced_model_file_stops_before_scoring(monkeypatch, path):
    sent = _fake_ollama(monkeypatch, digest="0" * 64)
    with pytest.raises(scout.ModelVersionError, match="test plan"):
        scout.main(["--db", str(path)])
    assert not sent and not _rows(path, "SELECT * FROM llm_cache")


def test_phi4_gets_one_try_per_headline(monkeypatch, path):
    sent = _fake_ollama(monkeypatch, text="{")
    scout.main(["--db", str(path), "--limit", "1"])
    assert len(sent) == 1 and _rows(path, "SELECT attempts FROM llm_failures") == [(1,)]


def test_ollama_problems_are_explained(monkeypatch):
    client = scout.OllamaClient("other:1b", "x", 10, 10)
    _fake_ollama(monkeypatch)
    with pytest.raises(scout.ModelVersionError, match="ollama pull other:1b"):
        client.complete("x")

    def down(path, payload=None):
        raise OSError("refused")

    monkeypatch.setattr(scout, "_ollama", down)
    with pytest.raises(ConnectionError, match="Open the Ollama app"):
        client.complete("x")


def test_gemini_command_needs_a_pinned_model(monkeypatch, path):
    monkeypatch.setenv("GEMINI_MODEL", "")
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        scout.main(["--gemini", "--db", str(path)])


# ------------------------------------------------------------- the real SDK, with a fake network


def _gemini(monkeypatch, handler):
    pytest.importorskip("google.genai")
    httpx = pytest.importorskip("httpx2")    # the HTTP library the SDK uses

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-a-real-key")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return httpx, scout.GeminiClient(MODEL, http_client=http)


def test_gemini_request_and_reply(monkeypatch, path):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": GOOD}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 40, "thoughtsTokenCount": 60},
            "modelVersion": MODEL})

    httpx, client = _gemini(monkeypatch, handler)
    assert _score(path, client, limit=1) == {
        "scored": 1, "failed": 0, "input_tokens": 150, "output_tokens": 100}
    request, body = seen[0], json.loads(seen[0].content)
    assert request.url.path.endswith(f"/models/{MODEL}:generateContent")
    assert "dummy" not in str(request.url) and request.headers["x-goog-api-key"] == "dummy-not-a-real-key"
    assert "Headline 0" in body["contents"][0]["parts"][0]["text"]
    config = body["generationConfig"]
    # The SDK may spell the key thinkingLevel or thinking_level.
    assert list(config["thinkingConfig"].values()) == ["LOW"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["required"] == [
        "sentiment", "confidence", "regime_relevance", "narrative"]
    assert config["maxOutputTokens"] == scout.MAX_OUTPUT_TOKENS and "temperature" not in config


def test_gemini_blocked_prompt_is_an_empty_reply(monkeypatch):
    httpx, client = _gemini(monkeypatch, lambda request: httpx.Response(200, json={
        "promptFeedback": {"blockReason": "SAFETY"}, "modelVersion": MODEL}))
    reply = client.complete("x")
    assert reply.text == "" and reply.note == "SAFETY" and reply.model_version == MODEL


def test_gemini_bad_key_stops_the_run(monkeypatch, path):
    httpx, client = _gemini(monkeypatch, lambda request: httpx.Response(400, json={
        "error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}}))
    with pytest.raises(Exception, match="API key not valid") as caught:
        _score(path, client, limit=1)
    assert "dummy" not in str(caught.value)
    assert not _rows(path, "SELECT * FROM llm_failures")
