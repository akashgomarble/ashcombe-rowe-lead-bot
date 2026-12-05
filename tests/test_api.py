"""API tests (offline: the bot falls back to the rule-based reader without an API key)."""

import pytest

pytest.importorskip("fastapi")   # needs the web extra: uv sync --extra web
from fastapi.testclient import TestClient

from leadbot import api
from leadbot.graph import build_bot
from leadbot.tracing import summarise_usage


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "offline")       # tests never call a paid API, even if .env has a key
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    with TestClient(api.app) as c:
        api._state["bot"] = build_bot(offline=True, handoff=lambda lead: None)   # never hit a real LLM
        yield c


def test_full_seller_journey_over_http(client):
    start = client.post("/sessions").json()
    sid = start["session_id"]
    assert "How may I help you?" in start["reply"]
    for text in ["I want to sell", "Bob", "GU1 3AD", "07700900123"]:
        r = client.post(f"/sessions/{sid}/messages", json={"text": text})
        assert r.status_code == 200
    body = r.json()
    assert body["step"] == "e2_email" and body["qualified"] and "total_ms" in body["trace"]
    session = client.get(f"/sessions/{sid}").json()
    assert len(session["transcript"]) == 9 and session["lead"]["phone"] == "+447700900123"


def test_unknown_session_and_validation(client):
    assert client.post("/sessions/nope/messages", json={"text": "hi"}).status_code == 404
    sid = client.post("/sessions").json()["session_id"]
    assert client.post(f"/sessions/{sid}/messages", json={"text": ""}).status_code == 422
    assert client.post(f"/sessions/{sid}/messages", json={"text": "x" * 2001}).status_code == 422


def test_cost_summary():
    usage = {"gpt-4.1-mini-2025-04-14": {"input_tokens": 1_000_000, "output_tokens": 500_000}}
    s = summarise_usage(usage)
    assert s["input_tokens"] == 1_000_000 and s["cost_usd"] == pytest.approx(0.40 + 0.80)
