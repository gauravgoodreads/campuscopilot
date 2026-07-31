"""API endpoint tests. The LLM is stubbed, so no network access is required."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from campuscopilot.api import app as app_module
from campuscopilot.llm.client import ChatResponse
from campuscopilot.rag.agent import Agent
from campuscopilot.rag.retriever import Retriever
from tests.test_agent import StubLLM

ANSWER = (
    "The Transformer relies entirely on self attention mechanisms "
    "[Attention_Is_All_You_Need.pdf p.2]."
)


@pytest.fixture
def client(store, embedder, config):
    config.abstain_threshold = 0.0
    retriever = Retriever(store, embedder, config)
    llm = StubLLM([ChatResponse(content=ANSWER) for _ in range(10)])

    app_module.state.clear()
    app_module.state.update(
        {
            "cfg": config,
            "store": store,
            "embedder": embedder,
            "retriever": retriever,
            "agent": Agent(store, retriever, embedder, llm, config),
            "started_at": 0.0,
        }
    )
    with TestClient(app_module.app) as test_client:
        yield test_client
    app_module.state.clear()


def test_health_reports_store_contents(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["store_backend"] == "sqlite+numpy"
    assert body["documents"] == 2
    assert body["chunks"] == 5
    assert "llm_key_present" in body


def test_docs_list_returns_every_document(client):
    body = client.get("/docs_list").json()
    assert body["count"] == 2
    assert {d["filename"] for d in body["documents"]} == {
        "Attention_Is_All_You_Need.pdf",
        "Probabilistic_Relevance_Framework.pdf",
    }


def test_docs_list_honours_course_filter(client):
    body = client.get("/docs_list", params={"course": "CS6890-Information-Retrieval"}).json()
    assert body["count"] == 1


def test_search_returns_ranked_hits_with_citations(client):
    body = client.post("/search", json={"query": "self attention", "top_k": 3}).json()

    assert body["count"] >= 1
    assert body["mode"] in {"dense", "hybrid-rrf"}
    first = body["hits"][0]
    assert first["rank"] == 1
    assert ".pdf p." in first["citation"]


def test_search_rerank_flag_switches_mode(client):
    dense = client.post("/search", json={"query": "attention", "rerank": False}).json()
    hybrid = client.post("/search", json={"query": "attention", "rerank": True}).json()
    assert dense["mode"] == "dense"
    assert hybrid["mode"] == "hybrid-rrf"


def test_search_rejects_invalid_top_k(client):
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422


def test_search_rejects_empty_query(client):
    assert client.post("/search", json={"query": ""}).status_code == 422


def test_ask_returns_a_cited_answer(client):
    body = client.post("/ask", json={"question": "What does the Transformer rely on?"}).json()

    assert body["abstained"] is False
    assert body["citations"] == ["[Attention_Is_All_You_Need.pdf p.2]"]
    assert body["session_id"]
    assert body["latency_ms"] >= 0


def test_ask_persists_a_session_that_can_be_read_back(client):
    ask = client.post(
        "/ask", json={"question": "What does the Transformer rely on?", "session_id": "s-api"}
    )
    assert ask.status_code == 200

    body = client.get("/sessions/s-api").json()
    assert body["session_id"] == "s-api"
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]


def test_unknown_session_returns_404(client):
    assert client.get("/sessions/does-not-exist").status_code == 404


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
