"""FastAPI application exposing search, ask and session endpoints."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .._platform import preload_embedding_runtime

# Must run before psycopg loads its native extension; see campuscopilot._platform.
preload_embedding_runtime()

from ..config import get_config  # noqa: E402
from ..embed.embedder import build_embedder
from ..llm.client import LLMClient
from ..logging_setup import setup_logging
from ..rag.agent import Agent
from ..rag.retriever import Retriever
from ..store.factory import build_store

log = logging.getLogger(__name__)

# Populated at startup; tests can override entries before creating the client.
state: dict[str, Any] = {}


def build_state() -> dict[str, Any]:
    cfg = get_config()
    store = build_store(cfg)
    embedder = build_embedder(cfg.embedding_backend, cfg.embedding_model, cfg.embedding_batch_size)
    retriever = Retriever(store, embedder, cfg)
    agent = Agent(store, retriever, embedder, LLMClient(cfg), cfg)
    return {"cfg": cfg, "store": store, "embedder": embedder, "retriever": retriever,
            "agent": agent, "started_at": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    setup_logging(cfg.log_level)
    if "store" not in state:
        state.update(build_state())
    log.info("api ready", extra={"backend": state["store"].backend_name})
    yield
    store = state.get("store")
    if store is not None:
        store.close()


app = FastAPI(
    title="CampusCopilot",
    description="Agentic RAG over academic course PDFs",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str | None = None
    course: str | None = None
    semester: str | None = None
    grounding: bool | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=50)
    course: str | None = None
    semester: str | None = None
    rerank: bool | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus a real check that the store is reachable."""
    store = state.get("store")
    cfg = state.get("cfg") or get_config()
    payload: dict[str, Any] = {
        "status": "ok",
        "store_backend": getattr(store, "backend_name", "uninitialised"),
        "embedding_model": getattr(state.get("embedder"), "name", "uninitialised"),
        "llm_model": cfg.llm_model,
        "llm_key_present": bool(cfg.groq_api_key),
        "uptime_s": round(time.time() - state.get("started_at", time.time()), 1),
    }
    try:
        payload["documents"] = store.count_documents() if store else 0
        payload["chunks"] = store.count_chunks() if store else 0
    except Exception as exc:
        payload["status"] = "degraded"
        payload["error"] = str(exc)
    return payload


@app.get("/docs_list")
def docs_list(course: str | None = None, semester: str | None = None) -> dict[str, Any]:
    store = state["store"]
    docs = store.list_documents(course=course, semester=semester)
    return {
        "count": len(docs),
        "documents": [
            {
                "doc_id": d.doc_id,
                "filename": d.filename,
                "title": d.title,
                "course": d.course,
                "semester": d.semester,
                "n_pages": d.n_pages,
                "source_url": d.source_url,
            }
            for d in docs
        ],
    }


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    retriever = state["retriever"]
    result = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        course=request.course,
        semester=request.semester,
        rerank=request.rerank,
    )
    return {
        "mode": result.mode,
        "latency_ms": round(result.latency_ms, 2),
        "count": len(result.hits),
        "hits": [
            {
                "chunk_id": h.chunk_id,
                "filename": h.filename,
                "title": h.title,
                "course": h.course,
                "semester": h.semester,
                "page_start": h.page_start,
                "page_end": h.page_end,
                "citation": h.citation(),
                "score": round(float(h.score), 5),
                "rank": h.rank,
                "text": h.text,
            }
            for h in result.hits
        ],
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    agent = state["agent"]
    result = agent.answer(
        question=request.question,
        session_id=request.session_id,
        course=request.course,
        semester=request.semester,
        grounding=request.grounding,
    )
    return result.as_dict()


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    store = state["store"]
    messages = store.get_messages(session_id, limit=50)
    if not messages:
        raise HTTPException(status_code=404, detail="session not found or empty")
    return {"session_id": session_id, "messages": messages}
