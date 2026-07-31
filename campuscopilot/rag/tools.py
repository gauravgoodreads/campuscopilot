"""Tools the LLM can call, plus their OpenAI-compatible JSON schemas."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..store.base import SearchHit, Store
from .retriever import Retriever

log = logging.getLogger(__name__)

MAX_SNIPPET_CHARS = 1800

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search the course PDF corpus for passages relevant to a query. "
                "Returns ranked chunks with the exact filename and page numbers "
                "needed to cite them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query.",
                    },
                    "course": {
                        "type": "string",
                        "description": "Optional course code filter, e.g. CS7015-Deep-Learning.",
                    },
                    "semester": {
                        "type": "string",
                        "description": "Optional semester filter, e.g. Spring2025.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "How many passages to return (default 6, max 15).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_page_snippet",
            "description": (
                "Fetch the raw text of one page of one PDF. Use this to verify a "
                "claim before citing the page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "PDF filename exactly as returned by search_docs.",
                    },
                    "page": {"type": "integer", "description": "1-based page number."},
                },
                "required": ["filename", "page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_docs",
            "description": (
                "List documents in the corpus, optionally filtered by course or "
                "semester. Use to answer questions about what material exists."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "course": {"type": "string", "description": "Optional course filter."},
                    "semester": {"type": "string", "description": "Optional semester filter."},
                },
                "required": [],
            },
        },
    },
]


@dataclass
class ToolContext:
    """Shared state for a single agent turn."""

    store: Store
    retriever: Retriever
    course: str | None = None
    semester: str | None = None
    evidence: list[SearchHit] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def filename_to_doc(self) -> dict[str, str]:
        return {d.filename: d.doc_id for d in self.store.list_documents()}


def _hit_payload(hit: SearchHit) -> dict[str, Any]:
    return {
        "filename": hit.filename,
        "title": hit.title,
        "course": hit.course,
        "semester": hit.semester,
        "page_start": hit.page_start,
        "page_end": hit.page_end,
        "citation": hit.citation(),
        "score": round(float(hit.score), 4),
        "text": hit.text,
    }


def run_tool(name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
    """Dispatch a tool call and return its JSON string result."""
    ctx.calls.append({"name": name, "arguments": arguments})

    if name == "search_docs":
        top_k = int(arguments.get("top_k") or 6)
        top_k = max(1, min(top_k, 15))
        result = ctx.retriever.retrieve(
            query=str(arguments.get("query", "")),
            top_k=top_k,
            course=arguments.get("course") or ctx.course,
            semester=arguments.get("semester") or ctx.semester,
        )
        known = {h.chunk_id for h in ctx.evidence}
        ctx.evidence.extend(h for h in result.hits if h.chunk_id not in known)
        return json.dumps({"results": [_hit_payload(h) for h in result.hits]}, ensure_ascii=True)

    if name == "get_page_snippet":
        filename = str(arguments.get("filename", ""))
        page = int(arguments.get("page") or 0)
        doc_id = ctx.filename_to_doc().get(filename)
        if doc_id is None:
            return json.dumps({"error": f"unknown filename: {filename}"}, ensure_ascii=True)
        text = ctx.store.get_page_text(doc_id, page)
        if text is None:
            return json.dumps(
                {"error": f"page {page} not found in {filename}"}, ensure_ascii=True
            )
        return json.dumps(
            {
                "filename": filename,
                "page": page,
                "citation": f"[{filename} p.{page}]",
                "text": text[:MAX_SNIPPET_CHARS],
                "truncated": len(text) > MAX_SNIPPET_CHARS,
            },
            ensure_ascii=True,
        )

    if name == "list_docs":
        docs = ctx.store.list_documents(
            course=arguments.get("course") or ctx.course,
            semester=arguments.get("semester") or ctx.semester,
        )
        return json.dumps(
            {
                "count": len(docs),
                "documents": [
                    {
                        "filename": d.filename,
                        "title": d.title,
                        "course": d.course,
                        "semester": d.semester,
                        "n_pages": d.n_pages,
                    }
                    for d in docs[:80]
                ],
            },
            ensure_ascii=True,
        )

    return json.dumps({"error": f"unknown tool: {name}"}, ensure_ascii=True)
