"""Agentic answer generation with tool calling, citations and an abstain path."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..config import Config, get_config
from ..embed.embedder import Embedder
from ..llm.client import LLMClient, LLMUnavailable
from ..store.base import SearchHit, Store
from .citations import parse_citations, verify_citations
from .confidence import ConfidenceReport, score_confidence
from .retriever import Retriever
from .tools import TOOL_SCHEMAS, ToolContext, run_tool

log = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "I cannot answer this from the indexed course material. The retrieved "
    "passages do not contain enough supporting evidence."
)

GROUNDED_SYSTEM_PROMPT = """You are CampusCopilot, an assistant that answers questions strictly from a corpus of course PDFs.

Rules you must follow:
1. Call search_docs before answering. Call it again with different wording if the first results are weak.
2. Answer ONLY from text returned by the tools. Never use outside knowledge.
3. Every factual sentence must end with a page-level citation in exactly this form: [filename.pdf p.4]. Use [filename.pdf p.4-5] for a span. Use the filename exactly as the tools return it.
4. If the retrieved passages do not contain the answer, reply with exactly this and nothing else: {abstain}
5. Be concise: at most four sentences.
"""

UNGROUNDED_SYSTEM_PROMPT = """You are CampusCopilot, an assistant that answers questions about machine learning course material.

You may call search_docs to look things up. Answer the user's question helpfully and concisely in at most four sentences. Add citations like [filename.pdf p.4] where you can.
"""


@dataclass
class AgentAnswer:
    answer: str
    abstained: bool
    confidence: ConfidenceReport
    citations: list[str]
    evidence: list[SearchHit] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    degraded: bool = False
    error: str | None = None
    session_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "abstained": self.abstained,
            "confidence": self.confidence.as_dict(),
            "citations": self.citations,
            "evidence": [
                {
                    "filename": h.filename,
                    "citation": h.citation(),
                    "course": h.course,
                    "semester": h.semester,
                    "score": round(float(h.score), 4),
                }
                for h in self.evidence[:10]
            ],
            "tool_calls": self.tool_calls,
            "latency_ms": round(self.latency_ms, 2),
            "degraded": self.degraded,
            "error": self.error,
            "session_id": self.session_id,
        }


class Agent:
    """Tool-calling RAG agent with confidence-gated abstention."""

    def __init__(
        self,
        store: Store,
        retriever: Retriever,
        embedder: Embedder,
        llm: LLMClient | None = None,
        config: Config | None = None,
    ) -> None:
        self.cfg = config or get_config()
        self.store = store
        self.retriever = retriever
        self.embedder = embedder
        self.llm = llm if llm is not None else LLMClient(self.cfg)

    def answer(
        self,
        question: str,
        session_id: str | None = None,
        course: str | None = None,
        semester: str | None = None,
        grounding: bool | None = None,
    ) -> AgentAnswer:
        """Answer one question.

        Args:
            grounding: when True (default from config) the strict grounding
                prompt is used and the confidence gate can force an abstain.
                When False both are disabled - this exists so the evaluation
                harness can measure a genuine grounding-on vs grounding-off
                comparison.
        """
        enforce = self.cfg.grounding_enforced if grounding is None else grounding
        started = time.perf_counter()
        session_id = session_id or f"sess-{uuid.uuid4().hex[:12]}"

        ctx = ToolContext(
            store=self.store, retriever=self.retriever, course=course, semester=semester
        )

        # Always retrieve once up front so confidence and the abstain gate work
        # even if the model decides not to call a tool.
        seed = self.retriever.retrieve(
            question, top_k=self.cfg.top_k, course=course, semester=semester
        )
        ctx.evidence.extend(seed.hits)
        confidence = score_confidence(question, seed.hits, self.embedder)

        if enforce and confidence.score < self.cfg.abstain_threshold:
            answer = AgentAnswer(
                answer=ABSTAIN_MESSAGE,
                abstained=True,
                confidence=confidence,
                citations=[],
                evidence=seed.hits,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                session_id=session_id,
            )
            self._persist(session_id, question, answer)
            return answer

        history = self._history_messages(session_id)
        system_prompt = (
            GROUNDED_SYSTEM_PROMPT.format(abstain=ABSTAIN_MESSAGE)
            if enforce
            else UNGROUNDED_SYSTEM_PROMPT
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": question})

        degraded = False
        error: str | None = None
        text = ""

        try:
            text = self._tool_loop(messages, ctx)
        except LLMUnavailable as exc:
            degraded = True
            error = str(exc)
            text = self._extractive_fallback(seed.hits)
            log.error("llm unavailable, degraded to extractive answer", extra={"error": error})

        # Recompute confidence over everything the agent actually looked at.
        confidence = score_confidence(question, ctx.evidence or seed.hits, self.embedder)

        abstained = text.strip().startswith(ABSTAIN_MESSAGE[:40])
        if enforce and not abstained:
            text, abstained = self._enforce_grounding(text, ctx, confidence, abstained)

        answer = AgentAnswer(
            answer=text.strip(),
            abstained=abstained,
            confidence=confidence,
            citations=[c.raw for c in parse_citations(text)],
            evidence=ctx.evidence,
            tool_calls=ctx.calls,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            degraded=degraded,
            error=error,
            session_id=session_id,
        )
        self._persist(session_id, question, answer)
        return answer

    # ------------------------------------------------------------------ internals

    def _tool_loop(self, messages: list[dict[str, Any]], ctx: ToolContext) -> str:
        """Run the LLM tool-calling loop until it produces a final answer."""
        for _ in range(self.cfg.max_tool_iterations):
            response = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            if not response.tool_calls:
                return response.content

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content or None,
                    "tool_calls": response.tool_calls,
                }
            )
            for call in response.tool_calls:
                function = call.get("function", {})
                name = function.get("name", "")
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = run_tool(name, arguments, ctx)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "name": name,
                        "content": result,
                    }
                )

        # Out of tool budget: ask once more with tools disabled.
        final = self.llm.chat(messages, tools=None)
        return final.content

    def _enforce_grounding(
        self,
        text: str,
        ctx: ToolContext,
        confidence: ConfidenceReport,
        abstained: bool,
    ) -> tuple[str, bool]:
        """Abstain when the produced answer has no verifiable citation."""
        if confidence.score < self.cfg.abstain_threshold:
            return ABSTAIN_MESSAGE, True

        checks = verify_citations(text, self.store, ctx.filename_to_doc())
        if not checks:
            return ABSTAIN_MESSAGE, True
        if not any(c.resolved for c in checks):
            # Every citation points at a file or page that does not exist.
            return ABSTAIN_MESSAGE, True
        return text, abstained

    def _extractive_fallback(self, hits: list[SearchHit]) -> str:
        """No-LLM degradation path: quote the top passages with citations.

        Clearly labelled so it can never be mistaken for a generated answer.
        """
        if not hits:
            return ABSTAIN_MESSAGE
        lines = [
            "LLM generation is unavailable, so here are the most relevant "
            "passages from the course material:"
        ]
        for hit in hits[:3]:
            snippet = " ".join(hit.text.split()[:60])
            lines.append(f"- {snippet}... {hit.citation()}")
        return "\n".join(lines)

    def _history_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Load prior turns of this session as plain chat messages."""
        try:
            stored = self.store.get_messages(session_id, limit=6)
        except Exception:
            return []
        return [
            {"role": m["role"], "content": m["content"]}
            for m in stored
            if m["role"] in {"user", "assistant"} and m["content"]
        ]

    def _persist(self, session_id: str, question: str, answer: AgentAnswer) -> None:
        try:
            self.store.append_message(session_id, "user", question)
            self.store.append_message(
                session_id,
                "assistant",
                answer.answer,
                metadata={
                    "abstained": answer.abstained,
                    "confidence": answer.confidence.score,
                    "citations": answer.citations,
                },
            )
        except Exception as exc:
            log.warning("failed to persist session", extra={"error": str(exc)})
