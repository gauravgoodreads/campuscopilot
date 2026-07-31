"""Retrieval with optional hybrid BM25 + dense reranking.

Two modes, both exposed so the evaluation harness can measure them separately:

  dense-only : pgvector / numpy cosine top-k.
  reranked   : dense top-N and BM25 top-N fused with Reciprocal Rank Fusion.

RRF is used rather than score averaging because BM25 scores and cosine
similarities are on incomparable scales; RRF only needs the rank order.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from ..config import Config, get_config
from ..embed.embedder import Embedder
from ..store.base import SearchHit, Store
from .bm25 import BM25Index

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    hits: list[SearchHit]
    mode: str
    latency_ms: float


class Retriever:
    """Vector search with metadata filters, plus an optional RRF rerank stage."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        config: Config | None = None,
        bm25: BM25Index | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = config or get_config()
        self._bm25 = bm25

    def bm25_index(self) -> BM25Index:
        """Build the BM25 index lazily from the stored chunks."""
        if self._bm25 is None:
            chunks = self.store.iter_chunks()
            self._bm25 = BM25Index([c.chunk_id for c in chunks], [c.text for c in chunks])
            log.info("bm25 index built", extra={"chunks": len(chunks)})
        return self._bm25

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        course: str | None = None,
        semester: str | None = None,
        rerank: bool | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.cfg.top_k
        use_rerank = self.cfg.rerank_enabled if rerank is None else rerank
        started = time.perf_counter()

        query_vector = self.embedder.encode([query], is_query=True)[0]
        candidate_k = max(self.cfg.candidate_k, top_k) if use_rerank else top_k
        dense_hits = self.store.search(
            query_vector, top_k=candidate_k, course=course, semester=semester
        )

        if not use_rerank:
            hits = dense_hits[:top_k]
            for rank, hit in enumerate(hits, start=1):
                hit.rank = rank
            return RetrievalResult(
                hits=hits,
                mode="dense",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        hits = self._rrf_rerank(query, dense_hits, top_k, course, semester)
        return RetrievalResult(
            hits=hits,
            mode="hybrid-rrf",
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _rrf_rerank(
        self,
        query: str,
        dense_hits: list[SearchHit],
        top_k: int,
        course: str | None,
        semester: str | None,
    ) -> list[SearchHit]:
        k = self.cfg.rrf_k
        bm25_ranked = self.bm25_index().search(query, top_k=self.cfg.candidate_k)

        # Metadata filters must apply to the lexical arm too, otherwise the
        # fusion could reintroduce documents the caller excluded.
        if course or semester:
            allowed = {
                d.doc_id for d in self.store.list_documents(course=course, semester=semester)
            }
            allowed_chunks = {
                h.chunk_id for h in self.store.get_chunks_by_ids([c for c, _ in bm25_ranked])
                if h.doc_id in allowed
            }
            bm25_ranked = [(cid, s) for cid, s in bm25_ranked if cid in allowed_chunks]

        scores: dict[str, float] = {}
        for rank, hit in enumerate(dense_hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
        for rank, (chunk_id, _) in enumerate(bm25_ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

        ordered = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        chunk_ids = [cid for cid, _ in ordered]

        known = {h.chunk_id: h for h in dense_hits}
        missing = [cid for cid in chunk_ids if cid not in known]
        for hit in self.store.get_chunks_by_ids(missing):
            known[hit.chunk_id] = hit

        hits: list[SearchHit] = []
        for rank, (chunk_id, fused_score) in enumerate(ordered, start=1):
            hit = known.get(chunk_id)
            if hit is None:
                continue
            hit.score = float(fused_score)
            hit.rank = rank
            hits.append(hit)
        return hits
