"""Evidence-strength scoring used to drive the abstain path.

The score is computed from the retrieved evidence itself, not from anything the
LLM says about its own certainty, so it stays meaningful even when generation
is unavailable. It combines two signals:

  dense  : cosine similarity between the query and the retrieved chunk text,
           recomputed with the embedder so it is comparable across retrieval
           modes (RRF fusion scores are ranks, not similarities).
  lexical: content-token overlap between the query and the chunk.

The blend weight is fixed; the decision threshold is calibrated from data by
campuscopilot/eval/calibrate.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..embed.embedder import Embedder
from ..store.base import SearchHit
from .bm25 import tokenize

DENSE_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3
TOP_N_FOR_SCORE = 3


@dataclass
class ConfidenceReport:
    score: float
    top_dense: float
    mean_dense: float
    lexical: float
    n_evidence: int

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "top_dense": round(self.top_dense, 4),
            "mean_dense": round(self.mean_dense, 4),
            "lexical": round(self.lexical, 4),
            "n_evidence": self.n_evidence,
        }


def _lexical_overlap(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    return len(query_tokens & set(tokenize(text))) / len(query_tokens)


def score_confidence(
    query: str, hits: list[SearchHit], embedder: Embedder
) -> ConfidenceReport:
    """Score how well the retrieved evidence actually supports the query."""
    if not hits:
        return ConfidenceReport(0.0, 0.0, 0.0, 0.0, 0)

    considered = hits[:TOP_N_FOR_SCORE]
    vectors = embedder.encode([query] + [h.text for h in considered], is_query=False)
    query_vec, chunk_vecs = vectors[0], vectors[1:]
    # Embedders return L2-normalised rows, so dot product is cosine similarity.
    cosines = np.clip(chunk_vecs @ query_vec, 0.0, 1.0)

    top_dense = float(cosines.max())
    mean_dense = float(cosines.mean())
    lexical = max(_lexical_overlap(query, h.text) for h in considered)

    score = DENSE_WEIGHT * top_dense + LEXICAL_WEIGHT * lexical
    return ConfidenceReport(
        score=float(np.clip(score, 0.0, 1.0)),
        top_dense=top_dense,
        mean_dense=mean_dense,
        lexical=float(lexical),
        n_evidence=len(considered),
    )
