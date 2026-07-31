"""Okapi BM25 over the chunk corpus (pure numpy, no extra dependency)."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stoplist. Keeps BM25 focused on content words without pulling
# in a heavyweight NLP dependency.
_STOPWORDS = frozenset(
    """a an the and or but if while of to in on at by for with from as is are was were
    be been being this that these those it its we our you your they their he she his her
    not no do does did can could should would may might will shall than then there here
    what which who whom how when where why all any both each few more most other some such
    only own same so too very s t just don now""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25Index:
    """Classic BM25 with k1=1.5, b=0.75."""

    def __init__(self, chunk_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        if len(chunk_ids) != len(texts):
            raise ValueError("chunk_ids and texts must be the same length")
        self.chunk_ids = chunk_ids
        self.k1 = k1
        self.b = b

        self._docs: list[Counter] = [Counter(tokenize(t)) for t in texts]
        self._lengths = np.array([sum(d.values()) for d in self._docs], dtype=np.float32)
        self._avg_len = float(self._lengths.mean()) if len(self._lengths) else 0.0

        # term -> list of (doc_index, term_frequency)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for idx, doc in enumerate(self._docs):
            for term, freq in doc.items():
                self._postings.setdefault(term, []).append((idx, freq))

        n_docs = len(self._docs)
        self._idf = {
            term: math.log(1.0 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        """Return [(chunk_id, score), ...] sorted by descending BM25 score."""
        if not self._docs:
            return []
        scores = np.zeros(len(self._docs), dtype=np.float32)
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx, freq in postings:
                denom = freq + self.k1 * (
                    1 - self.b + self.b * self._lengths[doc_idx] / (self._avg_len or 1.0)
                )
                scores[doc_idx] += idf * (freq * (self.k1 + 1)) / denom

        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.chunk_ids[i], float(scores[i])) for i in top_idx if scores[i] > 0]
