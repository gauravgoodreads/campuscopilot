"""Embedding backends.

Primary backend is the sentence-transformers bi-encoder all-MiniLM-L6-v2 (384
dimensions, L2-normalised). A TF-IDF + TruncatedSVD backend exists as a
genuinely different fallback; it is a sparse-lexical projection, NOT a
transformer, and the README labels it as such wherever it is used.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    """Common interface for all embedding backends."""

    name: str
    dim: int

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised row vectors."""
        ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Real transformer bi-encoder via sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size
        self.name = model_name
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.max_seq_length = int(getattr(self._model, "max_seq_length", 256))

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class TfidfSvdEmbedder:
    """Fallback: TF-IDF followed by TruncatedSVD (latent semantic indexing).

    This is a sparse lexical method with a dense projection. It is not a neural
    sentence embedding and must never be described as one.
    """

    def __init__(self, dim: int = 384) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.name = f"tfidf-svd-{dim}"
        self.dim = dim
        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", max_features=200_000, ngram_range=(1, 2)
        )
        self._svd = TruncatedSVD(n_components=dim, random_state=0)
        self._fitted = False

    def fit(self, corpus: list[str]) -> None:
        matrix = self._vectorizer.fit_transform(corpus)
        n_components = min(self.dim, min(matrix.shape) - 1)
        if n_components != self.dim:
            from sklearn.decomposition import TruncatedSVD

            self._svd = TruncatedSVD(n_components=n_components, random_state=0)
            self.dim = n_components
        self._svd.fit(matrix)
        self._fitted = True

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdEmbedder.fit() must be called before encode()")
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = self._vectorizer.transform(texts)
        return _l2_normalise(self._svd.transform(matrix))


def build_embedder(backend: str, model_name: str, batch_size: int = 64) -> Embedder:
    """Construct the configured embedder.

    Falls back to TF-IDF + SVD only if sentence-transformers genuinely cannot
    be loaded, and logs loudly when that happens.
    """
    if backend == "sentence-transformers":
        try:
            embedder = SentenceTransformerEmbedder(model_name, batch_size=batch_size)
            log.info(
                "loaded transformer embedder",
                extra={"model": embedder.name, "dim": embedder.dim},
            )
            return embedder
        except Exception as exc:
            log.error(
                "sentence-transformers unavailable, falling back to TF-IDF+SVD "
                "(this is NOT a transformer embedding)",
                extra={"error": str(exc)},
            )
            return TfidfSvdEmbedder()
    if backend == "tfidf-svd":
        return TfidfSvdEmbedder()
    raise ValueError(f"unknown embedding backend: {backend}")
