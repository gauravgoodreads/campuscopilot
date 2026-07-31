"""Shared fixtures. No test in this suite touches the network."""

from __future__ import annotations

import numpy as np
import pytest

from campuscopilot.config import Config
from campuscopilot.store.base import ChunkRecord, DocumentRecord, PageRecord
from campuscopilot.store.sqlite import SqliteStore


class FakeEmbedder:
    """Deterministic hash-based embedder: no model download, no network.

    Vectors are built from token hashes so that texts sharing vocabulary end up
    with genuinely similar vectors, which is enough to exercise ranking logic.
    """

    name = "fake-hash-embedder"
    dim = 32

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                vectors[row, hash(token) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)


DOCS = [
    {
        "doc_id": "attention",
        "filename": "Attention_Is_All_You_Need.pdf",
        "title": "Attention Is All You Need",
        "course": "CS6741-Neural-Language-Models",
        "semester": "Fall2024",
        "pages": {
            1: "The dominant sequence transduction models are based on recurrent networks.",
            2: "We propose the Transformer, a model architecture relying entirely on "
               "self attention mechanisms to draw global dependencies between input and output.",
            3: "Multi head attention allows the model to jointly attend to information "
               "from different representation subspaces at different positions.",
        },
    },
    {
        "doc_id": "bm25paper",
        "filename": "Probabilistic_Relevance_Framework.pdf",
        "title": "The Probabilistic Relevance Framework",
        "course": "CS6890-Information-Retrieval",
        "semester": "Fall2024",
        "pages": {
            1: "Okapi BM25 is a bag of words retrieval function that ranks documents "
               "by term frequency and inverse document frequency saturation.",
            2: "Document length normalisation prevents long documents from dominating "
               "the ranking produced by the scoring function.",
        },
    },
]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def config(tmp_path) -> Config:
    cfg = Config()
    cfg.store_backend = "sqlite"
    cfg.sqlite_path = str(tmp_path / "test.sqlite3")
    cfg.top_k = 5
    cfg.candidate_k = 20
    cfg.rerank_enabled = True
    cfg.abstain_threshold = 0.35
    cfg.grounding_enforced = True
    return cfg


@pytest.fixture
def store(config, embedder) -> SqliteStore:
    """A small SQLite store populated with two fake documents."""
    store = SqliteStore(config.sqlite_path)
    store.init_schema(embedder.dim)

    for doc in DOCS:
        store.add_document(
            DocumentRecord(
                doc_id=doc["doc_id"],
                title=doc["title"],
                filename=doc["filename"],
                source_url=f"https://example.org/{doc['doc_id']}",
                course=doc["course"],
                semester=doc["semester"],
                n_pages=len(doc["pages"]),
            )
        )
        store.add_pages(
            [
                PageRecord(doc_id=doc["doc_id"], page_number=page, text=text)
                for page, text in doc["pages"].items()
            ]
        )
        chunks = [
            ChunkRecord(
                chunk_id=f"{doc['doc_id']}-{page}",
                doc_id=doc["doc_id"],
                chunk_index=index,
                text=text,
                page_start=page,
                page_end=page,
                token_count=len(text.split()),
            )
            for index, (page, text) in enumerate(doc["pages"].items())
        ]
        store.add_chunks(chunks, embedder.encode([c.text for c in chunks]))

    store.build_index()
    yield store
    store.close()


@pytest.fixture
def filename_to_doc() -> dict[str, str]:
    return {doc["filename"]: doc["doc_id"] for doc in DOCS}
