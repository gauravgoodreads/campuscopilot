"""Storage interface shared by the Postgres/pgvector and SQLite backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    filename: str
    source_url: str
    course: str
    semester: str
    n_pages: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PageRecord:
    doc_id: str
    page_number: int
    text: str


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    token_count: int


@dataclass
class SearchHit:
    """One retrieved chunk plus the joined document metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    title: str
    course: str
    semester: str
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    score: float
    rank: int = 0

    def citation(self) -> str:
        """Render the canonical citation token, e.g. [paper.pdf p.4]."""
        if self.page_start == self.page_end:
            return f"[{self.filename} p.{self.page_start}]"
        return f"[{self.filename} p.{self.page_start}-{self.page_end}]"


class Store(Protocol):
    """Every backend implements exactly this surface."""

    backend_name: str

    def init_schema(self, embedding_dim: int) -> None: ...

    def reset(self) -> None: ...

    def add_document(self, doc: DocumentRecord) -> None: ...

    def add_pages(self, pages: list[PageRecord]) -> None: ...

    def add_chunks(self, chunks: list[ChunkRecord], embeddings: np.ndarray) -> None: ...

    def build_index(self) -> None: ...

    def count_documents(self) -> int: ...

    def count_chunks(self) -> int: ...

    def list_documents(
        self, course: str | None = None, semester: str | None = None
    ) -> list[DocumentRecord]: ...

    def get_page_text(self, doc_id: str, page_number: int) -> str | None: ...

    def iter_chunks(self) -> list[ChunkRecord]: ...

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        course: str | None = None,
        semester: str | None = None,
    ) -> list[SearchHit]: ...

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]: ...

    # --- conversation memory ---
    def create_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None: ...

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    def get_messages(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...
