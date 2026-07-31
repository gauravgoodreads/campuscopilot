"""SQLite + numpy store.

A dependency-light fallback implementing the same interface as the Postgres
backend. Vectors are kept as float32 blobs in SQLite and searched with an
exact brute-force cosine scan in numpy, so recall is exact (unlike an ANN
index) but latency grows linearly with corpus size.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .base import ChunkRecord, DocumentRecord, PageRecord, SearchHit

log = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    filename    TEXT NOT NULL,
    source_url  TEXT NOT NULL,
    course      TEXT NOT NULL,
    semester    TEXT NOT NULL,
    n_pages     INTEGER NOT NULL,
    metadata    TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pages (
    doc_id      TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (doc_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    embedding   BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id  TEXT PRIMARY KEY,
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS chat_messages_session_idx
    ON chat_messages (session_id, message_id);
"""


class SqliteStore:
    """Vector store backed by SQLite with exact numpy cosine search."""

    backend_name = "sqlite+numpy"

    def __init__(self, path: str) -> None:
        self._path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._dim: int | None = None
        # Cache of (chunk_ids, matrix) invalidated on write.
        self._cache: tuple[list[str], np.ndarray] | None = None

    # ------------------------------------------------------------------ setup

    def init_schema(self, embedding_dim: int) -> None:
        self._dim = embedding_dim
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def reset(self) -> None:
        for table in ("chat_messages", "chat_sessions", "chunks", "pages", "documents"):
            self._conn.execute(f"DROP TABLE IF EXISTS {table}")
        self._conn.commit()
        self._cache = None

    def build_index(self) -> None:
        """No ANN index: search is an exact scan. Warm the matrix cache."""
        self._load_matrix()

    # ------------------------------------------------------------------ write

    def add_document(self, doc: DocumentRecord) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO documents "
            "(doc_id, title, filename, source_url, course, semester, n_pages, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                doc.doc_id,
                doc.title,
                doc.filename,
                doc.source_url,
                doc.course,
                doc.semester,
                doc.n_pages,
                json.dumps(doc.metadata),
            ),
        )
        self._conn.commit()

    def add_pages(self, pages: list[PageRecord]) -> None:
        if not pages:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO pages (doc_id, page_number, text) VALUES (?, ?, ?)",
            [(p.doc_id, p.page_number, p.text) for p in pages],
        )
        self._conn.commit()

    def add_chunks(self, chunks: list[ChunkRecord], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunk/embedding count mismatch")
        self._dim = self._dim or int(embeddings.shape[1])
        self._conn.executemany(
            "INSERT OR IGNORE INTO chunks "
            "(chunk_id, doc_id, chunk_index, text, page_start, page_end, token_count, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.chunk_index,
                    c.text,
                    c.page_start,
                    c.page_end,
                    c.token_count,
                    np.asarray(embeddings[i], dtype=np.float32).tobytes(),
                )
                for i, c in enumerate(chunks)
            ],
        )
        self._conn.commit()
        self._cache = None

    # ------------------------------------------------------------------- read

    def count_documents(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM documents").fetchone()[0])

    def count_chunks(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def list_documents(
        self, course: str | None = None, semester: str | None = None
    ) -> list[DocumentRecord]:
        clauses, params = [], []
        if course:
            clauses.append("course = ?")
            params.append(course)
        if semester:
            clauses.append("semester = ?")
            params.append(semester)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM documents {where} ORDER BY course, title", params
        ).fetchall()
        return [
            DocumentRecord(
                doc_id=r["doc_id"],
                title=r["title"],
                filename=r["filename"],
                source_url=r["source_url"],
                course=r["course"],
                semester=r["semester"],
                n_pages=r["n_pages"],
                metadata=json.loads(r["metadata"]),
            )
            for r in rows
        ]

    def get_page_text(self, doc_id: str, page_number: int) -> str | None:
        row = self._conn.execute(
            "SELECT text FROM pages WHERE doc_id = ? AND page_number = ?",
            (doc_id, page_number),
        ).fetchone()
        return row["text"] if row else None

    def iter_chunks(self) -> list[ChunkRecord]:
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, chunk_index, text, page_start, page_end, token_count "
            "FROM chunks ORDER BY doc_id, chunk_index"
        ).fetchall()
        return [
            ChunkRecord(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                chunk_index=r["chunk_index"],
                text=r["text"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                token_count=r["token_count"],
            )
            for r in rows
        ]

    def _load_matrix(self) -> tuple[list[str], np.ndarray]:
        if self._cache is not None:
            return self._cache
        rows = self._conn.execute(
            "SELECT chunk_id, embedding FROM chunks ORDER BY rowid"
        ).fetchall()
        ids = [r["chunk_id"] for r in rows]
        if not ids:
            matrix = np.zeros((0, self._dim or 1), dtype=np.float32)
        else:
            matrix = np.vstack(
                [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
            )
        self._cache = (ids, matrix)
        return self._cache

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        course: str | None = None,
        semester: str | None = None,
    ) -> list[SearchHit]:
        ids, matrix = self._load_matrix()
        if not ids:
            return []

        allowed: set[str] | None = None
        if course or semester:
            clauses, params = [], []
            if course:
                clauses.append("d.course = ?")
                params.append(course)
            if semester:
                clauses.append("d.semester = ?")
                params.append(semester)
            rows = self._conn.execute(
                "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                f"WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()
            allowed = {r["chunk_id"] for r in rows}
            if not allowed:
                return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query)) or 1.0
        # Stored vectors are already L2-normalised, so a dot product is cosine.
        scores = matrix @ (query / norm)

        if allowed is not None:
            mask = np.array([cid in allowed for cid in ids])
            scores = np.where(mask, scores, -np.inf)

        k = min(top_k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        selected = [ids[i] for i in top_idx]
        hits = self.get_chunks_by_ids(selected)
        for hit, idx in zip(hits, top_idx):
            hit.score = float(scores[idx])
        return hits

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        rows = self._conn.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, d.filename, d.title, d.course, d.semester,
                   c.chunk_index, c.text, c.page_start, c.page_end
            FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_id IN ({placeholders})
            """,
            list(chunk_ids),
        ).fetchall()
        by_id = {r["chunk_id"]: r for r in rows}
        hits = []
        for rank, cid in enumerate(chunk_ids, start=1):
            r = by_id.get(cid)
            if r is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    filename=r["filename"],
                    title=r["title"],
                    course=r["course"],
                    semester=r["semester"],
                    chunk_index=r["chunk_index"],
                    text=r["text"],
                    page_start=r["page_start"],
                    page_end=r["page_end"],
                    score=0.0,
                    rank=rank,
                )
            )
        return hits

    # --------------------------------------------------------------- sessions

    def create_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO chat_sessions (session_id, metadata) VALUES (?, ?)",
            (session_id, json.dumps(metadata or {})),
        )
        self._conn.commit()

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.create_session(session_id)
        self._conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, metadata) VALUES (?, ?, ?, ?)",
            (session_id, role, content, json.dumps(metadata or {})),
        )
        self._conn.commit()

    def get_messages(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT role, content, metadata FROM chat_messages "
            "WHERE session_id = ? ORDER BY message_id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [
            {"role": r["role"], "content": r["content"], "metadata": json.loads(r["metadata"])}
            for r in reversed(rows)
        ]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
