"""PostgreSQL + pgvector store (the primary backend)."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import psycopg

from .._platform import preload_embedding_runtime
from .base import ChunkRecord, DocumentRecord, PageRecord, SearchHit

log = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    filename    TEXT NOT NULL,
    source_url  TEXT NOT NULL,
    course      TEXT NOT NULL,
    semester    TEXT NOT NULL,
    n_pages     INTEGER NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pages (
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (doc_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    embedding   vector(%(dim)s) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id  TEXT PRIMARY KEY,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id  BIGSERIAL PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_messages_session_idx
    ON chat_messages (session_id, message_id);
"""


def _vec_literal(vector: np.ndarray) -> str:
    """pgvector accepts a '[a,b,c]' text literal."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vector) + "]"


class PostgresStore:
    """Vector store backed by Postgres with the pgvector extension."""

    backend_name = "postgres+pgvector"

    def __init__(self, dsn: str) -> None:
        # Must happen before the first libpq connection; see campuscopilot._platform.
        preload_embedding_runtime()
        self._dsn = dsn
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._dim: int | None = None

    # ------------------------------------------------------------------ setup

    def init_schema(self, embedding_dim: int) -> None:
        self._dim = embedding_dim
        with self._conn.cursor() as cur:
            cur.execute(SCHEMA_SQL % {"dim": embedding_dim})
        log.info("postgres schema ready", extra={"dim": embedding_dim})

    def reset(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "DROP TABLE IF EXISTS chat_messages, chat_sessions, chunks, pages, documents CASCADE"
            )
        log.info("postgres store reset")

    def build_index(self) -> None:
        """Create the HNSW index for cosine distance after bulk load."""
        with self._conn.cursor() as cur:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                "ON chunks USING hnsw (embedding vector_cosine_ops) "
                "WITH (m = 16, ef_construction = 64)"
            )
            cur.execute("ANALYZE chunks")
        log.info("hnsw index built")

    # ------------------------------------------------------------------ write

    def add_document(self, doc: DocumentRecord) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents
                    (doc_id, title, filename, source_url, course, semester, n_pages, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    n_pages = EXCLUDED.n_pages,
                    metadata = EXCLUDED.metadata
                """,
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

    def add_pages(self, pages: list[PageRecord]) -> None:
        if not pages:
            return
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO pages (doc_id, page_number, text) VALUES (%s, %s, %s) "
                "ON CONFLICT (doc_id, page_number) DO UPDATE SET text = EXCLUDED.text",
                [(p.doc_id, p.page_number, p.text) for p in pages],
            )

    def add_chunks(self, chunks: list[ChunkRecord], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunk/embedding count mismatch")
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                c.text,
                c.page_start,
                c.page_end,
                c.token_count,
                _vec_literal(embeddings[i]),
            )
            for i, c in enumerate(chunks)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks
                    (chunk_id, doc_id, chunk_index, text, page_start, page_end,
                     token_count, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (chunk_id) DO NOTHING
                """,
                rows,
            )

    # ------------------------------------------------------------------- read

    def count_documents(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            return int(cur.fetchone()[0])

    def count_chunks(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks")
            return int(cur.fetchone()[0])

    def list_documents(
        self, course: str | None = None, semester: str | None = None
    ) -> list[DocumentRecord]:
        clauses, params = [], []
        if course:
            clauses.append("course = %s")
            params.append(course)
        if semester:
            clauses.append("semester = %s")
            params.append(semester)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT doc_id, title, filename, source_url, course, semester, n_pages, metadata "
                f"FROM documents {where} ORDER BY course, title",
                params,
            )
            return [
                DocumentRecord(
                    doc_id=r[0],
                    title=r[1],
                    filename=r[2],
                    source_url=r[3],
                    course=r[4],
                    semester=r[5],
                    n_pages=r[6],
                    metadata=r[7] or {},
                )
                for r in cur.fetchall()
            ]

    def get_page_text(self, doc_id: str, page_number: int) -> str | None:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT text FROM pages WHERE doc_id = %s AND page_number = %s",
                (doc_id, page_number),
            )
            row = cur.fetchone()
            return row[0] if row else None

    def iter_chunks(self) -> list[ChunkRecord]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_id, doc_id, chunk_index, text, page_start, page_end, token_count "
                "FROM chunks ORDER BY doc_id, chunk_index"
            )
            return [
                ChunkRecord(
                    chunk_id=r[0],
                    doc_id=r[1],
                    chunk_index=r[2],
                    text=r[3],
                    page_start=r[4],
                    page_end=r[5],
                    token_count=r[6],
                )
                for r in cur.fetchall()
            ]

    _HIT_SELECT = """
        SELECT c.chunk_id, c.doc_id, d.filename, d.title, d.course, d.semester,
               c.chunk_index, c.text, c.page_start, c.page_end,
               1 - (c.embedding <=> %(qv)s::vector) AS score
        FROM chunks c
        JOIN documents d ON d.doc_id = c.doc_id
    """

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        course: str | None = None,
        semester: str | None = None,
    ) -> list[SearchHit]:
        clauses, params = [], {"qv": _vec_literal(query_vector), "k": top_k}
        if course:
            clauses.append("d.course = %(course)s")
            params["course"] = course
        if semester:
            clauses.append("d.semester = %(semester)s")
            params["semester"] = semester
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        sql = (
            self._HIT_SELECT
            + where
            + " ORDER BY c.embedding <=> %(qv)s::vector LIMIT %(k)s"
        )
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._row_to_hit(r, i + 1) for i, r in enumerate(rows)]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[SearchHit]:
        if not chunk_ids:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.chunk_id, c.doc_id, d.filename, d.title, d.course, d.semester,
                       c.chunk_index, c.text, c.page_start, c.page_end, 0.0
                FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id = ANY(%s)
                """,
                (list(chunk_ids),),
            )
            rows = cur.fetchall()
        by_id = {r[0]: r for r in rows}
        return [
            self._row_to_hit(by_id[cid], i + 1)
            for i, cid in enumerate(chunk_ids)
            if cid in by_id
        ]

    @staticmethod
    def _row_to_hit(row: tuple, rank: int) -> SearchHit:
        return SearchHit(
            chunk_id=row[0],
            doc_id=row[1],
            filename=row[2],
            title=row[3],
            course=row[4],
            semester=row[5],
            chunk_index=row[6],
            text=row[7],
            page_start=row[8],
            page_end=row[9],
            score=float(row[10]),
            rank=rank,
        )

    # --------------------------------------------------------------- sessions

    def create_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (session_id, metadata) VALUES (%s, %s::jsonb) "
                "ON CONFLICT (session_id) DO NOTHING",
                (session_id, json.dumps(metadata or {})),
            )

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.create_session(session_id)
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_messages (session_id, role, content, metadata) "
                "VALUES (%s, %s, %s, %s::jsonb)",
                (session_id, role, content, json.dumps(metadata or {})),
            )

    def get_messages(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT role, content, metadata FROM chat_messages "
                "WHERE session_id = %s ORDER BY message_id DESC LIMIT %s",
                (session_id, limit),
            )
            rows = cur.fetchall()
        return [
            {"role": r[0], "content": r[1], "metadata": r[2] or {}} for r in reversed(rows)
        ]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
