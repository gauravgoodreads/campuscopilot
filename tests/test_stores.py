"""Both store backends must satisfy the same contract.

The Postgres tests are skipped automatically unless a pgvector instance is
reachable, so the suite still passes on a machine without Docker.
"""

from __future__ import annotations

import os
import uuid

import numpy as np
import pytest

from campuscopilot.store.base import ChunkRecord, DocumentRecord, PageRecord
from campuscopilot.store.sqlite import SqliteStore

# These tests DROP every table on teardown, so they must never point at the
# database the corpus is ingested into. A dedicated test database is used and
# created on demand; override with CC_TEST_PG_DSN.
DEFAULT_TEST_DSN = "postgresql://campus:campus@localhost:55432/campuscopilot_test"
PG_DSN = os.environ.get("CC_TEST_PG_DSN", DEFAULT_TEST_DSN)
ADMIN_DSN = os.environ.get(
    "CC_PG_ADMIN_DSN", "postgresql://campus:campus@localhost:55432/postgres"
)


def _ensure_test_database() -> bool:
    """Create the test database if it is missing. False if Postgres is down."""
    try:
        import psycopg
    except ImportError:
        return False

    db_name = PG_DSN.rsplit("/", 1)[-1]
    try:
        with psycopg.connect(ADMIN_DSN, connect_timeout=3, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
                if cur.fetchone() is None:
                    cur.execute(f'CREATE DATABASE "{db_name}"')
    except Exception:
        return False

    try:
        with psycopg.connect(PG_DSN, connect_timeout=3):
            return True
    except Exception:
        return False


def seed(store, dim: int = 4) -> None:
    store.init_schema(dim)
    store.add_document(
        DocumentRecord(
            doc_id="d1", title="Doc One", filename="doc_one.pdf",
            source_url="https://example.org/1", course="CS101", semester="Fall2024", n_pages=2,
        )
    )
    store.add_document(
        DocumentRecord(
            doc_id="d2", title="Doc Two", filename="doc_two.pdf",
            source_url="https://example.org/2", course="CS202", semester="Spring2025", n_pages=1,
        )
    )
    store.add_pages(
        [
            PageRecord("d1", 1, "page one of doc one"),
            PageRecord("d1", 2, "page two of doc one"),
            PageRecord("d2", 1, "page one of doc two"),
        ]
    )
    chunks = [
        ChunkRecord("c1", "d1", 0, "alpha chunk", 1, 1, 2),
        ChunkRecord("c2", "d1", 1, "beta chunk", 2, 2, 2),
        ChunkRecord("c3", "d2", 0, "gamma chunk", 1, 1, 2),
    ]
    vectors = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32
    )
    store.add_chunks(chunks, vectors)
    store.build_index()


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request, tmp_path):
    if request.param == "sqlite":
        store = SqliteStore(str(tmp_path / "contract.sqlite3"))
        seed(store)
        yield store
        store.close()
    else:
        if not _ensure_test_database():
            pytest.skip("pgvector Postgres not reachable")
        from campuscopilot.store.pg import PostgresStore

        store = PostgresStore(PG_DSN)
        store.reset()
        seed(store)
        yield store
        store.reset()
        store.close()


def test_counts(backend):
    assert backend.count_documents() == 2
    assert backend.count_chunks() == 3


def test_nearest_neighbour_is_the_matching_vector(backend):
    hits = backend.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert hits[0].chunk_id == "c1"
    assert hits[0].rank == 1
    # Cosine similarity with an identical unit vector is 1.
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


def test_results_are_ordered_by_descending_score(backend):
    hits = backend.search(np.array([0.9, 0.4, 0.1, 0.0], dtype=np.float32), top_k=3)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_course_filter_restricts_results(backend):
    hits = backend.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5, course="CS202"
    )
    assert {h.chunk_id for h in hits} == {"c3"}


def test_semester_filter_restricts_results(backend):
    hits = backend.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5, semester="Fall2024"
    )
    assert {h.chunk_id for h in hits} <= {"c1", "c2"}


def test_filter_with_no_matches_returns_empty(backend):
    hits = backend.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5, course="NOPE"
    )
    assert hits == []


def test_page_text_roundtrip(backend):
    assert backend.get_page_text("d1", 2) == "page two of doc one"
    assert backend.get_page_text("d1", 99) is None


def test_list_documents_and_filters(backend):
    assert len(backend.list_documents()) == 2
    assert [d.doc_id for d in backend.list_documents(course="CS101")] == ["d1"]


def test_get_chunks_by_ids_preserves_requested_order(backend):
    hits = backend.get_chunks_by_ids(["c3", "c1"])
    assert [h.chunk_id for h in hits] == ["c3", "c1"]


def test_iter_chunks_returns_everything(backend):
    assert {c.chunk_id for c in backend.iter_chunks()} == {"c1", "c2", "c3"}


def test_session_memory_roundtrip(backend):
    session_id = f"s-{uuid.uuid4().hex[:8]}"
    backend.create_session(session_id, {"origin": "test"})
    backend.append_message(session_id, "user", "first question")
    backend.append_message(session_id, "assistant", "first answer", {"abstained": False})

    messages = backend.get_messages(session_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "first question"
    assert messages[1]["metadata"]["abstained"] is False


def test_citation_rendering_for_single_and_multi_page(backend):
    hits = backend.get_chunks_by_ids(["c1"])
    assert hits[0].citation() == "[doc_one.pdf p.1]"

    hits[0].page_end = 3
    assert hits[0].citation() == "[doc_one.pdf p.1-3]"
