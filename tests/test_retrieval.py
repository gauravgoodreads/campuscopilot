"""Retrieval ranking, filtering and BM25/RRF fusion behaviour."""

from __future__ import annotations

import pytest

from campuscopilot.rag.bm25 import BM25Index, tokenize
from campuscopilot.rag.retriever import Retriever


@pytest.fixture
def retriever(store, embedder, config) -> Retriever:
    return Retriever(store, embedder, config)


def test_dense_retrieval_returns_ranked_hits(retriever):
    result = retriever.retrieve("self attention mechanisms", top_k=3, rerank=False)

    assert result.mode == "dense"
    assert 1 <= len(result.hits) <= 3
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.latency_ms >= 0


def test_hybrid_mode_is_reported_and_ranks_are_contiguous(retriever):
    result = retriever.retrieve("bm25 term frequency", top_k=3, rerank=True)

    assert result.mode == "hybrid-rrf"
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))


def test_top_k_is_respected(retriever):
    assert len(retriever.retrieve("attention", top_k=1, rerank=False).hits) == 1
    assert len(retriever.retrieve("attention", top_k=2, rerank=True).hits) <= 2


def test_course_filter_applies_to_dense_and_hybrid(retriever):
    for rerank in (False, True):
        hits = retriever.retrieve(
            "retrieval function", top_k=5, course="CS6890-Information-Retrieval", rerank=rerank
        ).hits
        assert hits, "expected at least one hit inside the filtered course"
        assert all(h.course == "CS6890-Information-Retrieval" for h in hits)


def test_semester_filter_applies(retriever):
    hits = retriever.retrieve("attention", top_k=5, semester="Fall2024", rerank=True).hits
    assert all(h.semester == "Fall2024" for h in hits)


def test_lexical_arm_surfaces_an_exact_term_match(retriever):
    """BM25 fusion should retrieve a rare exact term the fake embedder blurs."""
    hits = retriever.retrieve("Okapi BM25 saturation", top_k=5, rerank=True).hits
    assert any("okapi" in h.text.lower() for h in hits)


def test_citation_format_on_hits(retriever):
    hit = retriever.retrieve("transformer architecture", top_k=1, rerank=False).hits[0]
    citation = hit.citation()
    assert citation.startswith("[") and citation.endswith("]")
    assert ".pdf p." in citation


# --- BM25 unit behaviour ---------------------------------------------------


def test_bm25_ranks_the_matching_document_first():
    index = BM25Index(
        ["a", "b", "c"],
        [
            "gradient descent optimises the loss function",
            "convolutional networks process images",
            "recurrent networks process sequences over time",
        ],
    )
    ranked = index.search("gradient descent loss", top_k=3)
    assert ranked[0][0] == "a"
    assert ranked[0][1] > 0


def test_bm25_returns_nothing_for_unseen_terms():
    index = BM25Index(["a"], ["gradient descent optimises the loss"])
    assert index.search("photosynthesis chlorophyll", top_k=3) == []


def test_bm25_scores_are_descending():
    index = BM25Index(
        ["a", "b", "c"],
        [
            "neural network training",
            "neural network training with dropout regularisation",
            "unrelated cooking recipe",
        ],
    )
    scores = [s for _, s in index.search("neural network training", top_k=3)]
    assert scores == sorted(scores, reverse=True)


def test_bm25_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError):
        BM25Index(["a", "b"], ["only one text"])


def test_tokenizer_drops_stopwords_and_punctuation():
    tokens = tokenize("The quick, brown fox is NOT a dog!")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "quick" in tokens and "brown" in tokens and "fox" in tokens
