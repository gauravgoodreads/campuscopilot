"""Chunking and page-mapping behaviour."""

from __future__ import annotations

import pytest

from campuscopilot.ingest.chunker import chunk_pages
from campuscopilot.ingest.pdf import Page, normalise_text


def make_pages(words_per_page: list[int]) -> list[Page]:
    """Pages whose tokens encode their own page number, e.g. 'p1w0'."""
    return [
        Page(page_number=i + 1, text=" ".join(f"p{i + 1}w{j}" for j in range(count)))
        for i, count in enumerate(words_per_page)
    ]


def test_chunks_cover_all_tokens_with_expected_overlap():
    pages = make_pages([100, 100])
    chunks = chunk_pages(pages, chunk_tokens=50, overlap=10, min_chunk_tokens=1)

    assert chunks, "expected at least one chunk"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    first, second = chunks[0], chunks[1]
    first_tokens = first.text.split()
    second_tokens = second.text.split()
    assert len(first_tokens) == 50
    # A step of 40 means the last 10 tokens of chunk 0 open chunk 1.
    assert first_tokens[40:] == second_tokens[:10]


def test_page_range_is_recorded_across_a_page_break():
    pages = make_pages([30, 30])
    chunks = chunk_pages(pages, chunk_tokens=40, overlap=0, min_chunk_tokens=1)

    straddling = [c for c in chunks if c.page_start != c.page_end]
    assert straddling, "a 40-token window over two 30-token pages must straddle"
    assert straddling[0].page_start == 1
    assert straddling[0].page_end == 2


def test_page_numbers_are_one_based_and_accurate():
    pages = make_pages([20, 20, 20])
    chunks = chunk_pages(pages, chunk_tokens=20, overlap=0, min_chunk_tokens=1)

    for chunk in chunks:
        pages_in_text = {int(t.split("w")[0][1:]) for t in chunk.text.split()}
        assert chunk.page_start == min(pages_in_text)
        assert chunk.page_end == max(pages_in_text)


def test_token_count_matches_text():
    pages = make_pages([75])
    chunks = chunk_pages(pages, chunk_tokens=30, overlap=5, min_chunk_tokens=1)
    for chunk in chunks:
        assert chunk.token_count == len(chunk.text.split())


def test_short_trailing_fragment_is_dropped():
    pages = make_pages([52])
    chunks = chunk_pages(pages, chunk_tokens=50, overlap=0, min_chunk_tokens=10)
    # The 2-token tail is below the minimum, so only the full window survives.
    assert len(chunks) == 1
    assert chunks[0].token_count == 50


def test_single_short_document_still_yields_one_chunk():
    pages = make_pages([5])
    chunks = chunk_pages(pages, chunk_tokens=50, overlap=0, min_chunk_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].token_count == 5


def test_empty_document_yields_no_chunks():
    assert chunk_pages([Page(1, "")], chunk_tokens=10, overlap=2) == []


@pytest.mark.parametrize("chunk_tokens,overlap", [(10, 10), (10, 20), (0, 0)])
def test_invalid_window_configuration_raises(chunk_tokens, overlap):
    with pytest.raises(ValueError):
        chunk_pages(make_pages([50]), chunk_tokens=chunk_tokens, overlap=overlap)


def test_normalise_text_forces_ascii_and_repairs_hyphenation():
    raw = "represen-\ntation \ufb01ne \u2014 dash \u201cquoted\u201d\x00nul"
    cleaned = normalise_text(raw)

    assert cleaned.isascii()
    assert "\x00" not in cleaned
    assert "representation" in cleaned
    assert "fine" in cleaned
    assert '"quoted"' in cleaned
