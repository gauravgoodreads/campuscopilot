"""Citation parsing and programmatic verification against real page text."""

from __future__ import annotations

from campuscopilot.rag.citations import (
    parse_citations,
    split_sentences,
    unsupported_claim_sentences,
    verify_citations,
)


def test_parses_single_page_citation():
    citations = parse_citations("Self attention is used [Attention_Is_All_You_Need.pdf p.2].")
    assert len(citations) == 1
    assert citations[0].filename == "Attention_Is_All_You_Need.pdf"
    assert citations[0].page_start == 2
    assert citations[0].page_end == 2


def test_parses_page_range_citation():
    citations = parse_citations("Claim [Doc_One.pdf p.4-6].")
    assert citations[0].page_start == 4
    assert citations[0].page_end == 6
    assert citations[0].pages() == [4, 5, 6]


def test_parses_multiple_citations_in_order():
    text = "First [A_Doc.pdf p.1]. Second [B_Doc.pdf p.9]."
    assert [c.filename for c in parse_citations(text)] == ["A_Doc.pdf", "B_Doc.pdf"]


def test_ignores_non_citation_brackets():
    assert parse_citations("See [12] and [Figure 3] and [notafile p.1].") == []


def test_reversed_page_range_is_normalised():
    citation = parse_citations("Claim [Doc.pdf p.7-3].")[0]
    assert (citation.page_start, citation.page_end) == (3, 7)


def test_sentence_splitting():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_verify_accepts_a_citation_backed_by_the_real_page(store, filename_to_doc):
    answer = (
        "The Transformer relies entirely on self attention mechanisms to draw "
        "global dependencies between input and output "
        "[Attention_Is_All_You_Need.pdf p.2]."
    )
    checks = verify_citations(answer, store, filename_to_doc)

    assert len(checks) == 1
    assert checks[0].resolved is True
    assert checks[0].supported is True
    assert checks[0].overlap > 0.35


def test_verify_rejects_a_citation_to_the_wrong_page(store, filename_to_doc):
    # Page 1 is about recurrent networks, not multi head attention.
    answer = (
        "Multi head attention jointly attends to information from different "
        "representation subspaces at different positions "
        "[Attention_Is_All_You_Need.pdf p.1]."
    )
    checks = verify_citations(answer, store, filename_to_doc)

    assert checks[0].resolved is True
    assert checks[0].supported is False


def test_verify_marks_unknown_file_as_unresolved(store, filename_to_doc):
    checks = verify_citations("A claim [Made_Up_Paper.pdf p.3].", store, filename_to_doc)
    assert checks[0].resolved is False
    assert checks[0].supported is False


def test_verify_marks_missing_page_as_unresolved(store, filename_to_doc):
    checks = verify_citations(
        "A claim [Attention_Is_All_You_Need.pdf p.99].", store, filename_to_doc
    )
    assert checks[0].resolved is False


def test_uncited_sentence_counts_as_unsupported(store, filename_to_doc):
    answer = "The Transformer was trained on eight GPUs for twelve hours in total."
    n_unsupported, n_substantive, sentences = unsupported_claim_sentences(
        answer, store, filename_to_doc
    )
    assert n_substantive == 1
    assert n_unsupported == 1
    assert sentences == [answer]


def test_supported_sentence_is_not_counted_as_unsupported(store, filename_to_doc):
    answer = (
        "Okapi BM25 ranks documents by term frequency and inverse document "
        "frequency saturation [Probabilistic_Relevance_Framework.pdf p.1]."
    )
    n_unsupported, n_substantive, _ = unsupported_claim_sentences(
        answer, store, filename_to_doc
    )
    assert n_substantive == 1
    assert n_unsupported == 0


def test_mixed_answer_counts_only_the_bad_sentence(store, filename_to_doc):
    answer = (
        "Okapi BM25 ranks documents by term frequency and inverse document frequency "
        "saturation [Probabilistic_Relevance_Framework.pdf p.1]. "
        "It was also proven optimal for every possible ranking task ever devised."
    )
    n_unsupported, n_substantive, sentences = unsupported_claim_sentences(
        answer, store, filename_to_doc
    )
    assert n_substantive == 2
    assert n_unsupported == 1
    assert "proven optimal" in sentences[0]


def test_short_connective_sentences_are_not_counted(store, filename_to_doc):
    _, n_substantive, _ = unsupported_claim_sentences("Yes. No.", store, filename_to_doc)
    assert n_substantive == 0
