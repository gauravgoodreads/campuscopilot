"""Parsing and programmatic verification of page-level citations.

Citation format: [filename.pdf p.4] or [filename.pdf p.4-5].

Verification is deliberately programmatic rather than LLM-judged: a citation
counts as supported only when the cited page really exists in the store AND
its text lexically overlaps the sentence that carries the citation. This can
be recomputed by anyone from the repo without spending API credits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..store.base import Store
from .bm25 import tokenize

CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-.]+\.pdf)\s+p\.\s*(\d+)(?:\s*-\s*(\d+))?\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Citation:
    filename: str
    page_start: int
    page_end: int
    raw: str

    def pages(self) -> list[int]:
        return list(range(self.page_start, self.page_end + 1))


def parse_citations(text: str) -> list[Citation]:
    """Extract every citation token from an answer, in order of appearance."""
    citations: list[Citation] = []
    for match in CITATION_RE.finditer(text):
        start = int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        if end < start:
            start, end = end, start
        citations.append(
            Citation(filename=match.group(1), page_start=start, page_end=end, raw=match.group(0))
        )
    return citations


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def _overlap_ratio(claim: str, evidence: str) -> float:
    """Fraction of the claim's content tokens that appear in the evidence."""
    claim_tokens = set(tokenize(claim))
    if not claim_tokens:
        return 0.0
    evidence_tokens = set(tokenize(evidence))
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


@dataclass
class CitationCheck:
    citation: Citation
    resolved: bool          # the cited file and page exist in the corpus
    supported: bool         # the cited page lexically supports the claim
    overlap: float
    sentence: str


def verify_citations(
    answer: str,
    store: Store,
    filename_to_doc: dict[str, str],
    support_threshold: float = 0.35,
) -> list[CitationCheck]:
    """Check every citation in an answer against the real page text.

    Args:
        answer: the generated answer text.
        store: store used to fetch page text.
        filename_to_doc: maps corpus filename -> doc_id.
        support_threshold: minimum content-token overlap between the citing
            sentence and the cited page for the citation to count as supported.
    """
    checks: list[CitationCheck] = []
    for sentence in split_sentences(answer):
        for citation in parse_citations(sentence):
            doc_id = filename_to_doc.get(citation.filename)
            if doc_id is None:
                checks.append(
                    CitationCheck(citation, resolved=False, supported=False, overlap=0.0,
                                  sentence=sentence)
                )
                continue

            # Strip citation tokens so filenames do not inflate the overlap.
            claim = CITATION_RE.sub(" ", sentence)
            best_overlap = 0.0
            resolved = False
            for page in citation.pages():
                page_text = store.get_page_text(doc_id, page)
                if page_text is None:
                    continue
                resolved = True
                best_overlap = max(best_overlap, _overlap_ratio(claim, page_text))

            checks.append(
                CitationCheck(
                    citation=citation,
                    resolved=resolved,
                    supported=resolved and best_overlap >= support_threshold,
                    overlap=best_overlap,
                    sentence=sentence,
                )
            )
    return checks


def unsupported_claim_sentences(
    answer: str,
    store: Store,
    filename_to_doc: dict[str, str],
    support_threshold: float = 0.35,
) -> tuple[int, int, list[str]]:
    """Count substantive sentences that lack verified support.

    A sentence is unsupported when it carries no citation at all, or when none
    of its citations resolve to a page whose text backs it up.

    Returns (n_unsupported, n_substantive, unsupported_sentences).
    """
    unsupported: list[str] = []
    substantive = 0

    for sentence in split_sentences(answer):
        stripped = CITATION_RE.sub(" ", sentence)
        # Ignore very short connective sentences; they carry no factual claim.
        if len(tokenize(stripped)) < 4:
            continue
        substantive += 1

        citations = parse_citations(sentence)
        if not citations:
            unsupported.append(sentence)
            continue

        checks = verify_citations(sentence, store, filename_to_doc, support_threshold)
        if not any(c.supported for c in checks):
            unsupported.append(sentence)

    return len(unsupported), substantive, unsupported
