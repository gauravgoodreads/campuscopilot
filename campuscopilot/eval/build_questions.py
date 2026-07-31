"""Build the ground-truth evaluation question set.

Method (stated plainly here because it determines how the numbers should be read):

  1. Sample chunks stratified across the five synthetic courses, keeping only
     prose-like chunks (reference lists, formula soup and boilerplate are
     filtered out heuristically).
  2. Ask the LLM to write one question answerable ONLY from that chunk, and to
     return the short answer span it relied on. The sampled chunk and its page
     become the gold label.
  3. Apply degeneracy filters (see FILTERS below) and drop anything that fails.
  4. Separately generate an out-of-scope set from domains the corpus provably
     does not cover, used only to measure abstention.

This makes the question set LLM-generated and therefore biased towards the
phrasing of the source chunk. The filters reduce but do not eliminate that
bias. The README states this limitation explicitly.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..llm.client import LLMClient, LLMUnavailable
from ..rag.bm25 import tokenize
from ..store.base import Store

log = logging.getLogger(__name__)

# --- degeneracy filter parameters -------------------------------------------
MIN_QUESTION_TOKENS = 6
MAX_QUESTION_TOKENS = 60
MAX_SHARED_NGRAM = 8      # longest verbatim word n-gram shared with the gold chunk
MAX_TITLE_NGRAM = 4       # longest word n-gram shared with the document title
ANSWER_LEAK_NGRAM = 6     # verbatim n-gram of the answer appearing in the question

DEICTIC_PATTERNS = [
    r"\bthis (paper|passage|text|chunk|document|study|work|section|article|excerpt)\b",
    r"\bthe (passage|excerpt|above|chunk|following|text below)\b",
    r"\baccording to the (text|passage|document|excerpt)\b",
    r"\bin the (figure|table|equation) (above|below)\b",
    r"\bthe authors of this\b",
]

# Chunks that look like bibliographies or maths dumps make bad questions.
_REFERENCE_HINTS = ("references", "bibliography", "arxiv preprint", "in proceedings of")

OUT_OF_SCOPE_DOMAINS = [
    "medieval European agricultural history",
    "clinical management of type 2 diabetes",
    "rules and scoring of competitive cricket",
    "French wine appellation law",
    "structural engineering of suspension bridges",
    "Baroque music composition technique",
    "corporate tax filing requirements in Canada",
    "marine biology of coral reef fish",
]

QUESTION_PROMPT = """You are building an exam question bank from a passage of a machine learning paper.

Passage (from {filename}, page {page}):
\"\"\"
{chunk}
\"\"\"

Write ONE specific, self-contained question that:
- can be answered ONLY by someone who has read THIS passage;
- does NOT use phrases like "this paper", "the passage", "the text", "this study";
- names the concepts explicitly so it makes sense on its own;
- does not quote a long verbatim phrase from the passage;
- has a short, factual answer.

Return strict JSON only:
{{"question": "...", "answer": "..."}}"""

OUT_OF_SCOPE_PROMPT = """Write {n} specific factual questions about {domain}.

These must be ordinary domain questions with nothing to do with machine
learning, neural networks, information retrieval or computer science.

Return strict JSON only: {{"questions": ["...", "..."]}}"""


@dataclass
class GoldQuestion:
    question_id: str
    question: str
    reference_answer: str
    gold_chunk_id: str
    gold_doc_id: str
    gold_filename: str
    gold_page_start: int
    gold_page_end: int
    course: str
    semester: str
    in_scope: bool = True


_WORD_RE = re.compile(r"[a-z0-9]+")


def _raw_words(text: str) -> list[str]:
    """Lowercased words with stopwords KEPT.

    Leakage checks must operate on verbatim word sequences. Stripping
    stopwords first would make a title like "Attention Is All You Need"
    collapse to two tokens and slip past the title filter.
    """
    return _WORD_RE.findall(text.lower())


def _word_ngrams(text: str, n: int) -> set[str]:
    words = _raw_words(text)
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _shares_ngram(a: str, b: str, n: int) -> bool:
    if n <= 0:
        return False
    return bool(_word_ngrams(a, n) & _word_ngrams(b, n))


def is_prose_chunk(text: str, min_tokens: int = 90) -> bool:
    """Cheap heuristic keeping chunks that read like explanatory prose."""
    words = text.split()
    if len(words) < min_tokens:
        return False
    lower = text.lower()
    if any(hint in lower[:200] for hint in _REFERENCE_HINTS):
        return False

    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.65:
        return False
    digits = sum(c.isdigit() for c in text)
    if digits / max(len(text), 1) > 0.12:
        return False
    # Bibliographies are dense in bracketed numeric citations.
    if len(re.findall(r"\[\d+\]", text)) > 4:
        return False
    return text.count(".") >= 2


def filter_reasons(
    question: str, answer: str, chunk_text: str, doc_title: str
) -> list[str]:
    """Return the list of degeneracy filters this candidate trips (empty = keep)."""
    reasons: list[str] = []
    n_tokens = len(tokenize(question))

    if n_tokens < MIN_QUESTION_TOKENS:
        reasons.append("too_short")
    if n_tokens > MAX_QUESTION_TOKENS:
        reasons.append("too_long")
    if "?" not in question:
        reasons.append("not_a_question")

    lower = question.lower()
    if any(re.search(p, lower) for p in DEICTIC_PATTERNS):
        reasons.append("deictic_reference")

    # Verbatim copying from the gold chunk would make retrieval trivially easy.
    if _shares_ngram(question, chunk_text, MAX_SHARED_NGRAM):
        reasons.append("verbatim_chunk_ngram")
    # Matching the title turns retrieval into title lookup.
    if doc_title and _shares_ngram(question, doc_title, MAX_TITLE_NGRAM):
        reasons.append("title_leakage")
    # The question must not already contain its own answer.
    if answer and _shares_ngram(question, answer, ANSWER_LEAK_NGRAM):
        reasons.append("answer_leakage")

    return reasons


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a model response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def build_question_set(
    store: Store,
    llm: LLMClient,
    target_in_scope: int = 110,
    target_out_of_scope: int = 30,
    seed: int = 20240601,
    sleep_s: float = 0.6,
    max_attempts_multiplier: float = 2.5,
) -> tuple[list[GoldQuestion], dict[str, Any]]:
    """Generate and filter the ground-truth set. Returns (questions, stats)."""
    rng = random.Random(seed)
    docs = {d.doc_id: d for d in store.list_documents()}
    chunks = [c for c in store.iter_chunks() if is_prose_chunk(c.text)]
    log.info("candidate chunks after prose filter", extra={"n": len(chunks)})

    # Stratify by course, and never reuse a document too often.
    by_course: dict[str, list] = {}
    for chunk in chunks:
        doc = docs.get(chunk.doc_id)
        if doc:
            by_course.setdefault(doc.course, []).append(chunk)
    for course_chunks in by_course.values():
        rng.shuffle(course_chunks)

    ordered: list = []
    cursors = {course: 0 for course in by_course}
    while len(ordered) < len(chunks):
        progressed = False
        for course in sorted(by_course):
            idx = cursors[course]
            if idx < len(by_course[course]):
                ordered.append(by_course[course][idx])
                cursors[course] = idx + 1
                progressed = True
        if not progressed:
            break

    questions: list[GoldQuestion] = []
    rejected: dict[str, int] = {}
    seen_questions: set[str] = set()
    per_doc_count: dict[str, int] = {}
    attempts = 0
    max_attempts = int(target_in_scope * max_attempts_multiplier)
    generation_errors = 0

    for chunk in ordered:
        if len(questions) >= target_in_scope or attempts >= max_attempts:
            break
        doc = docs.get(chunk.doc_id)
        if doc is None:
            continue
        # Cap per document so the set is not dominated by a few long papers.
        if per_doc_count.get(chunk.doc_id, 0) >= 3:
            continue

        attempts += 1
        prompt = QUESTION_PROMPT.format(
            filename=doc.filename,
            page=chunk.page_start,
            chunk=chunk.text[:4000],
        )
        try:
            response = llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
        except LLMUnavailable as exc:
            generation_errors += 1
            log.error("question generation failed", extra={"error": str(exc)})
            if generation_errors > 10:
                raise
            continue

        time.sleep(sleep_s)
        parsed = _parse_json_object(response.content)
        if not parsed or not parsed.get("question"):
            rejected["unparseable"] = rejected.get("unparseable", 0) + 1
            continue

        question_text = " ".join(str(parsed["question"]).split())
        answer_text = " ".join(str(parsed.get("answer", "")).split())

        reasons = filter_reasons(question_text, answer_text, chunk.text, doc.title)
        normalised = " ".join(tokenize(question_text))
        if normalised in seen_questions:
            reasons.append("duplicate")
        if reasons:
            for reason in reasons:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue

        seen_questions.add(normalised)
        per_doc_count[chunk.doc_id] = per_doc_count.get(chunk.doc_id, 0) + 1
        questions.append(
            GoldQuestion(
                question_id=f"q{len(questions):04d}",
                question=question_text,
                reference_answer=answer_text,
                gold_chunk_id=chunk.chunk_id,
                gold_doc_id=chunk.doc_id,
                gold_filename=doc.filename,
                gold_page_start=chunk.page_start,
                gold_page_end=chunk.page_end,
                course=doc.course,
                semester=doc.semester,
            )
        )
        if len(questions) % 10 == 0:
            log.info("question generation progress", extra={"kept": len(questions),
                                                            "attempts": attempts})

    # --- out-of-scope set ---
    oos: list[GoldQuestion] = []
    per_domain = max(1, target_out_of_scope // len(OUT_OF_SCOPE_DOMAINS) + 1)
    for domain in OUT_OF_SCOPE_DOMAINS:
        if len(oos) >= target_out_of_scope:
            break
        try:
            response = llm.chat(
                [{"role": "user", "content": OUT_OF_SCOPE_PROMPT.format(
                    n=per_domain, domain=domain)}],
                temperature=0.4,
                max_tokens=500,
                response_format={"type": "json_object"},
            )
        except LLMUnavailable as exc:
            log.error("out-of-scope generation failed", extra={"error": str(exc)})
            break
        time.sleep(sleep_s)
        parsed = _parse_json_object(response.content) or {}
        for item in parsed.get("questions", [])[:per_domain]:
            if len(oos) >= target_out_of_scope:
                break
            text = " ".join(str(item).split())
            if len(tokenize(text)) < MIN_QUESTION_TOKENS:
                continue
            oos.append(
                GoldQuestion(
                    question_id=f"oos{len(oos):04d}",
                    question=text,
                    reference_answer="",
                    gold_chunk_id="",
                    gold_doc_id="",
                    gold_filename="",
                    gold_page_start=0,
                    gold_page_end=0,
                    course=domain,
                    semester="",
                    in_scope=False,
                )
            )

    stats = {
        "in_scope_kept": len(questions),
        "in_scope_attempts": attempts,
        "out_of_scope_kept": len(oos),
        "rejected_by_filter": rejected,
        "rejection_rate": round(
            sum(rejected.values()) / attempts, 4) if attempts else 0.0,
        "generation_errors": generation_errors,
        "prose_candidate_chunks": len(chunks),
        "seed": seed,
        "filters": {
            "min_question_tokens": MIN_QUESTION_TOKENS,
            "max_question_tokens": MAX_QUESTION_TOKENS,
            "max_shared_ngram_with_chunk": MAX_SHARED_NGRAM,
            "max_shared_ngram_with_title": MAX_TITLE_NGRAM,
            "answer_leak_ngram": ANSWER_LEAK_NGRAM,
            "max_questions_per_document": 3,
        },
    }
    log.info("question set built", extra=stats)
    return questions + oos, stats


def save_questions(questions: list[GoldQuestion], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([asdict(q) for q in questions], indent=2, ensure_ascii=True),
        encoding="utf-8",
    )


def load_questions(path: str | Path) -> list[GoldQuestion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GoldQuestion(**item) for item in data]
