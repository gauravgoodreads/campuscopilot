"""Evaluation harness internals: metrics, splits and degeneracy filters."""

from __future__ import annotations

import math

from campuscopilot.eval.build_questions import (
    GoldQuestion,
    filter_reasons,
    is_prose_chunk,
)
from campuscopilot.eval.metrics import (
    aggregate_retrieval,
    latency_summary,
    ndcg_at_k,
    percentile,
    rank_of,
    reciprocal_rank,
)
from campuscopilot.eval.run_eval import make_splits

# --- metrics ---------------------------------------------------------------


def test_rank_of_finds_and_misses():
    assert rank_of("b", ["a", "b", "c"]) == 2
    assert rank_of("z", ["a", "b"]) is None


def test_reciprocal_rank_values():
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0


def test_ndcg_matches_the_closed_form():
    assert ndcg_at_k(1, 10) == 1.0
    assert ndcg_at_k(3, 10) == 1.0 / math.log2(4)
    assert ndcg_at_k(11, 10) == 0.0
    assert ndcg_at_k(None, 10) == 0.0


def test_aggregate_retrieval_computes_expected_values():
    summary = aggregate_retrieval([1, 2, None, 7])

    assert summary["n"] == 4
    assert summary["hit@1"] == 0.25
    assert summary["hit@5"] == 0.5
    assert summary["hit@10"] == 0.75
    assert summary["mrr"] == (1.0 + 0.5 + 0.0 + 1 / 7) / 4


def test_aggregate_of_empty_input_is_all_zero():
    summary = aggregate_retrieval([])
    assert summary["n"] == 0 and summary["mrr"] == 0.0


def test_percentile_uses_nearest_rank():
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 99) == 99.0


def test_latency_summary_shape():
    summary = latency_summary([10.0, 20.0, 30.0])
    assert summary["n"] == 3
    assert summary["max"] == 30.0
    assert summary["p50"] == 20.0


# --- splits ----------------------------------------------------------------


def make_question(index: int, in_scope: bool = True) -> GoldQuestion:
    return GoldQuestion(
        question_id=f"q{index}",
        question=f"question {index}?",
        reference_answer="answer",
        gold_chunk_id=f"c{index}",
        gold_doc_id="d1",
        gold_filename="doc.pdf",
        gold_page_start=1,
        gold_page_end=1,
        course="CS101",
        semester="Fall2024",
        in_scope=in_scope,
    )


def test_splits_are_disjoint_and_complete():
    questions = [make_question(i) for i in range(20)]
    questions += [make_question(100 + i, in_scope=False) for i in range(10)]
    splits = make_splits(questions)

    calib_ids = {q.question_id for q in splits.calibration}
    test_ids = {q.question_id for q in splits.test}
    assert calib_ids & test_ids == set()
    assert len(calib_ids) + len(test_ids) == 20

    oos_calib = {q.question_id for q in splits.oos_calibration}
    oos_test = {q.question_id for q in splits.oos_test}
    assert oos_calib & oos_test == set()
    assert len(oos_calib) + len(oos_test) == 10


def test_both_splits_are_non_empty():
    splits = make_splits(
        [make_question(i) for i in range(10)]
        + [make_question(100 + i, in_scope=False) for i in range(6)]
    )
    assert splits.calibration and splits.test
    assert splits.oos_calibration and splits.oos_test


# --- degeneracy filters ----------------------------------------------------

CHUNK = (
    "The Transformer architecture replaces recurrence with multi head self attention. "
    "Each attention head computes scaled dot product attention over the input sequence. "
    "Positional encodings inject order information because attention itself is permutation "
    "invariant with respect to the input tokens."
)
TITLE = "Attention Is All You Need"


def test_clean_question_passes_every_filter():
    question = "Why are positional encodings needed in an architecture built on attention?"
    assert filter_reasons(question, "because attention is permutation invariant", CHUNK, TITLE) == []


def test_deictic_question_is_rejected():
    reasons = filter_reasons("What does this paper propose as the main idea?", "", CHUNK, TITLE)
    assert "deictic_reference" in reasons


def test_verbatim_copy_from_the_chunk_is_rejected():
    question = (
        "What is meant by: each attention head computes scaled dot product attention "
        "over the input sequence?"
    )
    assert "verbatim_chunk_ngram" in filter_reasons(question, "", CHUNK, TITLE)


def test_title_leakage_is_rejected():
    reasons = filter_reasons(
        "In the work titled Attention Is All You Need, which component replaces "
        "recurrence entirely?",
        "",
        CHUNK,
        TITLE,
    )
    assert "title_leakage" in reasons


def test_title_leakage_survives_stopword_heavy_titles():
    """Regression: stopword stripping used to hide titles like this one."""
    question = "Which mechanism does Attention Is All You Need adopt for sequence modelling?"
    assert "title_leakage" in filter_reasons(question, "", CHUNK, TITLE)


def test_answer_leakage_is_rejected():
    answer = "it replaces recurrence with multi head self attention layers"
    question = f"Is it true that {answer}, and why does that matter for training speed?"
    assert "answer_leakage" in filter_reasons(question, answer, CHUNK, TITLE)


def test_too_short_and_non_question_are_rejected():
    reasons = filter_reasons("Attention", "", CHUNK, TITLE)
    assert "too_short" in reasons
    assert "not_a_question" in reasons


def test_overly_long_question_is_rejected():
    long_question = " ".join(f"word{i}" for i in range(80)) + "?"
    assert "too_long" in filter_reasons(long_question, "", CHUNK, TITLE)


def test_prose_chunk_detection_accepts_real_prose():
    prose = (
        "Gradient descent updates parameters in the direction of steepest descent. "
        "The learning rate controls the step size taken at every iteration. "
        "Momentum accumulates a velocity vector across successive updates and this "
        "helps the optimiser move through narrow ravines in the loss surface. "
        "In practice the learning rate is decayed over the course of training runs. "
        "Careful tuning of these hyperparameters matters a great deal for convergence."
    )
    assert is_prose_chunk(prose, min_tokens=40) is True


def test_prose_chunk_detection_rejects_a_reference_list():
    references = "References " + " ".join(
        f"[{i}] Author {i}, Title {i}, In Proceedings of Conference, 20{i:02d}."
        for i in range(1, 12)
    )
    assert is_prose_chunk(references, min_tokens=40) is False


def test_prose_chunk_detection_rejects_short_text():
    assert is_prose_chunk("Too short to be useful.", min_tokens=40) is False


def test_prose_chunk_detection_rejects_numeric_tables():
    table = "Model " + " ".join(
        f"{i}.{i} {i * 2}.{i} {i * 3}.{i} {i * 4}.{i}" for i in range(1, 40)
    )
    assert is_prose_chunk(table, min_tokens=40) is False
