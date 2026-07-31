"""The measured evaluation harness.

Phases:
  1. Retrieval quality on the in-scope gold set, run twice: dense-only and
     hybrid BM25+dense RRF reranking.
  2. Abstain-threshold calibration on a calibration split.
  3. Generation quality on the held-out test split, run twice: grounding and
     abstention ENFORCED, and DISABLED. Citation precision and the
     unsupported-claim rate are verified programmatically against real page
     text (no LLM judge).
  4. Abstention accuracy on the held-out out-of-scope split.
  5. End-to-end latency percentiles.

Everything written to results/ comes from this run. Nothing is estimated.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Config
from ..embed.embedder import Embedder
from ..llm.client import LLMClient
from ..rag.agent import Agent
from ..rag.citations import parse_citations, unsupported_claim_sentences, verify_citations
from ..rag.confidence import score_confidence
from ..rag.retriever import Retriever
from ..store.base import Store
from .build_questions import GoldQuestion
from .calibrate import calibrate_threshold
from .metrics import aggregate_retrieval, latency_summary, rank_of

log = logging.getLogger(__name__)


@dataclass
class EvalSplits:
    calibration: list[GoldQuestion]
    test: list[GoldQuestion]
    oos_calibration: list[GoldQuestion]
    oos_test: list[GoldQuestion]


def make_splits(questions: list[GoldQuestion], calibration_fraction: float = 0.3) -> EvalSplits:
    """Deterministic interleaved split, so both halves span all courses."""
    in_scope = [q for q in questions if q.in_scope]
    out_scope = [q for q in questions if not q.in_scope]

    def split(items: list[GoldQuestion]) -> tuple[list[GoldQuestion], list[GoldQuestion]]:
        stride = max(2, int(round(1 / calibration_fraction)))
        calib = [q for i, q in enumerate(items) if i % stride == 0]
        test = [q for i, q in enumerate(items) if i % stride != 0]
        return calib, test

    calib, test = split(in_scope)
    oos_calib, oos_test = split(out_scope)
    return EvalSplits(calib, test, oos_calib, oos_test)


def evaluate_retrieval(
    retriever: Retriever,
    questions: list[GoldQuestion],
    top_k: int = 10,
) -> dict[str, Any]:
    """Retrieval metrics with and without the reranking stage."""
    results: dict[str, Any] = {}

    for mode, rerank in (("without_rerank", False), ("with_rerank", True)):
        ranks: list[int | None] = []
        latencies: list[float] = []
        per_question: list[dict[str, Any]] = []

        for question in questions:
            started = time.perf_counter()
            outcome = retriever.retrieve(question.question, top_k=top_k, rerank=rerank)
            latencies.append((time.perf_counter() - started) * 1000.0)

            gold_rank = rank_of(question.gold_chunk_id, [h.chunk_id for h in outcome.hits])
            ranks.append(gold_rank)
            per_question.append(
                {
                    "question_id": question.question_id,
                    "gold_rank": gold_rank,
                    "retrieval_mode": outcome.mode,
                }
            )

        summary = aggregate_retrieval(ranks)
        summary["retrieval_latency_ms"] = latency_summary(latencies)
        summary["per_question"] = per_question
        results[mode] = summary
        log.info("retrieval evaluated", extra={"mode": mode, **{
            k: round(v, 4) for k, v in summary.items() if isinstance(v, (int, float))}})

    without = results["without_rerank"]
    with_rr = results["with_rerank"]
    results["delta_rerank_minus_dense"] = {
        metric: round(with_rr[metric] - without[metric], 4)
        for metric in ("hit@1", "hit@5", "hit@10", "mrr", "ndcg@10")
    }
    return results


def evaluate_generation(
    agent: Agent,
    store: Store,
    questions: list[GoldQuestion],
    grounding: bool,
    filename_to_doc: dict[str, str],
    sleep_s: float = 0.4,
) -> dict[str, Any]:
    """Run the agent over the test split and verify its citations for real."""
    latencies: list[float] = []
    per_question: list[dict[str, Any]] = []

    total_citations = 0
    resolved_citations = 0
    supported_citations = 0
    total_unsupported_sentences = 0
    total_substantive_sentences = 0
    answers_with_no_citation = 0
    abstained = 0
    degraded = 0
    gold_page_cited = 0

    for question in questions:
        result = agent.answer(question.question, grounding=grounding)
        latencies.append(result.latency_ms)
        if result.degraded:
            degraded += 1
        if result.abstained:
            abstained += 1

        checks = verify_citations(result.answer, store, filename_to_doc)
        citations = parse_citations(result.answer)
        n_unsupported, n_substantive, _ = unsupported_claim_sentences(
            result.answer, store, filename_to_doc
        )

        total_citations += len(citations)
        resolved_citations += sum(1 for c in checks if c.resolved)
        supported_citations += sum(1 for c in checks if c.supported)
        total_unsupported_sentences += n_unsupported
        total_substantive_sentences += n_substantive
        if not citations and not result.abstained:
            answers_with_no_citation += 1

        # Did the agent cite the page the gold chunk actually came from?
        hit_gold_page = any(
            c.filename == question.gold_filename
            and c.page_start <= question.gold_page_end
            and c.page_end >= question.gold_page_start
            for c in citations
        )
        if hit_gold_page:
            gold_page_cited += 1

        per_question.append(
            {
                "question_id": question.question_id,
                "abstained": result.abstained,
                "confidence": result.confidence.score,
                "n_citations": len(citations),
                "n_supported_citations": sum(1 for c in checks if c.supported),
                "n_unsupported_sentences": n_unsupported,
                "n_substantive_sentences": n_substantive,
                "cited_gold_page": hit_gold_page,
                "latency_ms": round(result.latency_ms, 2),
                "degraded": result.degraded,
            }
        )
        time.sleep(sleep_s)

    n = len(questions)
    answered = n - abstained
    return {
        "grounding_enforced": grounding,
        "n_questions": n,
        "n_abstained": abstained,
        "abstain_rate": round(abstained / n, 4) if n else 0.0,
        "n_degraded_llm_unavailable": degraded,
        "total_citations": total_citations,
        "citations_resolved": resolved_citations,
        "citations_supported": supported_citations,
        "citation_precision": (
            round(supported_citations / total_citations, 4) if total_citations else 0.0
        ),
        "citation_resolution_rate": (
            round(resolved_citations / total_citations, 4) if total_citations else 0.0
        ),
        "unsupported_claim_rate": (
            round(total_unsupported_sentences / total_substantive_sentences, 4)
            if total_substantive_sentences
            else 0.0
        ),
        "unsupported_sentences": total_unsupported_sentences,
        "substantive_sentences": total_substantive_sentences,
        "answers_with_no_citation": answers_with_no_citation,
        "gold_page_citation_rate": round(gold_page_cited / n, 4) if n else 0.0,
        "answered": answered,
        "latency_ms": latency_summary(latencies),
        "per_question": per_question,
    }


def evaluate_abstention(
    agent: Agent,
    in_scope_test: list[GoldQuestion],
    oos_test: list[GoldQuestion],
    in_scope_generation: dict[str, Any],
    sleep_s: float = 0.4,
) -> dict[str, Any]:
    """Abstention accuracy over the held-out in-scope and out-of-scope splits.

    In-scope behaviour is reused from the grounding-ON generation run so the
    same answers back both numbers and no extra API calls are spent.
    """
    oos_abstained = 0
    per_question: list[dict[str, Any]] = []
    latencies: list[float] = []

    for question in oos_test:
        result = agent.answer(question.question, grounding=True)
        latencies.append(result.latency_ms)
        if result.abstained:
            oos_abstained += 1
        per_question.append(
            {
                "question_id": question.question_id,
                "domain": question.course,
                "abstained": result.abstained,
                "confidence": result.confidence.score,
            }
        )
        time.sleep(sleep_s)

    n_oos = len(oos_test)
    n_in = in_scope_generation["n_questions"]
    in_answered = in_scope_generation["answered"]

    true_abstain_rate = oos_abstained / n_oos if n_oos else 0.0
    in_scope_answer_rate = in_answered / n_in if n_in else 0.0
    total = n_oos + n_in
    overall = (oos_abstained + in_answered) / total if total else 0.0

    return {
        "n_out_of_scope": n_oos,
        "n_in_scope": n_in,
        "out_of_scope_correctly_abstained": oos_abstained,
        "out_of_scope_abstain_rate": round(true_abstain_rate, 4),
        "in_scope_correctly_answered": in_answered,
        "in_scope_answer_rate": round(in_scope_answer_rate, 4),
        "in_scope_false_abstain_rate": round(1 - in_scope_answer_rate, 4),
        "abstention_accuracy": round(overall, 4),
        "balanced_abstention_accuracy": round(
            (true_abstain_rate + in_scope_answer_rate) / 2, 4
        ),
        "out_of_scope_latency_ms": latency_summary(latencies),
        "per_question": per_question,
    }


def run_full_evaluation(
    store: Store,
    retriever: Retriever,
    embedder: Embedder,
    llm: LLMClient,
    cfg: Config,
    questions: list[GoldQuestion],
    question_stats: dict[str, Any],
    generation_sample: int | None = None,
    sleep_s: float = 0.4,
    output_dir: str = "results",
) -> dict[str, Any]:
    """Run every phase and write results/evaluation.json."""
    started = time.time()
    splits = make_splits(questions)
    filename_to_doc = {d.filename: d.doc_id for d in store.list_documents()}
    in_scope_all = [q for q in questions if q.in_scope]

    log.info(
        "splits",
        extra={
            "in_scope_total": len(in_scope_all),
            "calibration": len(splits.calibration),
            "test": len(splits.test),
            "oos_calibration": len(splits.oos_calibration),
            "oos_test": len(splits.oos_test),
        },
    )

    # --- phase 1: retrieval (no LLM involved) ---
    retrieval = evaluate_retrieval(retriever, in_scope_all, top_k=max(10, cfg.top_k))

    # --- phase 2: calibrate the abstain threshold ---
    def confidence_for(items: list[GoldQuestion]) -> list[float]:
        scores = []
        for item in items:
            hits = retriever.retrieve(item.question, top_k=cfg.top_k).hits
            scores.append(score_confidence(item.question, hits, embedder).score)
        return scores

    calib_in = confidence_for(splits.calibration)
    calib_oos = confidence_for(splits.oos_calibration)
    calibration = calibrate_threshold(calib_in, calib_oos)
    cfg.abstain_threshold = calibration.threshold
    log.info("calibrated abstain threshold", extra={"threshold": calibration.threshold})

    agent = Agent(store, retriever, embedder, llm, cfg)

    # --- phase 3: generation, grounding ON and OFF ---
    gen_questions = splits.test
    if generation_sample is not None:
        gen_questions = gen_questions[:generation_sample]

    generation_on = evaluate_generation(
        agent, store, gen_questions, grounding=True,
        filename_to_doc=filename_to_doc, sleep_s=sleep_s,
    )
    generation_off = evaluate_generation(
        agent, store, gen_questions, grounding=False,
        filename_to_doc=filename_to_doc, sleep_s=sleep_s,
    )

    # --- phase 4: abstention on the held-out out-of-scope split ---
    abstention = evaluate_abstention(
        agent, gen_questions, splits.oos_test, generation_on, sleep_s=sleep_s
    )

    # --- phase 5: end-to-end latency (grounding ON path) ---
    e2e_latencies = [
        item["latency_ms"] for item in generation_on["per_question"]
    ]

    payload = {
        "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "store_backend": store.backend_name,
            "embedding_model": embedder.name,
            "embedding_dim": embedder.dim,
            "llm_model": cfg.llm_model,
            "llm_base_url": cfg.llm_base_url,
            "chunk_tokens": cfg.chunk_tokens,
            "chunk_overlap": cfg.chunk_overlap,
            "top_k": cfg.top_k,
            "candidate_k": cfg.candidate_k,
            "rrf_k": cfg.rrf_k,
        },
        "corpus": {
            "documents": store.count_documents(),
            "chunks": store.count_chunks(),
        },
        "question_set": {
            "total": len(questions),
            "in_scope": len(in_scope_all),
            "out_of_scope": len(questions) - len(in_scope_all),
            "splits": {
                "calibration": len(splits.calibration),
                "test": len(splits.test),
                "generation_sample_used": len(gen_questions),
                "oos_calibration": len(splits.oos_calibration),
                "oos_test": len(splits.oos_test),
            },
            "generation_stats": question_stats,
        },
        "retrieval": retrieval,
        "calibration": calibration.as_dict(),
        "generation_grounding_on": generation_on,
        "generation_grounding_off": generation_off,
        "grounding_effect": {
            "unsupported_claim_rate_off": generation_off["unsupported_claim_rate"],
            "unsupported_claim_rate_on": generation_on["unsupported_claim_rate"],
            "absolute_reduction": round(
                generation_off["unsupported_claim_rate"]
                - generation_on["unsupported_claim_rate"], 4
            ),
            "citation_precision_off": generation_off["citation_precision"],
            "citation_precision_on": generation_on["citation_precision"],
        },
        "abstention": abstention,
        "latency_end_to_end_ms": latency_summary(e2e_latencies),
        "llm_usage": {
            "requests": llm.usage.requests,
            "retries": llm.usage.retries,
            "rate_limit_sleep_s": round(llm.usage.rate_limit_sleep_s, 1),
            "prompt_tokens": llm.usage.prompt_tokens,
            "completion_tokens": llm.usage.completion_tokens,
        },
        "wall_clock_seconds": round(time.time() - started, 1),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    log.info("evaluation written", extra={"path": str(out_dir / "evaluation.json")})
    return payload
