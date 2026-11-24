"""Render results/SUMMARY.md straight from the measured evaluation payload."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _num(value: float) -> str:
    return f"{value:.4f}"


def render_summary(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    corpus = payload["corpus"]
    qset = payload["question_set"]
    retrieval = payload["retrieval"]
    without = retrieval["without_rerank"]
    with_rr = retrieval["with_rerank"]
    delta = retrieval["delta_rerank_minus_dense"]
    gen_on = payload["generation_grounding_on"]
    gen_off = payload["generation_grounding_off"]
    grounding = payload["grounding_effect"]
    abstention = payload["abstention"]
    latency = payload["latency_end_to_end_ms"]
    calibration = payload["calibration"]

    lines: list[str] = []
    add = lines.append

    add("# CampusCopilot - Measured Evaluation Results")
    add("")
    add(f"Measured at: {payload['measured_at_utc']}")
    add(f"Wall clock for this run: {payload['wall_clock_seconds']} s")
    add("")
    add("Every number below was produced by `python scripts/run_eval.py`. "
        "Nothing here is estimated or hand-written.")
    add("")

    add("## Configuration that produced these numbers")
    add("")
    add("| Setting | Value |")
    add("| --- | --- |")
    add(f"| Store backend | {env['store_backend']} |")
    add(f"| Embedding model | {env['embedding_model']} ({env['embedding_dim']} dims) |")
    add(f"| LLM | {env['llm_model']} via {env['llm_base_url']} |")
    add(f"| Chunk size / overlap | {env['chunk_tokens']} / {env['chunk_overlap']} tokens |")
    add(f"| Retrieval top_k | {env['top_k']} |")
    add(f"| Rerank candidate pool | {env['candidate_k']} |")
    add(f"| RRF k | {env['rrf_k']} |")
    add(f"| Python | {env['python']} |")
    add("")

    add("## Corpus")
    add("")
    add(f"- Documents indexed: {corpus['documents']}")
    add(f"- Chunks indexed: {corpus['chunks']}")
    add("")

    add("## Question set")
    add("")
    add(f"- Total questions: {qset['total']}")
    add(f"- In-scope (gold chunk known): {qset['in_scope']}")
    add(f"- Out-of-scope (abstention probes): {qset['out_of_scope']}")
    add(f"- Calibration split: {qset['splits']['calibration']} in-scope, "
        f"{qset['splits']['oos_calibration']} out-of-scope")
    add(f"- Test split: {qset['splits']['test']} in-scope, "
        f"{qset['splits']['oos_test']} out-of-scope")
    add(f"- Generation evaluated on: {qset['splits']['generation_sample_used']} "
        "in-scope test questions per condition")
    stats = qset.get("generation_stats") or {}
    if stats:
        add(f"- Generation attempts before filtering: {stats.get('in_scope_attempts')}")
        add(f"- Rejected by degeneracy filters: {sum((stats.get('rejected_by_filter') or {}).values())}")
        rejected = stats.get("rejected_by_filter") or {}
        if rejected:
            detail = ", ".join(f"{k}={v}" for k, v in sorted(rejected.items()))
            add(f"- Rejection breakdown: {detail}")
    add("")

    add("## Retrieval quality (in-scope gold set, single relevant chunk)")
    add("")
    add("| Metric | Dense only | Hybrid BM25 + dense (RRF) | Delta |")
    add("| --- | --- | --- | --- |")
    for label, key in (
        ("Hit@1", "hit@1"),
        ("Hit@5", "hit@5"),
        ("Hit@10", "hit@10"),
        ("MRR", "mrr"),
        ("nDCG@10", "ndcg@10"),
    ):
        add(f"| {label} | {_num(without[key])} | {_num(with_rr[key])} | "
            f"{delta[key]:+.4f} |")
    add("")
    add(f"Questions evaluated: {without['n']}")
    add("")
    add("Retrieval-only latency (milliseconds):")
    add("")
    add("| Mode | p50 | p95 | p99 |")
    add("| --- | --- | --- | --- |")
    add(f"| Dense only | {without['retrieval_latency_ms']['p50']} | "
        f"{without['retrieval_latency_ms']['p95']} | "
        f"{without['retrieval_latency_ms']['p99']} |")
    add(f"| Hybrid RRF | {with_rr['retrieval_latency_ms']['p50']} | "
        f"{with_rr['retrieval_latency_ms']['p95']} | "
        f"{with_rr['retrieval_latency_ms']['p99']} |")
    add("")

    add("## Abstain threshold calibration")
    add("")
    add(f"- Calibrated threshold: {calibration['threshold']}")
    add(f"- Objective: {calibration['objective']}")
    add(f"- Balanced accuracy on the calibration split: "
        f"{_num(calibration['calibration_balanced_accuracy'])}")
    add(f"- Calibration split sizes: {calibration['n_in_scope_calibration']} in-scope, "
        f"{calibration['n_out_of_scope_calibration']} out-of-scope")
    add("")
    add("The threshold was fitted on the calibration split only and applied "
        "unchanged to the disjoint test split reported below.")
    add("")

    add("## Grounding and citation quality (held-out test split)")
    add("")
    add("Citations are verified programmatically: a citation counts as supported "
        "only when the cited PDF page exists in the store and the sentence "
        "carrying it shares at least 35 percent of its content tokens with that "
        "page's real text. No LLM judge is used.")
    add("")
    if gen_on["n_questions"] and gen_off["n_questions"]:
        add("| Metric | Grounding OFF | Grounding ON |")
        add("| --- | --- | --- |")
        add(f"| Questions | {gen_off['n_questions']} | {gen_on['n_questions']} |")
        add(f"| Citations emitted | {gen_off['total_citations']} | {gen_on['total_citations']} |")
        add(f"| Citation precision | {_num(gen_off['citation_precision'])} | "
            f"{_num(gen_on['citation_precision'])} |")
        add(f"| Citation resolution rate | {_num(gen_off['citation_resolution_rate'])} | "
            f"{_num(gen_on['citation_resolution_rate'])} |")
        add(f"| Unsupported-claim rate | {_num(gen_off['unsupported_claim_rate'])} | "
            f"{_num(gen_on['unsupported_claim_rate'])} |")
        add(f"| Substantive sentences | {gen_off['substantive_sentences']} | "
            f"{gen_on['substantive_sentences']} |")
        add(f"| Answers with no citation | {gen_off['answers_with_no_citation']} | "
            f"{gen_on['answers_with_no_citation']} |")
        add(f"| Abstain rate | {_num(gen_off['abstain_rate'])} | "
            f"{_num(gen_on['abstain_rate'])} |")
        add(f"| Gold-page citation rate | {_num(gen_off['gold_page_citation_rate'])} | "
            f"{_num(gen_on['gold_page_citation_rate'])} |")
        add("")
        add(f"Measured effect of enforcing grounding: unsupported-claim rate goes from "
            f"{_num(grounding['unsupported_claim_rate_off'])} to "
            f"{_num(grounding['unsupported_claim_rate_on'])} "
            f"(absolute change {grounding['absolute_reduction']:+.4f}).")
    else:
        add("Not measured in this run: the generation sample was 0 questions, so "
            "citation precision, unsupported-claim rate and the effect of "
            "grounding have no data behind them.")
    add("")

    add("## Abstention (held-out splits)")
    add("")
    add(f"- Out-of-scope questions: {abstention['n_out_of_scope']}")
    add(f"- Correctly abstained on out-of-scope: "
        f"{abstention['out_of_scope_correctly_abstained']} "
        f"({_pct(abstention['out_of_scope_abstain_rate'])})")
    if abstention["n_in_scope"]:
        add(f"- In-scope questions answered rather than abstained: "
            f"{abstention['in_scope_correctly_answered']}/{abstention['n_in_scope']} "
            f"({_pct(abstention['in_scope_answer_rate'])})")
        add(f"- False-abstain rate on in-scope: "
            f"{_pct(abstention['in_scope_false_abstain_rate'])}")
        add(f"- Overall abstention accuracy: {_num(abstention['abstention_accuracy'])}")
        add(f"- Balanced abstention accuracy: "
            f"{_num(abstention['balanced_abstention_accuracy'])}")
    else:
        add("- In-scope answer rate, false-abstain rate and combined abstention "
            "accuracy: not measured (0 in-scope questions in this run)")
    add("")

    add("## End-to-end latency (grounding ON, full agent path)")
    add("")
    if latency["n"]:
        add("| Percentile | Milliseconds |")
        add("| --- | --- |")
        add(f"| p50 | {latency['p50']} |")
        add(f"| p95 | {latency['p95']} |")
        add(f"| p99 | {latency['p99']} |")
        add(f"| mean | {latency['mean']} |")
        add(f"| max | {latency['max']} |")
        add("")
        add(f"Requests measured: {latency['n']}. This is wall-clock time for the whole "
            "agent turn, including retrieval, confidence scoring, LLM tool-calling "
            "round trips and citation verification, against the hosted LLM API.")
    else:
        add("Not measured in this run: 0 requests went through the full agent path "
            "on in-scope questions.")
    add("")

    usage = payload.get("llm_usage") or {}
    if usage:
        add("## LLM usage during this evaluation")
        add("")
        add(f"- Requests: {usage.get('requests')}")
        add(f"- Retries (429 or 5xx): {usage.get('retries')}")
        add(f"- Total backoff sleep: {usage.get('rate_limit_sleep_s')} s")
        add(f"- Prompt tokens: {usage.get('prompt_tokens')}")
        add(f"- Completion tokens: {usage.get('completion_tokens')}")
        add("")

    if gen_on.get("n_degraded_llm_unavailable") or gen_off.get("n_degraded_llm_unavailable"):
        add("## Degradation notice")
        add("")
        add(f"- Grounding ON answers that fell back to the extractive path: "
            f"{gen_on.get('n_degraded_llm_unavailable')}")
        add(f"- Grounding OFF answers that fell back to the extractive path: "
            f"{gen_off.get('n_degraded_llm_unavailable')}")
        add("")

    return "\n".join(lines) + "\n"


def write_summary(payload: dict[str, Any], output_dir: str = "results") -> Path:
    path = Path(output_dir) / "SUMMARY.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_summary(payload), encoding="utf-8")
    return path
