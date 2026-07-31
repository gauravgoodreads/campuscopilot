"""Run the full measured evaluation and write results/.

Usage:
    python scripts/run_eval.py                       # build questions then evaluate
    python scripts/run_eval.py --reuse-questions     # reuse data/questions.json
    python scripts/run_eval.py --gen-sample 40       # cap generation-phase cost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campuscopilot._platform import preload_embedding_runtime  # noqa: E402

# Must run before pypdf or psycopg load their native extensions.
preload_embedding_runtime()

from campuscopilot.config import get_config  # noqa: E402
from campuscopilot.embed.embedder import build_embedder  # noqa: E402
from campuscopilot.eval.build_questions import (  # noqa: E402
    build_question_set,
    load_questions,
    save_questions,
)
from campuscopilot.eval.run_eval import run_full_evaluation  # noqa: E402
from campuscopilot.eval.summary import write_summary  # noqa: E402
from campuscopilot.llm.client import LLMClient  # noqa: E402
from campuscopilot.logging_setup import setup_logging  # noqa: E402
from campuscopilot.rag.retriever import Retriever  # noqa: E402
from campuscopilot.store.factory import build_store  # noqa: E402

QUESTIONS_PATH = "data/questions.json"
QUESTION_STATS_PATH = "data/question_stats.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=QUESTIONS_PATH)
    parser.add_argument("--reuse-questions", action="store_true")
    parser.add_argument("--target-in-scope", type=int, default=110)
    parser.add_argument("--target-out-of-scope", type=int, default=32)
    parser.add_argument(
        "--gen-sample",
        type=int,
        default=None,
        help="evaluate generation on at most N in-scope test questions per condition",
    )
    parser.add_argument("--sleep", type=float, default=0.4, help="pause between LLM calls")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    cfg = get_config()
    setup_logging(cfg.log_level)

    if not cfg.groq_api_key:
        print("GROQ_API_KEY is not set. The evaluation needs a working LLM.", file=sys.stderr)
        return 2

    store = build_store(cfg)
    embedder = build_embedder(cfg.embedding_backend, cfg.embedding_model, cfg.embedding_batch_size)
    retriever = Retriever(store, embedder, cfg)
    llm = LLMClient(cfg)

    if store.count_chunks() == 0:
        print("Store is empty. Run scripts/ingest.py first.", file=sys.stderr)
        return 2

    questions_path = Path(args.questions)
    stats_path = Path(QUESTION_STATS_PATH)

    if args.reuse_questions and questions_path.exists():
        questions = load_questions(questions_path)
        question_stats = (
            json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        )
        print(f"Reusing {len(questions)} questions from {questions_path}")
    else:
        questions, question_stats = build_question_set(
            store,
            llm,
            target_in_scope=args.target_in_scope,
            target_out_of_scope=args.target_out_of_scope,
            sleep_s=args.sleep,
        )
        save_questions(questions, questions_path)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(question_stats, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        print(f"Wrote {len(questions)} questions to {questions_path}")

    payload = run_full_evaluation(
        store=store,
        retriever=retriever,
        embedder=embedder,
        llm=llm,
        cfg=cfg,
        questions=questions,
        question_stats=question_stats,
        generation_sample=args.gen_sample,
        sleep_s=args.sleep,
        output_dir=args.output_dir,
    )

    summary_path = write_summary(payload, args.output_dir)
    print(f"Wrote {args.output_dir}/evaluation.json and {summary_path}")

    retrieval = payload["retrieval"]
    print("\n--- headline measured values ---")
    print(f"documents={payload['corpus']['documents']} chunks={payload['corpus']['chunks']}")
    print(f"questions={payload['question_set']['total']} "
          f"(in-scope={payload['question_set']['in_scope']})")
    for mode in ("without_rerank", "with_rerank"):
        m = retrieval[mode]
        print(f"{mode}: hit@1={m['hit@1']:.4f} hit@5={m['hit@5']:.4f} "
              f"hit@10={m['hit@10']:.4f} mrr={m['mrr']:.4f} ndcg@10={m['ndcg@10']:.4f}")
    print(f"citation_precision on={payload['generation_grounding_on']['citation_precision']} "
          f"off={payload['generation_grounding_off']['citation_precision']}")
    print(f"unsupported_claim_rate on="
          f"{payload['generation_grounding_on']['unsupported_claim_rate']} "
          f"off={payload['generation_grounding_off']['unsupported_claim_rate']}")
    print(f"abstention_accuracy={payload['abstention']['abstention_accuracy']}")
    latency = payload["latency_end_to_end_ms"]
    print(f"latency p50={latency['p50']} p95={latency['p95']} p99={latency['p99']}")

    store.close()
    llm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
