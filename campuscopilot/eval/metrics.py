"""Standard IR metrics.

Every question in our ground-truth set has exactly one gold chunk, so these
are the single-relevant-document forms:
  Hit@k : 1 if the gold chunk is in the top k.
  MRR   : mean of 1/rank of the gold chunk (0 if not retrieved at all).
  nDCG@k: with one binary relevant item, DCG = 1/log2(rank+1) and the ideal
          DCG is 1, so nDCG@k reduces to 1/log2(rank+1).
"""

from __future__ import annotations

import math
from statistics import median


def rank_of(gold_chunk_id: str, retrieved_ids: list[str]) -> int | None:
    """1-based rank of the gold chunk, or None if absent."""
    for index, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id == gold_chunk_id:
            return index
    return None


def hit_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None else 0.0


def ndcg_at_k(rank: int | None, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def aggregate_retrieval(ranks: list[int | None]) -> dict[str, float]:
    """Aggregate per-question gold ranks into the reported retrieval metrics."""
    n = len(ranks)
    if n == 0:
        return {
            "n": 0, "hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "mrr": 0.0, "ndcg@10": 0.0
        }
    return {
        "n": n,
        "hit@1": sum(hit_at_k(r, 1) for r in ranks) / n,
        "hit@5": sum(hit_at_k(r, 5) for r in ranks) / n,
        "hit@10": sum(hit_at_k(r, 10) for r in ranks) / n,
        "mrr": sum(reciprocal_rank(r) for r in ranks) / n,
        "ndcg@10": sum(ndcg_at_k(r, 10) for r in ranks) / n,
    }


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Deterministic and easy to re-verify by hand."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(pct / 100.0 * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "n": len(latencies_ms),
        "p50": round(percentile(latencies_ms, 50), 2),
        "p95": round(percentile(latencies_ms, 95), 2),
        "p99": round(percentile(latencies_ms, 99), 2),
        "mean": round(sum(latencies_ms) / len(latencies_ms), 2),
        "median": round(median(latencies_ms), 2),
        "max": round(max(latencies_ms), 2),
    }
