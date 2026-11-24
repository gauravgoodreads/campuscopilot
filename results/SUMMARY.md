# CampusCopilot - Measured Evaluation Results

Measured at: 2026-08-01T18:48:25Z
Wall clock for this run: 87.0 s

Every number below was produced by `python scripts/run_eval.py`. Nothing here is estimated or hand-written.

## Configuration that produced these numbers

| Setting | Value |
| --- | --- |
| Store backend | postgres+pgvector |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (384 dims) |
| LLM | llama-3.1-8b-instant via https://api.groq.com/openai/v1 |
| Chunk size / overlap | 160 / 32 tokens |
| Retrieval top_k | 10 |
| Rerank candidate pool | 50 |
| RRF k | 60 |
| Python | 3.14.2 |

## Corpus

- Documents indexed: 70
- Chunks indexed: 4661

## Question set

- Total questions: 142
- In-scope (gold chunk known): 110
- Out-of-scope (abstention probes): 32
- Calibration split: 37 in-scope, 11 out-of-scope
- Test split: 73 in-scope, 21 out-of-scope
- Generation evaluated on: 0 in-scope test questions per condition
- Generation attempts before filtering: 153
- Rejected by degeneracy filters: 44
- Rejection breakdown: title_leakage=12, too_short=5, verbatim_chunk_ngram=27

## Retrieval quality (in-scope gold set, single relevant chunk)

| Metric | Dense only | Hybrid BM25 + dense (RRF) | Delta |
| --- | --- | --- | --- |
| Hit@1 | 0.3727 | 0.5273 | +0.1545 |
| Hit@5 | 0.6636 | 0.8818 | +0.2182 |
| Hit@10 | 0.7455 | 0.9636 | +0.2182 |
| MRR | 0.5015 | 0.6829 | +0.1814 |
| nDCG@10 | 0.5607 | 0.7515 | +0.1909 |

Questions evaluated: 110

Retrieval-only latency (milliseconds):

| Mode | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Dense only | 18.48 | 24.36 | 43.68 |
| Hybrid RRF | 24.41 | 33.0 | 46.33 |

## Abstain threshold calibration

- Calibrated threshold: 0.32
- Objective: balanced accuracy (answer in-scope vs abstain out-of-scope)
- Balanced accuracy on the calibration split: 1.0000
- Calibration split sizes: 37 in-scope, 11 out-of-scope

The threshold was fitted on the calibration split only and applied unchanged to the disjoint test split reported below.

## Grounding and citation quality (held-out test split)

Citations are verified programmatically: a citation counts as supported only when the cited PDF page exists in the store and the sentence carrying it shares at least 35 percent of its content tokens with that page's real text. No LLM judge is used.

Not measured in this run: the generation sample was 0 questions, so citation precision, unsupported-claim rate and the effect of grounding have no data behind them.

## Abstention (held-out splits)

- Out-of-scope questions: 21
- Correctly abstained on out-of-scope: 19 (90.5%)
- In-scope answer rate, false-abstain rate and combined abstention accuracy: not measured (0 in-scope questions in this run)

## End-to-end latency (grounding ON, full agent path)

Not measured in this run: 0 requests went through the full agent path on in-scope questions.

## LLM usage during this evaluation

- Requests: 5
- Retries (429 or 5xx): 0
- Total backoff sleep: 0.0 s
- Prompt tokens: 11794
- Completion tokens: 563

