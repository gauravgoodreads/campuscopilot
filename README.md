# CampusCopilot

Agentic RAG over a corpus of 70 real open-access arXiv papers, organised as
university coursework. FastAPI service, PostgreSQL + pgvector storage, an
LLM tool-calling agent that answers with page-level citations, and an
evaluation harness that measures retrieval, grounding, abstention and latency.

The point of this repo is the measurement, not the demo. Every number in the
Measured Results section below was produced by running the harness in this
repository and is reproduced verbatim from `results/evaluation.json`.

## What it does

1. Downloads real academic PDFs from arXiv and tags each with a synthetic
   course code and semester.
2. Parses them with pypdf while preserving page numbers, then chunks them with
   a page-aware sliding window that records `page_start` and `page_end`.
3. Embeds chunks with the `all-MiniLM-L6-v2` sentence-transformers bi-encoder
   and stores them in PostgreSQL with a pgvector HNSW index.
4. Retrieves with vector search plus metadata filters, and optionally reranks
   by fusing BM25 and dense rankings with Reciprocal Rank Fusion.
5. Answers questions with an LLM that calls `search_docs`, `get_page_snippet`
   and `list_docs`, cites pages as `[Attention_Is_All_You_Need.pdf p.4]`, and
   abstains when the retrieved evidence is too weak.
6. Measures all of the above against an LLM-generated ground-truth question set
   with documented degeneracy filters.

## Architecture

```
                       +-------------------------+
   HTTP client ------> |  FastAPI                |
                       |  /health /search /ask   |
                       |  /docs_list /sessions   |
                       +------------+------------+
                                    |
                       +------------v------------+
                       |  Agent                  |
                       |  - tool-calling loop    |
                       |  - confidence gate      |
                       |  - citation enforcement |
                       +---+--------+--------+---+
                           |        |        |
              +------------v-+  +---v-----+  +-v-------------+
              | Retriever    |  | LLM     |  | Citation      |
              | dense + BM25 |  | client  |  | verifier      |
              | RRF fusion   |  | Groq    |  | (page text)   |
              +------+-------+  +---------+  +-------+-------+
                     |                               |
              +------v-------------------------------v-------+
              |  Store interface                             |
              |  PostgresStore (pgvector)  |  SqliteStore     |
              |  HNSW cosine index         |  numpy exact scan|
              +----------------------------------------------+
```

Both stores implement the same `Store` protocol and are selected by the
`CC_STORE_BACKEND` environment variable. The same test suite runs against both.

## Data model

| Table | Purpose | Key columns |
| --- | --- | --- |
| `documents` | one row per PDF | `doc_id` PK, `title`, `filename`, `source_url`, `course`, `semester`, `n_pages`, `metadata` jsonb |
| `pages` | raw text per page, used to verify citations | `(doc_id, page_number)` PK, `text` |
| `chunks` | retrievable units | `chunk_id` PK, `doc_id` FK, `chunk_index`, `text`, `page_start`, `page_end`, `token_count`, `embedding vector(384)` |
| `chat_sessions` | conversation containers | `session_id` PK, `metadata`, `created_at` |
| `chat_messages` | conversation memory | `message_id` PK, `session_id` FK, `role`, `content`, `metadata`, `created_at` |

Index: `chunks_embedding_hnsw` using `hnsw (embedding vector_cosine_ops)` with
`m = 16, ef_construction = 64`, created after bulk load.

The SQLite backend mirrors this schema, storing embeddings as float32 blobs and
searching them with an exact brute-force cosine scan in numpy. It has no ANN
index, so its recall is exact but its latency grows linearly with corpus size.

## Quick start

```bash
git clone https://github.com/gauravgoodreads/campuscopilot.git
cd campuscopilot
python -m pip install -r requirements.txt

cp .env.example .env
# put a real Groq key in .env as GROQ_API_KEY

# 1. start Postgres with pgvector
docker compose up -d db

# 2. download the corpus (about 150 MB, polite 3 s delay between requests)
python scripts/fetch_corpus.py --target-per-course 14

# 3. ingest into pgvector
python scripts/ingest.py --reset

# 4. sanity check retrieval
python scripts/smoke_search.py

# 5. run the API
uvicorn campuscopilot.api.app:app --port 8000
```

To use the dependency-light backend instead of Postgres:

```bash
CC_STORE_BACKEND=sqlite python scripts/ingest.py --reset
```

## API reference

| Method | Path | Body / query | Returns |
| --- | --- | --- | --- |
| GET | `/health` | - | status, store backend, embedding model, LLM model, whether a key is present, document and chunk counts |
| GET | `/docs_list` | `course`, `semester` (optional) | every indexed document with its source URL |
| POST | `/search` | `{query, top_k, course, semester, rerank}` | ranked hits with `citation`, `score`, `rank`, page range and chunk text |
| POST | `/ask` | `{question, session_id, course, semester, grounding}` | answer, `abstained`, confidence report, citations, evidence, tool calls, latency |
| GET | `/sessions/{session_id}` | - | persisted conversation turns, 404 if empty |

`grounding` defaults to the `CC_GROUNDING` setting. Setting it to `false`
disables both the strict prompt and the abstain gate; the evaluation harness
uses this to measure the real effect of grounding enforcement.

Example:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is multi head self attention?","session_id":"s1"}'
```

## Measured Results

Measured on 2026-08-01. Raw output is in
[`results/evaluation.json`](results/evaluation.json) and the rendered report is
in [`results/SUMMARY.md`](results/SUMMARY.md).

### Retrieval

110 in-scope questions, one relevant chunk each, exact chunk-id match, over
70 documents and 4,661 chunks:

| Metric | Dense only | Hybrid BM25 + dense (RRF) | Delta |
| --- | --- | --- | --- |
| Hit@1 | 0.3727 | 0.5273 | +0.1545 |
| Hit@5 | 0.6636 | 0.8818 | +0.2182 |
| Hit@10 | 0.7455 | 0.9636 | +0.2182 |
| MRR | 0.5015 | 0.6829 | +0.1814 |
| nDCG@10 | 0.5607 | 0.7515 | +0.1909 |

Retrieval latency (p50 / p95 / p99): 18.48 / 24.36 / 43.68 ms dense,
24.41 / 33.0 / 46.33 ms hybrid.

The comparison changes two things at once: hybrid adds the BM25 arm and also
draws from a 50-chunk dense pool, where dense-only draws 10. The separate effect
of each was not isolated.

### Abstention

The confidence threshold (0.32) was fitted on a calibration split and applied
unchanged to held-out questions: **19 of 21 out-of-scope questions
(90.5%) were declined**. This is a small sample of easy negatives; see
the limitations below.

### Question-set filtering

153 candidate in-scope questions were generated and 110 kept, so 43 (28%) were
rejected by the degeneracy filters. Filter trips total 44 because one candidate
tripped two filters.

### Reproduce

```bash
export GROQ_API_KEY=...            # PowerShell: $env:GROQ_API_KEY="..."
docker compose up -d db
python scripts/ingest.py --reset
python scripts/run_eval.py
```

### Corpus and tests

Measured on 2026-08-01 on Windows 10 with Python 3.14.2.

Corpus and ingestion, from `results/ingest_stats.json`, produced by
`python scripts/ingest.py --reset` against
`postgres+pgvector` (`pgvector/pgvector:pg16`) using
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions):

| Quantity | Measured value |
| --- | --- |
| Documents downloaded from arXiv | 70 |
| Documents ingested (0 skipped) | 70 |
| Pages extracted | 1030 |
| Chunks indexed | 4661 |
| Chunk window / overlap | 160 / 32 whitespace tokens |
| Embedding time for the corpus | 171.69 s |
| Total ingestion time | 234.31 s |
| Corpus size on disk | 151.4 MB |

The same pipeline was run against the SQLite backend on a 6-document subset and
produced 67 pages and 325 chunks with no skips, confirming both backends work
through the identical interface.

Test suite: 106 tests, all passing, in 13.75 s. The 24 store-contract tests run
twice, once against SQLite and once against the live pgvector container.

### Not measured

Citation precision, unsupported-claim rate with and without grounding, the
in-scope answer rate and end-to-end latency. The recorded run used a generation
sample of 0 questions because of hosted LLM token limits, so those fields in
`evaluation.json` are empty placeholders, not measured zeros. The code paths are
implemented and unit-tested.

## Evaluation methodology and limitations

Read this before believing any number this repo produces.

### How the question set is built

`campuscopilot/eval/build_questions.py` samples chunks stratified across the
five synthetic courses, keeps only prose-like chunks, and asks the LLM to write
one question answerable only from that chunk. The sampled chunk and its page
become the gold label. At most three questions come from any single document.

This means **the ground-truth set is LLM-generated from the source chunk**, and
that introduces real bias:

- The question is written while looking at the answer passage, so it tends to
  reuse that passage's vocabulary. Retrieval scores are therefore optimistic
  relative to questions a student would actually type.
- Only one chunk is marked relevant. If another chunk in the corpus answers the
  question equally well, retrieving it counts as a miss, which pushes scores
  down. The two biases work in opposite directions and do not cancel in any
  quantified way.
- Question quality is bounded by the generating model, and the generating model
  and the answering model are the same family, which can flatter the system.

### Degeneracy filters

Candidates are dropped when they trip any of these programmatic checks:

| Filter | Rule |
| --- | --- |
| `too_short` / `too_long` | fewer than 6 or more than 60 content tokens |
| `not_a_question` | no question mark |
| `deictic_reference` | matches patterns like "this paper", "the passage", "according to the text" - such questions are not answerable standalone |
| `verbatim_chunk_ngram` | shares an 8-word verbatim sequence with the gold chunk, which would make retrieval trivial string matching |
| `title_leakage` | shares a 4-word verbatim sequence with the document title, which turns retrieval into title lookup |
| `answer_leakage` | shares a 6-word verbatim sequence with the model's own reference answer |
| `duplicate` | normalised question already present |

Leakage checks compare raw word sequences with stopwords kept. An earlier
version stripped stopwords first, which let a title like "Attention Is All You
Need" collapse to two tokens and slip through; `test_eval.py` has a regression
test for that.

These filters reduce but do not eliminate the vocabulary-overlap bias. A
question can still paraphrase the chunk closely while sharing no 8-word span.

### How grounding is verified

Citation checking is **programmatic, not LLM-as-judge**. For each sentence that
carries a citation, the harness resolves the cited filename to a document,
fetches the real text of the cited page from the `pages` table, and computes
the fraction of the sentence's content tokens that appear on that page. A
citation is:

- *resolved* when the file and page actually exist in the corpus;
- *supported* when it is resolved and that overlap is at least 0.35.

Citation precision is supported citations divided by total citations. A
sentence counts as an unsupported claim when it is substantive (at least four
content tokens) and either carries no citation or has no supported citation.

The 0.35 overlap threshold is a judgement call, not a calibrated value. It is
strict enough to reject a citation pointing at an unrelated page and loose
enough to accept honest paraphrase, but a different threshold would move the
citation-precision number. Lexical overlap also cannot detect a claim that
paraphrases the cited page while contradicting it. This method measures
*attribution correctness*, not factual truth.

### How abstention is measured

Confidence is computed from the retrieved evidence, not from anything the model
says about itself: 0.7 times the cosine similarity between the query and the
best of the top three chunks, plus 0.3 times their content-token overlap. The
decision threshold is fitted on a calibration split by maximising balanced
accuracy between answering in-scope questions and abstaining on out-of-scope
ones, then applied unchanged to a disjoint test split.

Out-of-scope questions are LLM-generated from eight domains the corpus provably
does not cover (medieval agriculture, cricket scoring, wine law and similar).
Because those domains are lexically very far from machine learning, this
measures abstention on *easy* negatives. It says nothing about the harder and
more realistic case of a plausible-sounding machine learning question the
corpus happens not to answer. Treat the abstention number as an upper bound.

### Other limitations

- The corpus is 70 papers from five arXiv topic queries. Courses and semesters
  are synthetic labels attached at download time, not real curriculum data.
- "Token" in the chunker means a whitespace-delimited word. The 160-word window
  was chosen to stay inside the 256 word-piece input limit of all-MiniLM-L6-v2
  so embeddings are not silently truncated.
- Latency is wall-clock time from a single machine against a hosted LLM API and
  mixes network variance into the percentiles. Retrieval-only latency is
  reported separately because it is the part this repo actually controls.
- pypdf text extraction is imperfect on equations and multi-column layouts.
  Some chunks contain garbled mathematical notation, which affects both
  retrieval and the questions generated from those chunks.

## Repository layout

```
campuscopilot/
  _platform.py          Windows/pyarrow import-order workaround
  config.py             environment-driven configuration
  logging_setup.py      structured JSON logging
  ingest/               pypdf extraction, page-aware chunking, pipeline
  embed/                sentence-transformers embedder, TF-IDF+SVD fallback
  store/                Store protocol, PostgresStore, SqliteStore, factory
  rag/                  BM25, retriever with RRF, citations, confidence,
                        tools, agent
  llm/                  Groq client with 429 backoff
  api/                  FastAPI application
  eval/                 question builder, metrics, calibration, harness,
                        summary renderer
scripts/                fetch_corpus, ingest, run_eval, smoke_search
tests/                  106 tests, no network access required
data/manifest.json      committed: title, source URL, course, semester per PDF
results/                measured outputs
```

`data/corpus/` holds the PDF binaries and is gitignored because it is about
150 MB. `data/manifest.json` and `scripts/fetch_corpus.py` are committed, so
the corpus can be re-downloaded reproducibly.

## Configuration

All settings are environment variables with defaults in
`campuscopilot/config.py`; see `.env.example` for the full list. The most
important ones:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | unset | required for generation; never commit it |
| `CC_STORE_BACKEND` | `postgres` | `postgres` or `sqlite` |
| `CC_PG_DSN` | `postgresql://campus:campus@localhost:55432/campuscopilot` | Postgres connection |
| `CC_CHUNK_TOKENS` / `CC_CHUNK_OVERLAP` | `160` / `32` | chunk window |
| `CC_TOP_K` / `CC_CANDIDATE_K` | `10` / `50` | final and pre-rerank pool sizes |
| `CC_RERANK` | `true` | enable BM25+dense RRF fusion |
| `CC_GROUNDING` | `true` | enforce strict citation prompt and abstain gate |
| `CC_ABSTAIN_THRESHOLD` | `0.35` | overridden by the calibrated value |

## Tests

```bash
python -m pytest
```

106 tests covering chunking and page mapping, both store backends against the
same contract, retrieval ranking and metadata filtering, BM25 scoring, citation
parsing and verification, abstain behaviour, LLM-outage degradation, session
memory, evaluation metrics and the question-set degeneracy filters. The LLM is
stubbed everywhere, so the suite needs no network and no API key.

Postgres tests create and use a separate `campuscopilot_test` database, so
running the suite never touches ingested data. They skip automatically if no
pgvector instance is reachable.

## Known issues

- On Windows with Python 3.14, importing `sentence_transformers` late in a
  process that has already loaded psycopg or parsed PDFs causes a hard access
  violation inside pyarrow's native import. `campuscopilot/_platform.py`
  documents this and every entry point preloads the embedding stack first.
- The `all-MiniLM-L6-v2` download requires network access on first run. The
  Dockerfile bakes it into the image so containers do not need it at runtime.
- No GitHub Actions workflow is included.
