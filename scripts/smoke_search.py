"""Quick manual sanity check of the retrieval path against the live store."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campuscopilot._platform import preload_embedding_runtime  # noqa: E402

# Must run before pypdf or psycopg load their native extensions.
preload_embedding_runtime()

from campuscopilot.config import get_config  # noqa: E402
from campuscopilot.embed.embedder import build_embedder  # noqa: E402
from campuscopilot.rag.retriever import Retriever  # noqa: E402
from campuscopilot.store.factory import build_store  # noqa: E402

QUERIES = [
    "what is multi head self attention",
    "how does post training quantization reduce model size",
    "off policy reinforcement learning without exploration",
]


def main() -> int:
    cfg = get_config()
    store = build_store(cfg)
    embedder = build_embedder(cfg.embedding_backend, cfg.embedding_model)
    retriever = Retriever(store, embedder, cfg)

    print(f"backend={store.backend_name} docs={store.count_documents()} "
          f"chunks={store.count_chunks()} embedder={embedder.name}")

    for query in QUERIES:
        for rerank in (False, True):
            result = retriever.retrieve(query, top_k=3, rerank=rerank)
            print(f"\n[{result.mode}] {query}  ({result.latency_ms:.0f} ms)")
            for hit in result.hits:
                print(f"   {hit.rank}. {hit.citation()} score={hit.score:.4f} "
                      f"{hit.text[:90]}...")

    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
