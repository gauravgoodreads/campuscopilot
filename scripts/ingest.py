"""Ingest the downloaded corpus into the configured store.

Usage:
    python scripts/ingest.py --reset
    CC_STORE_BACKEND=sqlite python scripts/ingest.py --reset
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
from campuscopilot.ingest.pipeline import ingest_corpus  # noqa: E402
from campuscopilot.logging_setup import setup_logging  # noqa: E402
from campuscopilot.store.factory import build_store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop existing tables first")
    parser.add_argument("--limit", type=int, default=None, help="ingest only N documents")
    parser.add_argument(
        "--stats-out", default="results/ingest_stats.json", help="where to write real counts"
    )
    args = parser.parse_args()

    cfg = get_config()
    setup_logging(cfg.log_level)

    store = build_store(cfg)
    if args.reset:
        store.reset()

    stats = ingest_corpus(store, cfg, limit=args.limit)
    stats["documents_in_store"] = store.count_documents()
    stats["chunks_in_store"] = store.count_chunks()

    out = Path(args.stats_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=True))
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
