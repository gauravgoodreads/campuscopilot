"""End-to-end ingestion: PDF -> pages -> chunks -> embeddings -> store."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from ..config import Config, get_config
from ..embed.embedder import Embedder, TfidfSvdEmbedder, build_embedder
from ..store.base import ChunkRecord, DocumentRecord, PageRecord, Store
from .chunker import chunk_pages
from .pdf import extract_pages

log = logging.getLogger(__name__)


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Stable chunk id so re-ingestion is idempotent."""
    digest = hashlib.sha1(f"{doc_id}:{chunk_index}".encode("ascii", "ignore")).hexdigest()[:16]
    return f"{digest}"


def load_manifest(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ingest_corpus(
    store: Store,
    config: Config | None = None,
    embedder: Embedder | None = None,
    limit: int | None = None,
) -> dict:
    """Ingest every document listed in the manifest.

    Returns a stats dict with the real document/chunk/page counts achieved.
    """
    cfg = config or get_config()
    manifest = load_manifest(cfg.manifest_path)
    if limit:
        manifest = manifest[:limit]

    corpus_dir = Path(cfg.corpus_dir)
    started = time.time()

    # Pass 1: parse and chunk everything (needed up front so the TF-IDF
    # fallback can be fitted on the full corpus before encoding).
    parsed: list[tuple[dict, list, list]] = []
    skipped: list[dict] = []
    for record in manifest:
        pdf_path = corpus_dir / record["filename"]
        if not pdf_path.exists():
            skipped.append({"filename": record["filename"], "reason": "missing file"})
            continue
        try:
            pages = extract_pages(pdf_path)
        except Exception as exc:
            log.warning("parse failed", extra={"pdf": record["filename"], "error": str(exc)})
            skipped.append({"filename": record["filename"], "reason": f"parse error: {exc}"})
            continue

        chunks = chunk_pages(
            pages,
            chunk_tokens=cfg.chunk_tokens,
            overlap=cfg.chunk_overlap,
            min_chunk_tokens=cfg.min_chunk_tokens,
        )
        if not chunks:
            skipped.append({"filename": record["filename"], "reason": "no extractable text"})
            continue
        parsed.append((record, pages, chunks))

    all_texts = [c.text for _, _, chunks in parsed for c in chunks]
    log.info(
        "parsed corpus",
        extra={"documents": len(parsed), "chunks": len(all_texts), "skipped": len(skipped)},
    )

    if embedder is None:
        embedder = build_embedder(
            cfg.embedding_backend, cfg.embedding_model, cfg.embedding_batch_size
        )
    if isinstance(embedder, TfidfSvdEmbedder):
        embedder.fit(all_texts)

    store.init_schema(embedder.dim)

    # Pass 2: embed and write.
    total_chunks = 0
    total_pages = 0
    embed_started = time.time()
    for record, pages, chunks in parsed:
        doc_id = record["doc_id"]
        store.add_document(
            DocumentRecord(
                doc_id=doc_id,
                title=record["title"],
                filename=record["filename"],
                source_url=record["source_url"],
                course=record["course"],
                semester=record["semester"],
                n_pages=len(pages),
                metadata={
                    "arxiv_id": record.get("arxiv_id", ""),
                    "authors": record.get("authors", []),
                    "published": record.get("published", ""),
                },
            )
        )
        store.add_pages(
            [PageRecord(doc_id=doc_id, page_number=p.page_number, text=p.text) for p in pages]
        )
        total_pages += len(pages)

        vectors = embedder.encode([c.text for c in chunks])
        store.add_chunks(
            [
                ChunkRecord(
                    chunk_id=make_chunk_id(doc_id, c.chunk_index),
                    doc_id=doc_id,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    token_count=c.token_count,
                )
                for c in chunks
            ],
            vectors,
        )
        total_chunks += len(chunks)
        log.info(
            "ingested document",
            extra={"doc_id": doc_id, "pages": len(pages), "chunks": len(chunks)},
        )

    store.build_index()

    stats = {
        "documents_ingested": len(parsed),
        "documents_skipped": len(skipped),
        "skipped_detail": skipped,
        "pages": total_pages,
        "chunks": total_chunks,
        "embedding_model": embedder.name,
        "embedding_dim": embedder.dim,
        "store_backend": store.backend_name,
        "chunk_tokens": cfg.chunk_tokens,
        "chunk_overlap": cfg.chunk_overlap,
        "embed_seconds": round(time.time() - embed_started, 2),
        "total_seconds": round(time.time() - started, 2),
    }
    log.info("ingestion complete", extra=stats)
    return stats
