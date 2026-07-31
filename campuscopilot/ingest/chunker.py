"""Page-aware sliding-window chunking.

Chunks are built over a single token stream spanning the whole document, where
every token remembers which page it came from. A chunk that straddles a page
break therefore records an honest `page_start` / `page_end` range instead of
being attributed to just one page.

"Token" here means a whitespace-delimited word, which is a cheap and stable
proxy. The default window (160 words) stays comfortably inside the 256
word-piece input limit of all-MiniLM-L6-v2 so that embeddings are not silently
truncated.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pdf import Page


@dataclass
class Chunk:
    """A retrievable unit of text with page provenance."""

    chunk_index: int
    text: str
    page_start: int
    page_end: int
    token_count: int


def _tokens_with_pages(pages: list[Page]) -> list[tuple[str, int]]:
    """Flatten pages into [(token, page_number), ...]."""
    stream: list[tuple[str, int]] = []
    for page in pages:
        for token in page.text.split():
            stream.append((token, page.page_number))
    return stream


def chunk_pages(
    pages: list[Page],
    chunk_tokens: int = 160,
    overlap: int = 32,
    min_chunk_tokens: int = 30,
) -> list[Chunk]:
    """Split pages into overlapping chunks.

    Args:
        pages: extracted pages, in order.
        chunk_tokens: window size in whitespace tokens.
        overlap: how many tokens each window shares with the previous one.
        min_chunk_tokens: drop trailing fragments shorter than this, unless the
            document produced no other chunk.

    Raises:
        ValueError: if the window/overlap combination would not advance.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= chunk_tokens:
        raise ValueError("overlap must be smaller than chunk_tokens")

    stream = _tokens_with_pages(pages)
    if not stream:
        return []

    step = chunk_tokens - overlap
    chunks: list[Chunk] = []
    start = 0
    index = 0

    while start < len(stream):
        window = stream[start : start + chunk_tokens]
        text = " ".join(token for token, _ in window)
        page_numbers = [page for _, page in window]

        is_last = start + chunk_tokens >= len(stream)
        if len(window) >= min_chunk_tokens or (is_last and not chunks):
            chunks.append(
                Chunk(
                    chunk_index=index,
                    text=text,
                    page_start=min(page_numbers),
                    page_end=max(page_numbers),
                    token_count=len(window),
                )
            )
            index += 1

        if is_last:
            break
        start += step

    return chunks
