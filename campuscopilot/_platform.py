"""Platform workarounds.

On Windows with Python 3.14 we observed a hard access violation (0xC0000005)
when `sentence_transformers` is imported late in a process that has already
loaded other native extensions (libpq via psycopg, or pypdf after parsing a
batch of PDFs). The faulting frame is always the `pyarrow` native import,
which sentence_transformers pulls in transitively via `datasets`.

Importing the embedding stack first, before any other native library has
loaded, avoids the fault. `preload_embedding_runtime` is therefore called at
the top of every entry point (the scripts and the API module) and again
defensively in PostgresStore.__init__. It is a no-op when
sentence_transformers is not installed, and free after the first call because
Python caches modules.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_preloaded = False


def preload_embedding_runtime() -> bool:
    """Import sentence_transformers early. Returns True if it is available."""
    global _preloaded
    if _preloaded:
        return True
    try:
        import sentence_transformers  # noqa: F401
    except Exception as exc:
        log.debug("sentence_transformers not preloaded", extra={"error": str(exc)})
        return False
    _preloaded = True
    return True
