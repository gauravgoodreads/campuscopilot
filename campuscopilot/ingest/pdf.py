"""PDF text extraction that preserves page numbers."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

log = logging.getLogger(__name__)


@dataclass
class Page:
    """One extracted PDF page. `page_number` is 1-based, as printed."""

    page_number: int
    text: str


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u2212": "-",
    "\u00a0": " ",
}


def normalise_text(text: str) -> str:
    """Clean extracted text and force it into plain ASCII.

    Academic PDFs are full of ligatures, smart quotes and maths glyphs. We map
    the common ones, drop the rest, and repair words hyphenated across lines.
    """
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)

    # Join words split across a line break: "represen-\ntation" -> "representation".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    # Strip NUL and other control bytes; Postgres text columns reject 0x00.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[Page]:
    """Extract every page of a PDF, keeping 1-based page numbers intact.

    Pages that fail to parse are kept as empty strings so that page numbering
    never silently shifts.
    """
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages: list[Page] = []
    for index, raw_page in enumerate(reader.pages, start=1):
        try:
            text = raw_page.extract_text() or ""
        except Exception as exc:  # pypdf raises a wide variety of parse errors
            log.warning(
                "page extraction failed", extra={"pdf": path.name, "page": index, "error": str(exc)}
            )
            text = ""
        pages.append(Page(page_number=index, text=normalise_text(text)))
    return pages
