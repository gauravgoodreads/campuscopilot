"""Download a real open-access academic PDF corpus from arXiv.

Papers are discovered through the public arXiv Atom API (no hardcoded IDs), so
re-running this script reproduces an equivalent corpus. Each paper is tagged
with a synthetic course code and semester to model coursework organisation.

Usage:
    python scripts/fetch_corpus.py --target-per-course 14
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}"

USER_AGENT = (
    "CampusCopilot/0.1 (academic RAG coursework prototype; "
    "contact: campuscopilot-dev@example.com)"
)

# Synthetic course catalogue. Each entry maps a coherent ML/NLP topic to an
# arXiv API search query, a course code and the semester it is taught in.
COURSES = [
    {
        "course": "CS6741-Neural-Language-Models",
        "semester": "Fall2024",
        "query": 'cat:cs.CL AND (abs:"transformer" OR abs:"language model")',
    },
    {
        "course": "CS6890-Information-Retrieval",
        "semester": "Fall2024",
        "query": 'cat:cs.IR AND (abs:"dense retrieval" OR abs:"retrieval augmented" '
        'OR abs:"passage ranking")',
    },
    {
        "course": "CS7015-Deep-Learning",
        "semester": "Spring2025",
        "query": 'cat:cs.LG AND (abs:"deep neural network" OR abs:"representation learning")',
    },
    {
        "course": "CS7180-Efficient-ML-Systems",
        "semester": "Spring2025",
        "query": 'cat:cs.LG AND (abs:"quantization" OR abs:"model compression" '
        'OR abs:"efficient inference")',
    },
    {
        "course": "CS6320-Reinforcement-Learning",
        "semester": "Fall2025",
        "query": 'cat:cs.LG AND (abs:"reinforcement learning" AND abs:"policy")',
    },
]

ATOM = "{http://www.w3.org/2005/Atom}"


def slugify(text: str, max_len: int = 70) -> str:
    """Turn a paper title into a safe ASCII filename stem."""
    text = text.replace("\n", " ")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "untitled"


def search_arxiv(client: httpx.Client, query: str, max_results: int) -> list[dict]:
    """Query the arXiv Atom API and return parsed entry metadata."""
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = client.get(ARXIV_API, params=params, timeout=60.0)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    entries = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", default="")
        title = (entry.findtext(f"{ATOM}title", default="") or "").strip()
        summary = (entry.findtext(f"{ATOM}summary", default="") or "").strip()
        published = entry.findtext(f"{ATOM}published", default="")
        # id looks like http://arxiv.org/abs/1706.03762v7
        match = re.search(r"arxiv\.org/abs/(.+)$", raw_id)
        if not match or not title:
            continue
        authors = [
            (a.findtext(f"{ATOM}name") or "").strip()
            for a in entry.findall(f"{ATOM}author")
        ]
        entries.append(
            {
                "arxiv_id": match.group(1),
                "title": " ".join(title.split()),
                "abstract": " ".join(summary.split()),
                "published": published,
                "authors": authors[:8],
            }
        )
    return entries


def download_pdf(client: httpx.Client, arxiv_id: str, dest: Path) -> bool:
    """Download one PDF. Returns True when a usable file lands on disk."""
    url = ARXIV_PDF.format(arxiv_id=arxiv_id)
    try:
        resp = client.get(url, timeout=120.0, follow_redirects=True)
    except httpx.HTTPError as exc:
        print(f"  ! network error for {arxiv_id}: {exc}", file=sys.stderr)
        return False

    if resp.status_code != 200:
        print(f"  ! HTTP {resp.status_code} for {arxiv_id}", file=sys.stderr)
        return False

    content = resp.content
    # arXiv occasionally returns an HTML holding page instead of the PDF.
    if not content.startswith(b"%PDF"):
        print(f"  ! not a PDF payload for {arxiv_id}", file=sys.stderr)
        return False
    if len(content) < 20_000:
        print(f"  ! suspiciously small PDF for {arxiv_id}", file=sys.stderr)
        return False

    dest.write_bytes(content)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-per-course",
        type=int,
        default=14,
        help="how many PDFs to successfully download per course",
    )
    parser.add_argument(
        "--out-dir",
        default="data/corpus",
        help="directory to store downloaded PDFs",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifest.json",
        help="path of the manifest to write",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=3.5,
        help="seconds to sleep between PDF downloads (be polite)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[rec["arxiv_id"]] = rec

    headers = {"User-Agent": USER_AGENT}
    records: list[dict] = []
    seen_ids: set[str] = set()

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for course in COURSES:
            print(f"\n=== {course['course']} ({course['semester']}) ===")
            # Over-fetch candidates so failed downloads can be replaced.
            candidates = search_arxiv(
                client, course["query"], max_results=args.target_per_course * 3
            )
            print(f"  {len(candidates)} candidates from arXiv API")
            time.sleep(args.sleep)

            got = 0
            for cand in candidates:
                if got >= args.target_per_course:
                    break
                base_id = cand["arxiv_id"].split("v")[0]
                if base_id in seen_ids:
                    continue

                stem = slugify(cand["title"])
                filename = f"{stem}.pdf"
                dest = out_dir / filename
                # Avoid filename collisions across courses.
                if dest.exists() and base_id not in existing:
                    filename = f"{stem}_{base_id.replace('/', '_')}.pdf"
                    dest = out_dir / filename

                if dest.exists() and dest.stat().st_size > 20_000:
                    print(f"  = cached {filename}")
                else:
                    print(f"  > {cand['arxiv_id']} {cand['title'][:60]}")
                    ok = download_pdf(client, cand["arxiv_id"], dest)
                    time.sleep(args.sleep)
                    if not ok:
                        continue

                seen_ids.add(base_id)
                got += 1
                records.append(
                    {
                        "doc_id": dest.stem,
                        "filename": filename,
                        "title": cand["title"],
                        "arxiv_id": cand["arxiv_id"],
                        "source_url": ARXIV_PDF.format(arxiv_id=cand["arxiv_id"]),
                        "abs_url": f"https://arxiv.org/abs/{cand['arxiv_id']}",
                        "authors": cand["authors"],
                        "published": cand["published"],
                        "course": course["course"],
                        "semester": course["semester"],
                        "bytes": dest.stat().st_size,
                    }
                )
            print(f"  -> {got}/{args.target_per_course} for this course")

    manifest_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    total_mb = sum(r["bytes"] for r in records) / 1_000_000
    print(f"\nWrote {manifest_path} with {len(records)} documents ({total_mb:.1f} MB)")
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
