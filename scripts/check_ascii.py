"""Fail if any tracked text file contains non-ASCII characters."""

from __future__ import annotations

import sys
from pathlib import Path

SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".ini", ".example", ""}
SKIP_DIRS = {".git", "__pycache__", "data", ".pytest_cache", ".venv", "node_modules"}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    problems: list[str] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix not in SUFFIXES and path.name not in {"Dockerfile", ".gitignore"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for col, char in enumerate(line, start=1):
                if ord(char) > 127:
                    problems.append(
                        f"{path.relative_to(root)}:{lineno}:{col} "
                        f"U+{ord(char):04X} {char!r}"
                    )

    if problems:
        print(f"Found {len(problems)} non-ASCII characters:")
        for problem in problems[:60]:
            print("  " + problem)
        return 1

    print("All checked files are pure ASCII.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
