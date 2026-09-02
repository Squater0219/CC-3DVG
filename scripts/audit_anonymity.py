#!/usr/bin/env python3
"""Fail if submission files contain common machine-local or identity leaks."""

from __future__ import annotations

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP = {Path(__file__).resolve(), PROJECT_ROOT / "README.md"}
SUFFIXES = {".py", ".sh", ".md", ".json", ".yml", ".yaml", ".txt"}
# Built by fragments so the scanner does not report its own signatures.
PATTERNS = {
    "absolute local path": re.compile("/" + "(?:home|Users|SSD[0-9]*)/"),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "private IPv4": re.compile(r"\b(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)\d{1,3}\.\d{1,3}\b"),
    "tracking directory": re.compile("wa" + "ndb", re.IGNORECASE),
}


def main() -> None:
    leaks = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES or path.resolve() in SKIP:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line_number, line in enumerate(text.splitlines(), 1):
            for label, pattern in PATTERNS.items():
                if pattern.search(line):
                    leaks.append((path.relative_to(PROJECT_ROOT), line_number, label))
    if leaks:
        for path, line, label in leaks:
            print(f"{path}:{line}: {label}")
        raise SystemExit(f"anonymity audit failed with {len(leaks)} finding(s)")
    print("Anonymous-package audit PASS")


if __name__ == "__main__":
    main()

