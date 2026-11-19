#!/usr/bin/env python3
"""Version bump and changelog helper following agents.md rules.

Rule: advance the last decimal place by one (e.g. 0.100.0 -> 0.100.1,
0.100.9 -> 0.101.0, 1.100.9 -> 1.101.0).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT_DIR / "VERSION"
CHANGELOG_DIR = ROOT_DIR / "changlog"

VERSION_RE = re.compile(r"^(\d+)\.(\d{3})\.(\d)$")


def increment_version(version_str: str) -> str:
    match = VERSION_RE.match(version_str.strip())
    if not match:
        raise ValueError(
            f"Invalid version format '{version_str}'. Expected '<major>.<3-digits>.<1-digit>' (e.g. 0.100.0)."
        )
    major = int(match.group(1))
    mid = int(match.group(2))
    patch = int(match.group(3))

    patch += 1
    if patch >= 10:
        patch = 0
        mid += 1
        if mid >= 1000:
            mid = 0
            major += 1
    return f"{major}.{mid:03d}.{patch}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Advance VERSION and verify changlog/")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write incremented version back to VERSION",
    )
    parser.add_argument(
        "--next-only",
        action="store_true",
        help="Print the next version without modifying VERSION",
    )
    args = parser.parse_args()

    current = VERSION_FILE.read_text(encoding="utf-8").strip()
    nxt = increment_version(current)

    if args.next_only:
        print(nxt)
        return 0

    if args.apply:
        VERSION_FILE.write_text(f"{nxt}\n", encoding="utf-8")
        CHANGELOG_DIR.mkdir(parents=True, exist_ok=True)
        print(f"{current} -> {nxt}")
        return 0

    print(f"current={current} next={nxt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
