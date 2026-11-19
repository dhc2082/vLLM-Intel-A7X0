#!/usr/bin/env python3
"""Verify Monorepo integrity against UPSTREAM_VERSIONS.lock and agents.md rules."""

from __future__ import annotations

from pathlib import Path
import sys
import tomllib

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCK_FILE = ROOT_DIR / "UPSTREAM_VERSIONS.lock"
MAX_GITHUB_FILE_BYTES = 100 * 1024 * 1024


def main() -> int:
    if not LOCK_FILE.is_file():
        print(f"ERROR: Missing {LOCK_FILE}", file=sys.stderr)
        return 1

    with LOCK_FILE.open("rb") as f:
        data = tomllib.load(f)

    upstreams = data.get("upstreams", {})
    if not upstreams:
        print("ERROR: No upstreams defined in UPSTREAM_VERSIONS.lock", file=sys.stderr)
        return 1

    errors: list[str] = []
    for name, info in upstreams.items():
        target = ROOT_DIR / info["target"]
        if not target.is_dir():
            errors.append(f"[{name}] Missing directory: {info['target']}")
            continue

        nested_git = target / ".git"
        if nested_git.exists():
            errors.append(f"[{name}] Nested .git found at {nested_git}")

        commit_marker = target / ".UPSTREAM_COMMIT"
        if not commit_marker.is_file():
            errors.append(f"[{name}] Missing {commit_marker}")
        else:
            actual = commit_marker.read_text(encoding="utf-8").strip()
            if actual != info["commit"]:
                errors.append(
                    f"[{name}] Commit mismatch: {actual} != {info['commit']}"
                )

        file_count = 0
        for p in target.rglob("*"):
            if p.is_file() and not p.is_symlink():
                file_count += 1
                size = p.stat().st_size
                if size >= MAX_GITHUB_FILE_BYTES:
                    errors.append(
                        f"[{name}] File exceeds 100MB GitHub limit: {p} ({size} bytes)"
                    )
        if file_count == 0:
            errors.append(f"[{name}] Directory has zero regular files: {target}")
        else:
            print(f"OK [{name}] -> {info['target']} ({file_count} files, commit={info['commit'][:12]})")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("Monorepo verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
