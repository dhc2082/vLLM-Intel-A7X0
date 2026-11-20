#!/usr/bin/env python3
"""Verify Monorepo integrity against UPSTREAM_VERSIONS.lock and agents.md rules."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import tomllib

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCK_FILE = ROOT_DIR / "UPSTREAM_VERSIONS.lock"
MAX_GITHUB_FILE_BYTES = 100 * 1024 * 1024
VERSION_PATTERN = re.compile(r"^\d+\.\d{3}\.\d$")


def _verify_repo_governance(errors: list[str]) -> None:
    gitignore = ROOT_DIR / ".gitignore"
    if not gitignore.is_file():
        errors.append("Missing .gitignore")
    else:
        first_rule = None
        for raw_line in gitignore.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped and not stripped.startswith("#"):
                first_rule = stripped
                break
        if first_rule != "*":
            errors.append(
                f".gitignore must start with whitelist '*' rule (found {first_rule!r})"
            )

    version_file = ROOT_DIR / "VERSION"
    if not version_file.is_file():
        errors.append("Missing VERSION file")
        return

    version = version_file.read_text(encoding="utf-8").strip()
    if not VERSION_PATTERN.match(version):
        errors.append(
            f"VERSION '{version}' does not match decimal carry format ^\\d+\\.\\d{{3}}\\.\\d$"
        )

    pyproject_file = ROOT_DIR / "pyproject.toml"
    if not pyproject_file.is_file():
        errors.append("Missing pyproject.toml")
    else:
        with pyproject_file.open("rb") as f:
            pyproject_data = tomllib.load(f)
        pkg_ver = pyproject_data.get("project", {}).get("version")
        if pkg_ver != version:
            errors.append(
                f"pyproject.toml version ({pkg_ver!r}) != VERSION ({version!r})"
            )

    init_file = ROOT_DIR / "python" / "vllm_intel_a7x0" / "__init__.py"
    if not init_file.is_file():
        errors.append("Missing python/vllm_intel_a7x0/__init__.py")
    else:
        init_text = init_file.read_text(encoding="utf-8")
        fallbacks = re.findall(r'["\'](\d+\.\d{3}\.\d)["\']', init_text)
        if not fallbacks:
            errors.append(
                "python/vllm_intel_a7x0/__init__.py missing fallback version literal"
            )
        elif any(v != version for v in fallbacks):
            errors.append(
                f"python/vllm_intel_a7x0/__init__.py fallback versions {fallbacks} != VERSION ({version!r})"
            )

    changelog_file = ROOT_DIR / "changlog" / f"{version}.md"
    if not changelog_file.is_file():
        errors.append(f"Missing changlog/{version}.md")
    elif not changelog_file.read_text(encoding="utf-8").strip():
        errors.append(f"changlog/{version}.md must not be empty")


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
    _verify_repo_governance(errors)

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
