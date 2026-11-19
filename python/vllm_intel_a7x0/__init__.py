"""Intel Arc A7X0 (Arc A770 / A750, ACM-G10 / DG2) accelerator for vLLM."""

from pathlib import Path


def get_version() -> str:
    version_file = Path(__file__).resolve().parents[2] / "VERSION"
    if version_file.is_file():
        return version_file.read_text(encoding="utf-8").strip()
    return "0.100.2"


__version__ = get_version()
