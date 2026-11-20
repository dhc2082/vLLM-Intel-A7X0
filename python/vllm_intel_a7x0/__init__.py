"""Intel Arc A7X0 (Arc A770 / A750, ACM-G10 / DG2) accelerator for vLLM."""

from pathlib import Path


def get_version() -> str:
    version_file = Path(__file__).resolve().parents[2] / "VERSION"
    if version_file.is_file():
        return version_file.read_text(encoding="utf-8").strip()
    try:
        from importlib.metadata import version

        return version("vllm-intel-a7x0")
    except Exception:
        return "0.101.6"


__version__ = get_version()
