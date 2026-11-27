"""mmrag: local, reproducible benchmark for multimodal RAG retrieval."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mmrag")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0+unknown"
