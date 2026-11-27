"""Open a run bundle (directory or zip) and read its manifest and tables."""

from __future__ import annotations

import json
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mmrag.export.schema import MANIFEST


class BundleError(ValueError):
    """The path is not a readable run bundle."""


@dataclass(frozen=True)
class Bundle:
    root: Path

    def manifest(self) -> dict[str, Any]:
        path = self.root / MANIFEST
        if not path.is_file():
            raise BundleError(f"{MANIFEST} not found in {self.root}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise BundleError(f"{MANIFEST} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise BundleError(f"{MANIFEST} must contain a JSON object")
        return data  # pyright: ignore[reportUnknownVariableType]

    def has(self, name: str) -> bool:
        return (self.root / name).is_file()

    def table(self, name: str) -> pa.Table:
        try:
            return pq.read_table(self.root / name)
        except (OSError, pa.ArrowException) as exc:
            raise BundleError(f"cannot read {name}: {exc}") from exc


def _find_root(extracted: Path) -> Path:
    if (extracted / MANIFEST).is_file():
        return extracted
    inner = [p for p in extracted.iterdir() if p.is_dir() and (p / MANIFEST).is_file()]
    if len(inner) == 1:
        return inner[0]
    raise BundleError(f"{MANIFEST} not found in the archive")


@contextmanager
def open_bundle(path: str | Path) -> Iterator[Bundle]:
    """Yield a `Bundle` for a directory, or for a zip extracted to a temporary directory."""
    p = Path(path)
    if p.is_dir():
        yield Bundle(_find_root(p))
        return
    if not p.is_file() or not zipfile.is_zipfile(p):
        raise BundleError(f"{p} is neither a bundle directory nor a zip archive")
    with tempfile.TemporaryDirectory(prefix="mmrag-bundle-") as tmp:
        with zipfile.ZipFile(p) as zf:
            zf.extractall(tmp)  # extractall drops absolute paths and `..` components
        yield Bundle(_find_root(Path(tmp)))
