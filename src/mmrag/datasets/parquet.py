"""Parquet helpers: table discovery, bounded-memory row iteration, image/JSON value handling."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from mmrag.datasets.model import DatasetLoadError, MissingTableError

BATCH_ROWS = 32


def table_files(root: Path, table: str) -> list[Path]:
    """`<root>/<table>.parquet` or every `<root>/<table>/*.parquet` (sorted)."""
    single = root / f"{table}.parquet"
    if single.is_file():
        return [single]
    folder = root / table
    files = sorted(folder.glob("*.parquet")) if folder.is_dir() else []
    if not files:
        raise MissingTableError(f"missing table {table!r} under {root}")
    return files


def column_names(files: Sequence[Path]) -> list[str]:
    return list(pq.ParquetFile(files[0]).schema_arrow.names)


def iter_rows(
    files: Sequence[Path], columns: Sequence[str] | None = None, batch_rows: int = BATCH_ROWS
) -> Iterator[dict[str, Any]]:
    for file in files:
        pf = pq.ParquetFile(file)
        for batch in pf.iter_batches(
            batch_size=batch_rows, columns=list(columns) if columns else None
        ):
            yield from batch.to_pylist()


def image_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, dict):  # Hugging Face Image feature: {bytes, path}
        return value.get("bytes")
    if isinstance(value, bytes):
        return value
    raise DatasetLoadError(f"unsupported image value of type {type(value).__name__}")


def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the image header, without decoding pixels."""
    with Image.open(io.BytesIO(data)) as im:
        return im.size


def verify_image(data: bytes) -> tuple[int, int]:
    """Fully check that the bytes decode; returns (width, height). Raises on failure."""
    with Image.open(io.BytesIO(data)) as im:
        size = im.size
        if im.format == "PNG":
            im.verify()
        else:
            im.load()
    return size


def json_value(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value) if value else {}
    return value if value is not None else {}
