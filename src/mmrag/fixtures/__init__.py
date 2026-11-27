"""Bundled fixture datasets and a minimal local contract-v1 reader.

The reader understands exactly the on-disk layout the fixtures use (corpus/queries/qrels Parquet
files + a README.md dataset card with an `mmrag:` YAML block). WS-A's loader generalizes this to
Hugging Face sources, column mapping, and adapters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from mmrag.interfaces.types import (
    BBox,
    ContractTables,
    CorpusRow,
    DatasetCard,
    QrelRow,
    QueryRow,
)

FIXTURES_DIR = Path(__file__).resolve().parent

REQUIRED_COLUMNS: dict[str, set[str]] = {
    "corpus": {"corpus_id"},
    "queries": {"query_id"},
    "qrels": {"query_id", "corpus_id", "score"},
}


class ContractLoadError(ValueError):
    pass


def tiny_mm_path() -> Path:
    return FIXTURES_DIR / "tiny_mm"


def tiny_mm_defect_path(name: str) -> Path:
    path = FIXTURES_DIR / "tiny_mm_defects" / name
    if not path.is_dir():
        raise FileNotFoundError(f"no defect fixture named {name!r}")
    return path


def _read(path: Path, table: str) -> list[dict[str, Any]]:
    file = path / f"{table}.parquet"
    if not file.is_file():
        raise ContractLoadError(f"missing table {table!r} ({file})")
    t = pq.read_table(file)
    missing = REQUIRED_COLUMNS[table] - set(t.column_names)
    if missing:
        raise ContractLoadError(f"table {table!r} is missing required columns {sorted(missing)}")
    return t.to_pylist()


def read_card(path: Path) -> DatasetCard:
    readme = path / "README.md"
    if not readme.is_file():
        raise ContractLoadError(f"missing dataset card {readme}")
    text = readme.read_text()
    if not text.startswith("---"):
        raise ContractLoadError("dataset card has no YAML front matter")
    front = yaml.safe_load(text.split("---", 2)[1]) or {}
    block = front.get("mmrag")
    if not isinstance(block, dict):
        raise ContractLoadError("dataset card has no `mmrag:` block")
    return DatasetCard(
        contract_version=int(block.get("contract_version", 0)),
        license=block.get("license"),
        work_type=block.get("work_type"),
        modalities=tuple(block.get("modalities") or ()),
        description=block.get("description"),
        bbox_format=block.get("bbox_format", "xyxy_norm"),
    )


def _image_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("bytes")  # Hugging Face Image feature: {bytes, path}
    if isinstance(value, bytes):
        return value
    raise ContractLoadError(f"unsupported image value of type {type(value).__name__}")


def _bboxes(value: Any) -> tuple[BBox, ...] | None:
    if not value:
        return None
    return tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in value)


def load_contract_dir(path: Path | str) -> ContractTables:
    path = Path(path)
    card = read_card(path)
    corpus = [
        CorpusRow(
            corpus_id=str(r["corpus_id"]),
            text=r.get("text"),
            image=_image_bytes(r.get("image")),
            doc_id=r.get("doc_id"),
            page_no=r.get("page_no"),
            title=r.get("title"),
            metadata=json.loads(r["metadata"]) if r.get("metadata") else {},
        )
        for r in _read(path, "corpus")
    ]
    queries = [
        QueryRow(
            query_id=str(r["query_id"]),
            text=r.get("text"),
            image=_image_bytes(r.get("image")),
            answer=r.get("answer"),
            tags=tuple(r.get("tags") or ()),
            language=r.get("language"),
        )
        for r in _read(path, "queries")
    ]
    qrels = [
        QrelRow(
            query_id=str(r["query_id"]),
            corpus_id=str(r["corpus_id"]),
            score=int(r["score"]),
            bboxes=_bboxes(r.get("bboxes")),
            char_start=r.get("char_start"),
            char_end=r.get("char_end"),
        )
        for r in _read(path, "qrels")
    ]
    return ContractTables(card=card, corpus=corpus, queries=queries, qrels=qrels)


def load_tiny_mm() -> ContractTables:
    return load_contract_dir(tiny_mm_path())
