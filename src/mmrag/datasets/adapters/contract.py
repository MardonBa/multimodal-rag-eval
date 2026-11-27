"""Adapter for datasets that already follow contract v1 (Parquet tables + `mmrag:` card).

Supports `--map` column mapping (and a `mapping.yaml` next to the data) for datasets that
nearly fit, and `bbox_format` conversion (`xyxy_px`, `xywh_px` -> normalised xyxy).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mmrag.datasets.model import (
    ContractStream,
    DatasetLoadError,
    Labels,
    MissingCardError,
    MissingColumnError,
)
from mmrag.datasets.parquet import (
    column_names,
    image_bytes,
    image_size,
    iter_rows,
    json_value,
    table_files,
)
from mmrag.datasets.source import hub_sha, is_hf, parse_hf, resolve_source
from mmrag.interfaces.types import (
    BBox,
    ContractTables,
    CorpusRow,
    DatasetCard,
    QrelRow,
    QueryRow,
)

CONTRACT_VERSION = 1
TABLES = ("corpus", "queries", "qrels")
CONTRACT_COLUMNS: dict[str, tuple[str, ...]] = {
    "corpus": ("corpus_id", "text", "image", "doc_id", "page_no", "title", "metadata"),
    "queries": ("query_id", "text", "image", "answer", "tags", "language"),
    "qrels": ("query_id", "corpus_id", "score", "bboxes", "char_start", "char_end"),
}
REQUIRED: dict[str, tuple[str, ...]] = {
    "corpus": ("corpus_id",),
    "queries": ("query_id",),
    "qrels": ("query_id", "corpus_id", "score"),
}
BBOX_FORMATS = ("xyxy_norm", "xyxy_px", "xywh_px")


@dataclass
class ColumnMapping:
    """`per_table[table][contract_col] = source_col`, plus entries without a table prefix:
    `anywhere[contract_col]` lists candidate source columns tried against every table."""

    per_table: dict[str, dict[str, str]] = field(default_factory=lambda: {t: {} for t in TABLES})
    anywhere: dict[str, list[str]] = field(default_factory=dict)


def parse_column_map(raw: Mapping[str, str] | None, root: Path | None = None) -> ColumnMapping:
    """Merge `mapping.yaml` (under `root`) and `[table.]contract_col=source_col` entries.

    Entries are `contract_col=source_col` (DESIGN §3.2). For convenience a reversed entry whose
    key is not a contract column but whose value is one (`corpus.id=corpus_id`) is accepted.
    A key without a table prefix applies to every table that has that source column.
    """
    out = ColumnMapping()
    if root is not None and (root / "mapping.yaml").is_file():
        data = yaml.safe_load((root / "mapping.yaml").read_text()) or {}
        for table, cols in data.items():
            if table not in out.per_table or not isinstance(cols, dict):
                raise DatasetLoadError(f"mapping.yaml: unknown table {table!r}")
            out.per_table[table].update({str(k): str(v) for k, v in cols.items()})
    for key, value in (raw or {}).items():
        table, _, col = key.rpartition(".")
        if table and table not in out.per_table:
            raise DatasetLoadError(f"--map: unknown table {table!r} in {key!r}")
        tables = [table] if table else list(TABLES)
        contract_col, source_col = col, value
        if not any(col in CONTRACT_COLUMNS[t] for t in tables) and any(
            value in CONTRACT_COLUMNS[t] for t in tables
        ):
            contract_col, source_col = value, col
        if table:
            out.per_table[table][contract_col] = source_col
        else:
            out.anywhere.setdefault(contract_col, []).append(source_col)
    return out


def _resolve_columns(
    table: str, available: Sequence[str], mapping: ColumnMapping
) -> dict[str, str]:
    """contract column -> source column for the columns this table has."""
    out: dict[str, str] = {}
    explicit_map = mapping.per_table[table]
    for col in CONTRACT_COLUMNS[table]:
        explicit = explicit_map.get(col)
        if explicit is not None:
            if explicit not in available:
                raise MissingColumnError(
                    f"table {table!r}: mapped source column {explicit!r} for {col!r} not found"
                )
            out[col] = explicit
        elif col in available:
            out[col] = col
        else:
            found = [c for c in mapping.anywhere.get(col, []) if c in available]
            if found:
                out[col] = found[0]
    missing = [c for c in REQUIRED[table] if c not in out]
    if missing:
        raise MissingColumnError(f"table {table!r} is missing required columns {missing}")
    return out


def read_card_file(root: Path) -> DatasetCard:
    readme = root / "README.md"
    if not readme.is_file():
        raise MissingCardError(f"missing dataset card {readme}")
    text = readme.read_text()
    if not text.startswith("---"):
        raise MissingCardError("dataset card has no YAML front matter")
    front = yaml.safe_load(text.split("---", 2)[1]) or {}
    block = front.get("mmrag")
    if not isinstance(block, dict):
        raise MissingCardError("dataset card has no `mmrag:` block")
    fmt = block.get("bbox_format", "xyxy_norm")
    if fmt not in BBOX_FORMATS:
        raise DatasetLoadError(f"unknown bbox_format {fmt!r}")
    return DatasetCard(
        contract_version=int(block.get("contract_version", 0)),
        license=block.get("license"),
        work_type=block.get("work_type"),
        modalities=tuple(block.get("modalities") or ()),
        description=block.get("description"),
        bbox_format=fmt,
    )


def _convert_bbox(box: Sequence[float], fmt: str, size: tuple[int, int] | None) -> BBox:
    b = [float(v) for v in box]
    if len(b) != 4 or fmt == "xyxy_norm" or size is None:
        return (b[0], b[1], b[2], b[3]) if len(b) == 4 else tuple(b)  # type: ignore[return-value]
    w, h = size
    if fmt == "xywh_px":
        b = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    return (b[0] / w, b[1] / h, b[2] / w, b[3] / h)


class ContractAdapter:
    name = "contract"
    version = "1"

    def __init__(self, column_map: Mapping[str, str] | None = None) -> None:
        self._column_map = dict(column_map or {})

    @property
    def params(self) -> Mapping[str, Any]:
        return {"column_map": dict(sorted(self._column_map.items()))}

    def load(self, source: str, revision: str | None = None) -> ContractTables:
        return self.stream(source, revision).to_tables()

    def version_hint(self, source: str, revision: str | None = None) -> str | None:
        """The dataset version for Hub sources, computed without downloading data files."""
        if not is_hf(source):
            return None
        repo, rev = parse_hf(source, revision)
        return hub_sha(repo, rev)

    def stream(self, source: str, revision: str | None = None) -> ContractStream:
        resolved = resolve_source(source, revision, extra=self.params["column_map"] or None)
        root = resolved.root
        mapping = parse_column_map(self._column_map, root)
        card = read_card_file(root)
        files = {t: table_files(root, t) for t in TABLES}
        cols = {t: _resolve_columns(t, column_names(files[t]), mapping) for t in TABLES}
        sizes: dict[str, tuple[int, int]] = {}

        def corpus(with_images: bool) -> Iterator[CorpusRow]:
            c = cols["corpus"]
            read = [v for k, v in c.items() if with_images or k != "image"]
            for r in iter_rows(files["corpus"], read):
                yield CorpusRow(
                    corpus_id=str(r[c["corpus_id"]]),
                    text=r.get(c["text"]) if "text" in c else None,
                    image=image_bytes(r.get(c["image"])) if with_images and "image" in c else None,
                    doc_id=_opt_str(r.get(c["doc_id"])) if "doc_id" in c else None,
                    page_no=r.get(c["page_no"]) if "page_no" in c else None,
                    title=r.get(c["title"]) if "title" in c else None,
                    metadata=json_value(r.get(c["metadata"])) if "metadata" in c else {},
                )

        def page_sizes() -> dict[str, tuple[int, int]]:
            if not sizes and "image" in cols["corpus"]:
                c = cols["corpus"]
                for r in iter_rows(files["corpus"], [c["corpus_id"], c["image"]]):
                    data = image_bytes(r[c["image"]])
                    if data:
                        sizes[str(r[c["corpus_id"]])] = image_size(data)
            return sizes

        def labels() -> Labels:
            q, g = cols["queries"], cols["qrels"]
            queries = [
                QueryRow(
                    query_id=str(r[q["query_id"]]),
                    text=r.get(q["text"]) if "text" in q else None,
                    image=image_bytes(r.get(q["image"])) if "image" in q else None,
                    answer=r.get(q["answer"]) if "answer" in q else None,
                    tags=tuple(r.get(q["tags"]) or ()) if "tags" in q else (),
                    language=r.get(q["language"]) if "language" in q else None,
                )
                for r in iter_rows(files["queries"])
            ]
            fmt = card.bbox_format
            qrels = []
            for r in iter_rows(files["qrels"]):
                cid = str(r[g["corpus_id"]])
                raw = r.get(g["bboxes"]) if "bboxes" in g else None
                boxes = None
                if raw:
                    size = page_sizes().get(cid) if fmt != "xyxy_norm" else None
                    if fmt != "xyxy_norm" and size is None:
                        raise DatasetLoadError(f"bbox_format {fmt} needs the image of {cid!r}")
                    boxes = tuple(_convert_bbox(b, fmt, size) for b in raw)
                qrels.append(
                    QrelRow(
                        query_id=str(r[g["query_id"]]),
                        corpus_id=cid,
                        score=int(r[g["score"]]),
                        bboxes=boxes,
                        char_start=r.get(g["char_start"]) if "char_start" in g else None,
                        char_end=r.get(g["char_end"]) if "char_end" in g else None,
                    )
                )
            return Labels(queries=queries, qrels=qrels)

        return ContractStream(
            card=card,
            version=resolved.version,
            default_slug=resolved.name,
            corpus_factory=corpus,
            labels_factory=labels,
            source_url=resolved.source_url,
            name=resolved.name,
            text_source="native",
            text_extractor="source",
            metadata={"description": card.description} if card.description else {},
        )


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)
