"""In-memory records passed across component boundaries.

Components never take DB rows: they take and return these records, so every implementation
can be tested without Postgres. Persistence happens in the runner / ingest layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1, normalized 0-1
InputMode = Literal["text", "image", "caption", "text+caption", "text+image"]
Modality = Literal["text", "image", "mixed"]

INPUT_MODES: frozenset[str] = frozenset({"text", "image", "caption", "text+caption", "text+image"})


def _empty() -> Mapping[str, Any]:
    return MappingProxyType({})


# --------------------------------------------------------------------------- Dataset contract v1
# Mirrors DESIGN.md §3.2. Adapters (WS-A) produce ContractTables; ingest maps them to the DB.


@dataclass(frozen=True)
class CorpusRow:
    corpus_id: str
    text: str | None = None
    image: bytes | None = None  # encoded image (PNG/JPEG)
    doc_id: str | None = None  # defaults to corpus_id
    page_no: int | None = None  # 1-based
    title: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty)


@dataclass(frozen=True)
class QueryRow:
    query_id: str
    text: str | None = None
    image: bytes | None = None
    answer: str | None = None
    tags: tuple[str, ...] = ()
    language: str | None = None


@dataclass(frozen=True)
class QrelRow:
    query_id: str
    corpus_id: str
    score: int  # grade >= 1 (rows with 0 are ignored)
    bboxes: tuple[BBox, ...] | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True)
class DatasetCard:
    contract_version: int
    license: str | None
    work_type: str | None = None
    modalities: tuple[str, ...] = ()
    description: str | None = None
    bbox_format: str = "xyxy_norm"


@dataclass(frozen=True)
class ContractTables:
    card: DatasetCard
    corpus: Sequence[CorpusRow]
    queries: Sequence[QueryRow]
    qrels: Sequence[QrelRow]


# --------------------------------------------------------------------------- Locator (§5)


@dataclass(frozen=True)
class Locator:
    """A region of source content; `document` is the document's external id."""

    document: str
    page_no: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    bboxes: tuple[BBox, ...] | None = None
    t_start_ms: int | None = None
    t_end_ms: int | None = None

    @property
    def granularity(self) -> Literal["document", "page", "region", "span"]:
        if self.page_no is None:
            return "document"
        if self.char_start is not None:
            return "span"
        if self.bboxes:
            return "region"
        return "page"


@dataclass(frozen=True)
class GoldItem:
    locator: Locator
    grade: int


# --------------------------------------------------------------------------- Chunking


@dataclass(frozen=True)
class PageInput:
    page_no: int
    corpus_id: str
    canonical_text: str | None
    image_blob_hash: str | None
    width_px: int | None = None
    height_px: int | None = None


@dataclass(frozen=True)
class DocumentInput:
    external_id: str
    pages: Sequence[PageInput]


@dataclass(frozen=True)
class ChunkOut:
    ordinal: int
    modality: Modality
    spans: Sequence[Locator]
    text: str | None = None
    image_blob_hash: str | None = None
    token_count: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty)


# --------------------------------------------------------------------------- Captioning


@dataclass(frozen=True)
class CaptionTarget:
    target_type: Literal["page", "element", "chunk"]
    target_id: str
    image: bytes
    context_text: str | None = None


@dataclass(frozen=True)
class CaptionResult:
    text: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty)


# --------------------------------------------------------------------------- Embedding / retrieval


@dataclass(frozen=True)
class EmbedInput:
    """One item to embed. Which fields are used depends on the input mode."""

    key: str
    text: str | None = None
    image: bytes | None = None


@dataclass(frozen=True)
class QueryInput:
    query_id: str
    text: str | None = None
    image: bytes | None = None


@dataclass(frozen=True)
class ScoredChunk:
    chunk_key: str
    score: float


@dataclass(frozen=True)
class RerankCandidate:
    chunk_key: str
    retrieval_rank: int  # 1-based
    retrieval_score: float
    text: str | None = None
    image: bytes | None = None
