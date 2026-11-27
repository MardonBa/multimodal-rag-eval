"""Streaming view of a dataset: contract tables whose corpus is read lazily, shard by shard."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mmrag.interfaces.types import ContractTables, CorpusRow, DatasetCard, QrelRow, QueryRow


class DatasetLoadError(ValueError):
    """The source could not be read into contract tables (bad layout, missing data)."""

    code = "load_error"


class MissingTableError(DatasetLoadError):
    code = "missing_table"


class MissingColumnError(DatasetLoadError):
    code = "missing_column"


class MissingCardError(DatasetLoadError):
    code = "missing_card"


@dataclass
class Labels:
    """Queries and qrels plus what the adapter learned while building them."""

    queries: Sequence[QueryRow]
    qrels: Sequence[QrelRow]
    # (query_id, corpus_id) -> extra gold metadata (e.g. {"annotators": [1, 2]})
    qrel_meta: Mapping[tuple[str, str], Mapping[str, Any]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ContractStream:
    """A resolved dataset. `corpus()` can be iterated repeatedly and never holds all images."""

    card: DatasetCard
    version: str
    default_slug: str
    corpus_factory: Callable[[bool], Iterator[CorpusRow]]
    labels_factory: Callable[[], Labels]
    source_url: str | None = None
    name: str | None = None
    document_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    text_source: str | None = None
    text_extractor: str | None = None
    text_extractor_version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    inline_images: bool = False  # corpus rows carry images even when with_images=False
    _labels: Labels | None = field(default=None, repr=False)

    def corpus(self, with_images: bool = True) -> Iterator[CorpusRow]:
        return self.corpus_factory(with_images)

    @property
    def labels(self) -> Labels:
        if self._labels is None:
            self._labels = self.labels_factory()
        return self._labels

    def to_tables(self) -> ContractTables:
        labels = self.labels
        return ContractTables(
            card=self.card,
            corpus=list(self.corpus(True)),
            queries=list(labels.queries),
            qrels=list(labels.qrels),
        )


def stream_from_tables(
    tables: ContractTables, *, version: str = "in-memory", slug: str = "in-memory"
) -> ContractStream:
    """Wrap already-materialised tables (used to validate `ContractTables` directly)."""

    def corpus(with_images: bool) -> Iterator[CorpusRow]:
        yield from tables.corpus

    return ContractStream(
        card=tables.card,
        version=version,
        default_slug=slug,
        corpus_factory=corpus,
        labels_factory=lambda: Labels(queries=tables.queries, qrels=tables.qrels),
        inline_images=True,
    )
