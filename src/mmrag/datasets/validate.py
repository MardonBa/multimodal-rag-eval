"""Full contract v1 validator (DESIGN §3.2): error codes, warnings, and a summary card.

Errors (each has a stable code): `contract_version`, `missing_license`, `duplicate_corpus_id`,
`empty_corpus_row`, `missing_page_no`, `page_no_not_1_based`, `duplicate_page`,
`undecodable_image`, `duplicate_query_id`, `empty_query`, `undecodable_query_image`,
`dangling_qrel_query`, `dangling_qrel_corpus`, `negative_score`, `grade_out_of_range`,
`bbox_shape`, `bbox_out_of_range`, `bbox_degenerate`, `char_span_partial`,
`char_span_out_of_range`, plus load-time `missing_table`, `missing_column`, `missing_card`.

Warnings: `queries_without_qrels`, `small_corpus`, `few_distractors`, `text_only`,
`duplicate_qrel`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from mmrag.datasets.model import ContractStream, DatasetLoadError, stream_from_tables
from mmrag.datasets.parquet import verify_image
from mmrag.interfaces.contract_v1 import CONTRACT_VERSION, Issue
from mmrag.interfaces.types import ContractTables

SMALL_CORPUS = 500
FEW_DISTRACTORS_SHARE = 0.5
MAX_GRADE = 3
DETAILS_PER_CODE = 20


@dataclass
class ValidationReport:
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # issue code -> total occurrences
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def error_codes(self) -> set[str]:
        return {i.code for i in self.errors}

    @property
    def warning_codes(self) -> set[str]:
        return {i.code for i in self.warnings}


class _Collector:
    def __init__(self) -> None:
        self.report = ValidationReport()

    def add(self, code: str, message: str, severity: str = "error") -> None:
        n = self.report.counts.get(code, 0) + 1
        self.report.counts[code] = n
        if n <= DETAILS_PER_CODE:
            bucket = self.report.errors if severity == "error" else self.report.warnings
            bucket.append(Issue(code, message, severity))

    def finish(self) -> ValidationReport:
        for severity, bucket in (("error", self.report.errors), ("warning", self.report.warnings)):
            for code in sorted({i.code for i in bucket}):
                extra = self.report.counts[code] - DETAILS_PER_CODE
                if extra > 0:
                    bucket.append(Issue(code, f"... and {extra} more", severity))
        return self.report


def load_error_report(exc: DatasetLoadError) -> ValidationReport:
    """A report for a source that could not even be read into tables."""
    c = _Collector()
    c.add(exc.code, str(exc))
    return c.finish()


def validate_tables(tables: ContractTables, *, decode_images: bool = True) -> ValidationReport:
    return validate_stream(stream_from_tables(tables), decode_images=decode_images)


def validate_stream(stream: ContractStream, *, decode_images: bool = True) -> ValidationReport:
    c = _Collector()
    card = stream.card
    if card.contract_version != CONTRACT_VERSION:
        c.add("contract_version", f"expected {CONTRACT_VERSION}, got {card.contract_version}")
    if not card.license:
        c.add("missing_license", "dataset card has no license")

    corpus_ids: set[str] = set()
    doc_pages: set[tuple[str, int]] = set()
    docs: set[str] = set()
    text_len: dict[str, int | None] = {}
    n_text = n_image = n_both = 0
    images_visible = decode_images or stream.inline_images
    for row in stream.corpus(decode_images):
        if row.corpus_id in corpus_ids:
            c.add("duplicate_corpus_id", row.corpus_id)
        corpus_ids.add(row.corpus_id)
        text_len[row.corpus_id] = None if row.text is None else len(row.text)
        has_image = row.image is not None
        if row.text is None and not has_image and images_visible:
            c.add("empty_corpus_row", row.corpus_id)
        if decode_images and row.image is not None:
            try:
                verify_image(row.image)
            except Exception as exc:
                c.add("undecodable_image", f"{row.corpus_id}: {exc.__class__.__name__}")
        doc = row.doc_id or row.corpus_id
        docs.add(doc)
        if row.doc_id is not None and row.page_no is None:
            c.add("missing_page_no", row.corpus_id)
        if row.page_no is not None:
            if row.page_no < 1:
                c.add("page_no_not_1_based", row.corpus_id)
            if (doc, row.page_no) in doc_pages:
                c.add("duplicate_page", f"{doc} page {row.page_no}")
            doc_pages.add((doc, row.page_no))
        n_text += row.text is not None
        n_image += has_image
        n_both += has_image and row.text is not None

    labels = stream.labels
    query_ids: set[str] = set()
    tag_counts: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    for q in labels.queries:
        if q.query_id in query_ids:
            c.add("duplicate_query_id", q.query_id)
        query_ids.add(q.query_id)
        if q.text is None and q.image is None:
            c.add("empty_query", q.query_id)
        if decode_images and q.image is not None:
            try:
                verify_image(q.image)
            except Exception as exc:
                c.add("undecodable_query_image", f"{q.query_id}: {exc.__class__.__name__}")
        tag_counts.update(q.tags)
        languages[q.language or "unknown"] += 1

    granularity: Counter[str] = Counter()
    grades: Counter[int] = Counter()
    qrel_queries: set[str] = set()
    qrel_corpus: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for qr in labels.qrels:
        ref = f"{qr.query_id}->{qr.corpus_id}"
        if qr.query_id not in query_ids:
            c.add("dangling_qrel_query", ref)
        if qr.corpus_id not in corpus_ids:
            c.add("dangling_qrel_corpus", ref)
        if qr.score < 0:
            c.add("negative_score", ref)
        elif qr.score > MAX_GRADE:
            c.add("grade_out_of_range", f"{ref}: {qr.score}")
        if qr.score == 0:
            continue  # ignored by ingest
        grades[qr.score] += 1
        qrel_queries.add(qr.query_id)
        qrel_corpus.add(qr.corpus_id)
        if (qr.query_id, qr.corpus_id) in seen_pairs:
            c.add("duplicate_qrel", ref, "warning")
        seen_pairs.add((qr.query_id, qr.corpus_id))
        for box in qr.bboxes or ():
            if len(box) != 4:
                c.add("bbox_shape", ref)
                continue
            x0, y0, x1, y1 = box
            if not all(0.0 <= v <= 1.0 for v in box):
                c.add("bbox_out_of_range", ref)
            elif x1 <= x0 or y1 <= y0:
                c.add("bbox_degenerate", ref)
        if (qr.char_start is None) != (qr.char_end is None):
            c.add("char_span_partial", ref)
            granularity["page"] += 1
        elif qr.char_start is not None and qr.char_end is not None:
            length = text_len.get(qr.corpus_id)
            if length is None or not (0 <= qr.char_start < qr.char_end <= length):
                c.add("char_span_out_of_range", ref)
            granularity["span"] += 1
        else:
            granularity["region" if qr.bboxes else "page"] += 1

    without = sorted(query_ids - qrel_queries)
    if without:
        c.add(
            "queries_without_qrels",
            f"{len(without)} queries have no qrels (e.g. {', '.join(without[:5])})",
            "warning",
        )
    if len(corpus_ids) < SMALL_CORPUS:
        c.add(
            "small_corpus",
            f"corpus has {len(corpus_ids)} units (< {SMALL_CORPUS}); too few distractors",
            "warning",
        )
    share = len(qrel_corpus & corpus_ids) / len(corpus_ids) if corpus_ids else 0.0
    if share > FEW_DISTRACTORS_SHARE:
        c.add(
            "few_distractors",
            f"{share:.0%} of the corpus appears in qrels; few true distractors",
            "warning",
        )
    declared_text_only = not images_visible and "image" not in card.modalities
    if corpus_ids and ((images_visible and n_image == 0) or declared_text_only):
        c.add("text_only", "corpus has no images; native-image comparisons won't apply", "warning")

    modalities = [m for m, n in (("text", n_text), ("image", n_image)) if n]
    c.report.summary = {
        "documents": len(docs),
        "corpus_units": len(corpus_ids),
        "queries": len(query_ids),
        "qrels": len(labels.qrels),
        "modalities": modalities if images_visible else list(card.modalities),
        "units_with_text_and_image": n_both,
        "label_granularity": dict(granularity),
        "grades": dict(sorted(grades.items())),
        "languages": dict(languages),
        "tags": dict(tag_counts.most_common()),
    }
    return c.finish()
