"""Export a hand-labeled query set as a contract-v1 dataset (DESIGN.md §3.2).

The output is a directory `mmrag dataset validate` accepts and `mmrag dataset ingest` loads:
`corpus.parquet` (the base dataset's pages: text and image), `queries.parquet`, `qrels.parquet`
(one row per gold item, boxes as a union) and a `README.md` card. The whole corpus is written by
default, so the exported set keeps its distractors; `gold_pages_only` writes only labeled pages.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select

from mmrag.annotate.store import NotFoundError
from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s

CORPUS_SCHEMA = pa.schema(
    [
        ("corpus_id", pa.string()),
        ("text", pa.string()),
        ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("doc_id", pa.string()),
        ("page_no", pa.int32()),
        ("title", pa.string()),
    ]
)
QUERIES_SCHEMA = pa.schema(
    [
        ("query_id", pa.string()),
        ("text", pa.string()),
        ("answer", pa.string()),
        ("tags", pa.list_(pa.string())),
        ("language", pa.string()),
    ]
)
QRELS_SCHEMA = pa.schema(
    [
        ("query_id", pa.string()),
        ("corpus_id", pa.string()),
        ("score", pa.int32()),
        ("bboxes", pa.list_(pa.list_(pa.float64()))),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
    ]
)
BATCH = 200


@dataclass(frozen=True)
class ExportSummary:
    out: Path
    pages: int
    queries: int
    qrels: int


def export_query_set(
    engine: Engine,
    blobs: BlobStore,
    query_set_id: int,
    out: Path,
    *,
    gold_pages_only: bool = False,
    overwrite: bool = False,
) -> ExportSummary:
    with engine.connect() as conn:
        qs = conn.execute(
            select(
                s.query_set,
                s.dataset.c.slug.label("ds_slug"),
                s.dataset.c.license,
                s.dataset.c.work_type,
                s.dataset.c.modalities,
                s.dataset.c.name,
            )
            .select_from(s.query_set.join(s.dataset))
            .where(s.query_set.c.id == query_set_id)
        ).first()
        if qs is None:
            raise NotFoundError(f"query set {query_set_id} not found")
        queries = conn.execute(
            select(s.query).where(s.query.c.query_set_id == query_set_id).order_by(s.query.c.id)
        ).all()
        gold = conn.execute(
            select(
                s.gold_evidence,
                s.query.c.external_id.label("qid"),
                s.page.c.external_id.label("cid"),
            )
            .select_from(
                s.gold_evidence.join(s.query).join(
                    s.page,
                    (s.page.c.document_id == s.gold_evidence.c.document_id)
                    & (s.page.c.page_no == s.gold_evidence.c.page_no),
                )
            )
            .where(s.query.c.query_set_id == query_set_id)
            .order_by(s.query.c.id, s.gold_evidence.c.id)
        ).all()
        page_stmt = (
            select(
                s.page.c.id,
                s.page.c.external_id,
                s.page.c.canonical_text,
                s.page.c.page_no,
                s.page.c.image_blob_hash,
                s.document.c.external_id.label("doc"),
                s.document.c.title,
            )
            .select_from(s.page.join(s.document))
            .where(s.document.c.dataset_id == qs.dataset_id)
            .order_by(s.document.c.external_id, s.page.c.page_no)
        )
        if gold_pages_only:
            page_stmt = page_stmt.where(s.page.c.external_id.in_({g.cid for g in gold}))
        pages = conn.execute(page_stmt).all()

    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists (pass overwrite to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with pq.ParquetWriter(out / "corpus.parquet", CORPUS_SCHEMA) as writer:
        for start in range(0, len(pages), BATCH):
            rows: list[dict[str, Any]] = []
            for p in pages[start : start + BATCH]:
                image = None
                if p.image_blob_hash:
                    image = {
                        "bytes": blobs.get_bytes(p.image_blob_hash),
                        "path": f"{p.external_id}.img",
                    }
                rows.append(
                    {
                        "corpus_id": p.external_id,
                        "text": p.canonical_text,
                        "image": image,
                        "doc_id": p.doc,
                        "page_no": p.page_no,
                        "title": p.title,
                    }
                )
            writer.write_table(pa.Table.from_pylist(rows, schema=CORPUS_SCHEMA))
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "query_id": q.external_id,
                    "text": q.text,
                    "answer": q.reference_answer,
                    "tags": list(q.tags or []),
                    "language": q.language,
                }
                for q in queries
            ],
            schema=QUERIES_SCHEMA,
        ),
        out / "queries.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "query_id": g.qid,
                    "corpus_id": g.cid,
                    "score": g.grade,
                    "bboxes": [list(b) for b in g.bboxes] if g.bboxes else None,
                    "char_start": g.char_start,
                    "char_end": g.char_end,
                }
                for g in gold
            ],
            schema=QRELS_SCHEMA,
        ),
        out / "qrels.parquet",
    )
    _write_card(out, qs)
    return ExportSummary(out, len(pages), len(queries), len(gold))


def _write_card(out: Path, qs: Any) -> None:
    card = {
        "contract_version": 1,
        "license": qs.license or "unknown",
        "work_type": qs.work_type or "mixed",
        "modalities": list(qs.modalities or []),
        "description": f"Hand-labeled query set {qs.slug!r} over {qs.ds_slug} ({qs.name}).",
    }
    lines = ["---", "mmrag:"]
    lines += [f"  {k}: {json.dumps(v)}" for k, v in card.items()]
    lines += [
        "---",
        "",
        f"# {qs.ds_slug} / {qs.slug}",
        "",
        "Exported by `mmrag annotate export`. Queries and gold evidence were labeled by hand",
        "in the mmrag annotation UI; the corpus pages come from the base dataset and keep",
        "its licenses.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))
