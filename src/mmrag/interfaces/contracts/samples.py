"""Sample inputs for contract kits, derived from the bundled tiny_mm fixture."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from mmrag.core.hashing import sha256_hex
from mmrag.fixtures import load_tiny_mm
from mmrag.interfaces.types import (
    ContractTables,
    DocumentInput,
    EmbedInput,
    GoldItem,
    Locator,
    PageInput,
    QueryInput,
)


@dataclass(frozen=True)
class Samples:
    tables: ContractTables
    documents: tuple[DocumentInput, ...]
    images: dict[str, bytes]  # blob hash -> image bytes
    text_items: tuple[EmbedInput, ...]
    image_items: tuple[EmbedInput, ...]
    queries: tuple[QueryInput, ...]
    gold: dict[str, tuple[GoldItem, ...]]  # query_id -> gold items


@cache
def samples() -> Samples:
    tables = load_tiny_mm()
    images: dict[str, bytes] = {}
    by_doc: dict[str, list[PageInput]] = {}
    for row in tables.corpus:
        blob = None
        if row.image is not None:
            blob = sha256_hex(row.image)
            images[blob] = row.image
        doc = row.doc_id or row.corpus_id
        by_doc.setdefault(doc, []).append(
            PageInput(
                page_no=row.page_no or 1,
                corpus_id=row.corpus_id,
                canonical_text=row.text,
                image_blob_hash=blob,
                width_px=850,
                height_px=1100,
            )
        )
    documents = tuple(
        DocumentInput(external_id=doc, pages=tuple(sorted(pages, key=lambda p: p.page_no)))
        for doc, pages in sorted(by_doc.items())
    )
    text_items = tuple(EmbedInput(key=r.corpus_id, text=r.text) for r in tables.corpus if r.text)
    image_items = tuple(
        EmbedInput(key=r.corpus_id, image=r.image) for r in tables.corpus if r.image
    )
    queries = tuple(QueryInput(query_id=q.query_id, text=q.text) for q in tables.queries)

    corpus = {r.corpus_id: r for r in tables.corpus}
    gold: dict[str, list[GoldItem]] = {}
    for qr in tables.qrels:
        if qr.score <= 0:
            continue
        row = corpus[qr.corpus_id]
        loc = Locator(
            document=row.doc_id or row.corpus_id,
            page_no=row.page_no,
            char_start=qr.char_start,
            char_end=qr.char_end,
            bboxes=qr.bboxes,
        )
        gold.setdefault(qr.query_id, []).append(GoldItem(loc, qr.score))
    return Samples(
        tables=tables,
        documents=documents,
        images=images,
        text_items=text_items,
        image_items=image_items,
        queries=queries,
        gold={k: tuple(v) for k, v in gold.items()},
    )
