"""Turn stored chunks into embedder/indexer inputs for an input mode (DESIGN.md §3)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from sqlalchemy import Engine, and_, select

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.interfaces.types import INPUT_MODES, EmbedInput, InputMode

CAPTION_MODES = frozenset({"caption", "text+caption"})


def _captions_by_chunk(
    engine: Engine, chunk_ids: Sequence[int], enrichment_config_hash: str
) -> dict[int, str]:
    """Caption text per chunk: captions of the distinct pages its spans cover, in page order."""
    stmt = (
        select(s.chunk_span.c.chunk_id, s.page.c.id, s.page.c.page_no, s.enrichment.c.text)
        .select_from(
            s.chunk_span.join(
                s.page,
                and_(
                    s.page.c.document_id == s.chunk_span.c.document_id,
                    s.page.c.page_no == s.chunk_span.c.page_no,
                ),
            ).join(
                s.enrichment,
                and_(
                    s.enrichment.c.target_type == "page",
                    s.enrichment.c.target_id == s.page.c.id,
                    s.enrichment.c.kind == "caption",
                    s.enrichment.c.config_hash == enrichment_config_hash,
                ),
            )
        )
        .where(s.chunk_span.c.chunk_id.in_(list(chunk_ids)))
        .order_by(s.chunk_span.c.chunk_id, s.page.c.page_no, s.page.c.id)
    )
    seen: dict[int, dict[int, str]] = defaultdict(dict)
    with engine.connect() as conn:
        for chunk_id, page_id, _page_no, text in conn.execute(stmt):
            seen[chunk_id].setdefault(page_id, text)
    return {cid: "\n\n".join(pages.values()) for cid, pages in seen.items()}


def chunk_inputs(
    engine: Engine,
    blobs: BlobStore,
    chunk_ids: Sequence[int],
    input_mode: InputMode,
    *,
    enrichment_config_hash: str | None = None,
) -> list[EmbedInput]:
    """One `EmbedInput` per chunk id (same order); `key` = str(chunk_id).

    - `text`: chunk text. `image`: chunk image. `caption`: page caption(s) of the chunk.
    - `text+caption`: chunk text + "\\n\\n" + caption. `text+image`: both text and image.
    Chunks without text give empty text; a missing image or caption raises ValueError.
    """
    if input_mode not in INPUT_MODES:
        raise ValueError(f"unknown input mode {input_mode!r}")
    if not chunk_ids:
        return []
    needs_caption = input_mode in CAPTION_MODES
    if needs_caption and not enrichment_config_hash:
        raise ValueError(f"input mode {input_mode!r} needs an enrichment_config_hash")
    with engine.connect() as conn:
        rows = {
            r.id: r
            for r in conn.execute(
                select(s.chunk.c.id, s.chunk.c.text, s.chunk.c.image_blob_hash).where(
                    s.chunk.c.id.in_(list(chunk_ids))
                )
            )
        }
    missing = [c for c in chunk_ids if c not in rows]
    if missing:
        raise ValueError(f"unknown chunk ids: {missing[:5]}")
    captions = (
        _captions_by_chunk(engine, chunk_ids, enrichment_config_hash)
        if needs_caption and enrichment_config_hash
        else {}
    )
    out: list[EmbedInput] = []
    for cid in chunk_ids:
        row = rows[cid]
        text: str | None = None
        image: bytes | None = None
        if input_mode in ("text", "text+caption", "text+image"):
            # Pages without extractable text (image-only) become empty text, not an error:
            # they exist in real corpora and a text pipeline should simply fail to find them.
            text = row.text or ""
        if needs_caption:
            caption = captions.get(cid)
            if caption is None:
                raise ValueError(
                    f"chunk {cid} has no caption under enrichment {enrichment_config_hash!r}"
                )
            text = caption if input_mode == "caption" else f"{text}\n\n{caption}"
        if input_mode in ("image", "text+image"):
            if row.image_blob_hash is None:
                raise ValueError(f"chunk {cid} has no image for mode {input_mode!r}")
            image = blobs.get_bytes(row.image_blob_hash)
        out.append(EmbedInput(key=str(cid), text=text, image=image))
    return out
