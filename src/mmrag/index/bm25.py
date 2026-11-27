"""BM25 lexical index with `bm25s` (Lucene variant, English stopwords, Snowball stemmer)."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import Stemmer
from sqlalchemy import Engine, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.core.blobstore import BlobStore
from mmrag.core.hashing import config_hash
from mmrag.core.settings import load_settings
from mmrag.db import schema as s
from mmrag.embed.inputs import CAPTION_MODES, chunk_inputs
from mmrag.interfaces.types import InputMode, QueryInput, ScoredChunk

BM25_VERSION = "1"
TEXT_MODES = frozenset({"text", "caption", "text+caption"})
DEFAULT_PARAMS: dict[str, Any] = {
    "k1": 1.5,
    "b": 0.75,
    "method": "lucene",
    "stopwords": "en",
    "stemmer": "english",
    "lower": True,
}
_CHUNK_IDS_FILE = "chunk_ids.json"


def _stemmer(name: str | None) -> Any:
    return Stemmer.Stemmer(name) if name else None


def _tokenize(texts: Sequence[str], params: Mapping[str, Any]) -> list[list[str]]:
    tokens = bm25s.tokenize(
        list(texts),
        lower=bool(params["lower"]),
        stopwords=params["stopwords"],
        stemmer=_stemmer(params["stemmer"]),
        return_ids=False,
        show_progress=False,
        allow_empty=True,
    )
    assert isinstance(tokens, list)
    return tokens


def _index_root(index_dir: Path | None) -> Path:
    return index_dir if index_dir is not None else load_settings().data_dir / "indexes"


def _resolve_artifact(uri: str, index_dir: Path | None) -> Path:
    path = Path(uri)
    if path.is_absolute():
        return path
    return _index_root(index_dir).parent / path


def lexical_index_config_hash(
    chunk_set_hash: str,
    input_mode: InputMode = "text",
    params: Mapping[str, Any] | None = None,
    enrichment_config_hash: str | None = None,
) -> str:
    """The `lexical_index.config_hash` for a BM25 index over a chunk set (pure)."""
    merged: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
    enrichment = enrichment_config_hash if input_mode in CAPTION_MODES else None
    return config_hash(
        "lexical_index",
        BM25_VERSION,
        {"method": "bm25s", "bm25s_version": bm25s.__version__, "input_mode": input_mode, **merged},
        {"chunk_set": chunk_set_hash, **({"enrichment": enrichment} if enrichment else {})},
    )


def build_lexical_index(
    engine: Engine,
    chunk_set_id: int,
    input_mode: InputMode = "text",
    params: Mapping[str, Any] | None = None,
    *,
    enrichment_config_hash: str | None = None,
    index_dir: Path | None = None,
    blobs: BlobStore | None = None,
) -> int:
    """Build (or reuse) the BM25 index of a chunk set; artifacts live in `data/indexes/<hash>/`."""
    if input_mode not in TEXT_MODES:
        raise ValueError(f"BM25 needs a text input mode {sorted(TEXT_MODES)}, got {input_mode!r}")
    if input_mode in CAPTION_MODES and not enrichment_config_hash:
        raise ValueError(f"input mode {input_mode!r} needs an enrichment_config_hash")
    merged: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
    enrichment = enrichment_config_hash if input_mode in CAPTION_MODES else None
    with engine.connect() as conn:
        cs_hash = conn.execute(
            select(s.chunk_set.c.config_hash).where(s.chunk_set.c.id == chunk_set_id)
        ).scalar_one_or_none()
    if cs_hash is None:
        raise ValueError(f"unknown chunk_set {chunk_set_id}")
    li_hash = lexical_index_config_hash(cs_hash, input_mode, params, enrichment)
    root = _index_root(index_dir)
    artifact = root / li_hash
    uri = str(artifact) if index_dir is not None else f"indexes/{li_hash}"
    with engine.begin() as conn:
        conn.execute(
            pg_insert(s.lexical_index)
            .values(
                chunk_set_id=chunk_set_id,
                method="bm25s",
                params={"input_mode": input_mode, **merged, "bm25s_version": bm25s.__version__},
                input_mode=input_mode,
                artifact_uri=uri,
                config_hash=li_hash,
                status="pending",
            )
            .on_conflict_do_nothing(index_elements=[s.lexical_index.c.config_hash])
        )
        row = conn.execute(
            select(s.lexical_index.c.id, s.lexical_index.c.status)
            .where(s.lexical_index.c.config_hash == li_hash)
            .with_for_update()
        ).one()
        li_id = int(row.id)
        if row.status == "complete" and (artifact / _CHUNK_IDS_FILE).is_file():
            return li_id
        conn.execute(
            update(s.lexical_index).where(s.lexical_index.c.id == li_id).values(status="building")
        )
        chunk_ids = [
            int(r)
            for r in conn.execute(
                select(s.chunk.c.id)
                .where(s.chunk.c.chunk_set_id == chunk_set_id)
                .order_by(s.chunk.c.id)
            ).scalars()
        ]
    try:
        t0 = time.perf_counter()
        items = chunk_inputs(
            engine,
            blobs or BlobStore(load_settings().blob_dir),
            chunk_ids,
            input_mode,
            enrichment_config_hash=enrichment,
        )
        tokens = _tokenize([i.text or "" for i in items], merged)
        retriever = bm25s.BM25(method=merged["method"], k1=merged["k1"], b=merged["b"])
        retriever.index(tokens, show_progress=False)
        tmp = artifact.with_name(artifact.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        retriever.save(tmp, show_progress=False)
        (tmp / _CHUNK_IDS_FILE).write_text(json.dumps(chunk_ids))
        shutil.rmtree(artifact, ignore_errors=True)
        tmp.rename(artifact)
        stats = {
            "n": len(chunk_ids),
            "total_s": round(time.perf_counter() - t0, 3),
            "n_tokens": int(sum(len(t) for t in tokens)),
            "vocab_size": len(retriever.vocab_dict),
        }
    except Exception:
        with engine.begin() as conn:
            conn.execute(
                update(s.lexical_index).where(s.lexical_index.c.id == li_id).values(status="failed")
            )
        raise
    with engine.begin() as conn:
        conn.execute(
            update(s.lexical_index)
            .where(s.lexical_index.c.id == li_id)
            .values(build_stats=stats, status="complete")
        )
    return li_id


class BM25Retriever:
    def __init__(
        self, engine: Engine, lexical_index_id: int, *, index_dir: Path | None = None
    ) -> None:
        with engine.connect() as conn:
            row = conn.execute(
                select(
                    s.lexical_index.c.artifact_uri,
                    s.lexical_index.c.params,
                    s.lexical_index.c.status,
                    s.lexical_index.c.config_hash,
                ).where(s.lexical_index.c.id == lexical_index_id)
            ).one_or_none()
        if row is None:
            raise ValueError(f"unknown lexical_index {lexical_index_id}")
        if row.status != "complete" or not row.artifact_uri:
            raise ValueError(f"lexical_index {lexical_index_id} is {row.status}, not complete")
        path = _resolve_artifact(row.artifact_uri, index_dir)
        self._index_id = lexical_index_id
        self._params: dict[str, Any] = {**DEFAULT_PARAMS, **row.params}
        self._bm25 = bm25s.BM25.load(path, load_corpus=False, show_progress=False)
        self._chunk_ids = np.asarray(
            json.loads((path / _CHUNK_IDS_FILE).read_text()), dtype=np.int64
        )

    @property
    def name(self) -> str:
        return "bm25"

    @property
    def version(self) -> str:
        return BM25_VERSION

    @property
    def params(self) -> Mapping[str, Any]:
        return {"lexical_index_id": self._index_id, **self._params}

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        if k <= 0:
            return []
        q_tokens = _tokenize([query.text or ""], self._params)[0]
        if not q_tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        # Highest score first; ties by chunk id (deterministic).
        order = np.lexsort((self._chunk_ids, -scores))
        out: list[ScoredChunk] = []
        for i in order[:k]:
            if scores[i] <= 0:
                break
            out.append(ScoredChunk(str(int(self._chunk_ids[i])), float(scores[i])))
        return out
