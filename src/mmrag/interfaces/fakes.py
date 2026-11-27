"""Deterministic stand-ins for every slot, so the full pipeline runs before real models exist.

Fakes are *useful*, not just stubs: `FakeEmbedder` uses hashed bag-of-words for text, so text
queries really do retrieve overlapping text; `FakeReranker` scores by token overlap. Image
inputs embed to a hash-seeded random vector (deterministic, but semantically meaningless).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mmrag.fixtures import load_contract_dir, tiny_mm_path
from mmrag.interfaces.protocols import Vectors
from mmrag.interfaces.types import (
    CaptionResult,
    CaptionTarget,
    ChunkOut,
    ContractTables,
    DocumentInput,
    EmbedInput,
    GoldItem,
    InputMode,
    Locator,
    QueryInput,
    RerankCandidate,
    ScoredChunk,
)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str | None) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _stable_int(*parts: str | bytes) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode())
        h.update(b"\x00")
    return int.from_bytes(h.digest()[:8], "big")


class _Base:
    _name: str = "fake"
    _version: str = "1"

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def params(self) -> Mapping[str, Any]:
        return {}


class FakeDatasetAdapter(_Base):
    """Loads a local contract-v1 directory (defaults to the bundled tiny_mm)."""

    _name = "fake_local_dir"

    def load(self, source: str, revision: str | None = None) -> ContractTables:
        path = tiny_mm_path() if source in ("", "tiny_mm") else source
        return load_contract_dir(path)


class FakeChunker(_Base):
    """One `mixed` chunk per page: the page's canonical text + its image, page-level span."""

    _name = "fake_page"

    def chunk(self, document: DocumentInput) -> list[ChunkOut]:
        out: list[ChunkOut] = []
        for i, page in enumerate(sorted(document.pages, key=lambda p: p.page_no)):
            has_text = bool(page.canonical_text)
            has_image = page.image_blob_hash is not None
            modality = "mixed" if has_text and has_image else ("text" if has_text else "image")
            span = Locator(document=document.external_id, page_no=page.page_no)
            if has_text:
                assert page.canonical_text is not None
                span = Locator(
                    document=document.external_id,
                    page_no=page.page_no,
                    char_start=0,
                    char_end=len(page.canonical_text),
                )
            out.append(
                ChunkOut(
                    ordinal=i,
                    modality=modality,
                    spans=[span],
                    text=page.canonical_text,
                    image_blob_hash=page.image_blob_hash,
                    token_count=len(tokens(page.canonical_text)) if has_text else 1000,
                )
            )
        return out


class FakeCaptioner(_Base):
    _name = "fake_captioner"

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        digest = hashlib.sha256(target.image).hexdigest()[:12]
        ctx = " ".join(tokens(target.context_text)[:12])
        return CaptionResult(
            text=f"[fake caption {digest}] {ctx}".strip(),
            latency_ms=0.0,
            input_tokens=len(tokens(prompt)),
            output_tokens=14,
            cost_usd=0.0,
        )

    def caption_batch(self, targets: Sequence[CaptionTarget], prompt: str) -> list[CaptionResult]:
        return [self.caption(t, prompt) for t in targets]


class FakeEmbedder(_Base):
    _name = "fake_embedder"

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def params(self) -> Mapping[str, Any]:
        return {"dim": self._dim}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def normalized(self) -> bool:
        return True

    @property
    def supported_modes(self) -> frozenset[InputMode]:
        return frozenset({"text", "image", "caption", "text+caption", "text+image"})

    def _text_vec(self, text: str | None) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float64)
        for tok in tokens(text):
            v[_stable_int("tok", tok) % self._dim] += 1.0
        return v

    def _image_vec(self, image: bytes | None) -> np.ndarray:
        if image is None:
            return np.zeros(self._dim)
        rng = np.random.default_rng(_stable_int("img", image))
        return rng.standard_normal(self._dim)

    def _vec(self, text: str | None, image: bytes | None, mode: InputMode) -> np.ndarray:
        if mode not in self.supported_modes:
            raise ValueError(f"unsupported mode {mode!r}")
        if mode == "image":
            v = self._image_vec(image)
        elif mode == "text+image":
            v = self._text_vec(text) + self._image_vec(image)
        else:  # text / caption / text+caption: caller passes the right text
            v = self._text_vec(text)
        norm = np.linalg.norm(v)
        if norm == 0:
            v = np.zeros(self._dim)
            v[0] = 1.0
            norm = 1.0
        return v / norm

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        if not items:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._vec(i.text, i.image, mode) for i in items]).astype(np.float32)

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        # Queries are text; for image corpora a text query can't match a hash vector, which is
        # fine for a fake: it still exercises the pipeline deterministically.
        qmode: InputMode = "image" if mode == "image" and query.image is not None else "text"
        return self._vec(query.text, query.image, qmode).astype(np.float32)


class FakeRetriever(_Base):
    """Exact cosine search over an in-memory matrix (rows must be unit-norm)."""

    _name = "fake_exact"

    def __init__(
        self, embedder: FakeEmbedder, keys: Sequence[str], matrix: Vectors, mode: InputMode
    ) -> None:
        if len(keys) != matrix.shape[0]:
            raise ValueError("keys and matrix rows differ")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate keys")
        self._embedder = embedder
        self._keys = list(keys)
        self._m = matrix
        self._mode: InputMode = mode

    def search(self, query: QueryInput, k: int) -> list[ScoredChunk]:
        if k <= 0 or not self._keys:
            return []
        scores = self._m @ self._embedder.embed_query(query, self._mode)
        # Stable order: score desc, then key asc.
        order = sorted(range(len(self._keys)), key=lambda i: (-float(scores[i]), self._keys[i]))
        return [ScoredChunk(self._keys[i], float(scores[i])) for i in order[:k]]


class FakeReranker(_Base):
    """Scores by query-token overlap; ties broken by retrieval rank."""

    _name = "fake_overlap"

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        q = set(tokens(query.text))
        scored = [
            (len(q & set(tokens(c.text))) / (len(q) or 1), c.retrieval_rank, c.chunk_key)
            for c in candidates
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [ScoredChunk(key, score) for score, _, key in scored]


class FakePagePolicy(_Base):
    """Page-level relevance: same document and page (document-level gold matches any page)."""

    _name = "fake_page"

    def covers(self, chunk_spans: Sequence[Locator], gold: GoldItem) -> bool:
        g = gold.locator
        return any(
            s.document == g.document and (g.page_no is None or s.page_no == g.page_no)
            for s in chunk_spans
        )
