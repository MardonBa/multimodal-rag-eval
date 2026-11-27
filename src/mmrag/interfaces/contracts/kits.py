"""Contract kits (see package docstring). Each kit's guarantees match IMPLEMENTATION.md §3.2."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from mmrag.core.hashing import config_hash
from mmrag.interfaces.contract_v1 import minimal_validate
from mmrag.interfaces.contracts.samples import samples
from mmrag.interfaces.protocols import (
    Captioner,
    Chunker,
    DatasetAdapter,
    Embedder,
    RelevancePolicy,
    Reranker,
    Retriever,
)
from mmrag.interfaces.types import (
    INPUT_MODES,
    CaptionTarget,
    GoldItem,
    InputMode,
    Locator,
    QueryInput,
    RerankCandidate,
)


class _Identity:
    """Shared checks: name/version/params exist and produce a stable config hash."""

    def make(self) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def test_identity_hashable(self) -> None:
        c = self.make()
        assert c.name and c.version
        h1 = config_hash(c.name, c.version, dict(c.params))
        h2 = config_hash(self.make().name, self.make().version, dict(self.make().params))
        assert h1 == h2


# --------------------------------------------------------------------------- DatasetAdapter


class AdapterContract(_Identity):
    """Override `make()` and `source()` (a source the adapter can load offline in tests)."""

    def source(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def test_protocol(self) -> None:
        assert isinstance(self.make(), DatasetAdapter)

    def test_output_passes_contract(self) -> None:
        tables = self.make().load(self.source())
        assert minimal_validate(tables) == []
        assert tables.corpus and tables.queries and tables.qrels

    def test_deterministic(self) -> None:
        assert self.make().load(self.source()) == self.make().load(self.source())


# --------------------------------------------------------------------------- Chunker


class ChunkerContract(_Identity):
    def test_protocol(self) -> None:
        assert isinstance(self.make(), Chunker)

    def test_spans_valid_and_text_round_trips(self) -> None:
        for doc in samples().documents:
            pages = {p.page_no: p for p in doc.pages}
            chunks = self.make().chunk(doc)
            assert chunks, f"no chunks for {doc.external_id}"
            assert sorted(c.ordinal for c in chunks) == list(range(len(chunks)))
            for c in chunks:
                assert c.spans, "every chunk needs >= 1 span"
                assert c.text is not None or c.image_blob_hash is not None
                assert c.modality in ("text", "image", "mixed")
                if c.modality == "text":
                    assert c.text is not None
                if c.modality == "image":
                    assert c.image_blob_hash is not None
                for s in c.spans:
                    assert s.document == doc.external_id
                    if s.page_no is not None:
                        assert s.page_no in pages
                    if s.char_start is not None:
                        assert s.char_end is not None and s.page_no is not None
                        canon = pages[s.page_no].canonical_text or ""
                        assert 0 <= s.char_start <= s.char_end <= len(canon)
                        assert c.text is not None
                        assert canon[s.char_start : s.char_end] in c.text
                    for box in s.bboxes or ():
                        assert all(0.0 <= v <= 1.0 for v in box)
                char_spans = [s for s in c.spans if s.char_start is not None]
                if c.text is not None and len(c.spans) == 1 and char_spans:
                    s = char_spans[0]
                    assert s.page_no is not None
                    canon = pages[s.page_no].canonical_text or ""
                    assert canon[s.char_start : s.char_end] == c.text

    def test_deterministic(self) -> None:
        doc = samples().documents[0]
        assert self.make().chunk(doc) == self.make().chunk(doc)


# --------------------------------------------------------------------------- Captioner


class CaptionerContract(_Identity):
    #: Set False for remote/LLM captioners whose text can vary between calls.
    deterministic_output: ClassVar[bool] = True
    prompt: ClassVar[str] = "Describe this page for a search index."

    def _target(self, i: int = 0) -> CaptionTarget:
        row = [r for r in samples().tables.corpus if r.image][i]
        assert row.image is not None
        return CaptionTarget("page", row.corpus_id, row.image, row.text)

    def test_protocol(self) -> None:
        assert isinstance(self.make(), Captioner)

    def test_caption_records_usage(self) -> None:
        res = self.make().caption(self._target(), self.prompt)
        assert res.text.strip()
        assert res.latency_ms >= 0
        for v in (res.input_tokens, res.output_tokens):
            assert v is None or v >= 0

    def test_batch_matches_single(self) -> None:
        targets = [self._target(0), self._target(1)]
        batch = self.make().caption_batch(targets, self.prompt)
        assert len(batch) == len(targets)
        if self.deterministic_output:
            assert [b.text for b in batch] == [
                self.make().caption(t, self.prompt).text for t in targets
            ]


# --------------------------------------------------------------------------- Embedder


class EmbedderContract(_Identity):
    def test_protocol(self) -> None:
        e = self.make()
        assert isinstance(e, Embedder)
        assert e.dim > 0
        assert e.supported_modes and set(e.supported_modes) <= INPUT_MODES

    def _items(self, mode: InputMode) -> list[Any]:
        s = samples()
        return list(s.image_items[:4] if mode == "image" else s.text_items[:4])

    def test_shapes_dtype_norm(self) -> None:
        e = self.make()
        for mode in sorted(e.supported_modes):
            if mode not in ("text", "image"):
                continue
            m = e.embed_corpus(self._items(mode), mode)  # type: ignore[arg-type]
            assert m.shape == (4, e.dim) and m.dtype == np.float32
            q = e.embed_query(samples().queries[0], mode)  # type: ignore[arg-type]
            assert q.shape == (e.dim,) and q.dtype == np.float32
            if e.normalized:
                np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)
                assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5

    def test_empty_input(self) -> None:
        e = self.make()
        mode = sorted(e.supported_modes)[0]
        assert e.embed_corpus([], mode).shape == (0, e.dim)

    def test_deterministic(self) -> None:
        mode: InputMode = "text" if "text" in self.make().supported_modes else "image"
        a = self.make().embed_corpus(self._items(mode), mode)
        b = self.make().embed_corpus(self._items(mode), mode)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_unsupported_mode_raises(self) -> None:
        e = self.make()
        unsupported = sorted(INPUT_MODES - set(e.supported_modes))
        if not unsupported:
            pytest.skip("embedder supports every input mode")
        with pytest.raises(ValueError):
            e.embed_corpus(self._items("text"), unsupported[0])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- Retriever


class RetrieverContract(_Identity):
    """`make()` must return a retriever already built over tiny_mm."""

    def test_protocol(self) -> None:
        assert isinstance(self.make(), Retriever)

    def test_results_well_formed(self) -> None:
        r = self.make()
        for q in samples().queries:
            for k in (1, 5, 10):
                res = r.search(q, k)
                assert len(res) <= k
                keys = [x.chunk_key for x in res]
                assert len(keys) == len(set(keys)), "duplicate chunks"
                scores = [x.score for x in res]
                assert scores == sorted(scores, reverse=True), "scores must be non-increasing"

    def test_k_zero(self) -> None:
        assert self.make().search(samples().queries[0], 0) == []

    def test_deterministic(self) -> None:
        q = samples().queries[0]
        assert self.make().search(q, 10) == self.make().search(q, 10)


# --------------------------------------------------------------------------- Reranker


class RerankerContract(_Identity):
    input_mode: ClassVar[InputMode] = "text"

    def _candidates(self, n: int = 10) -> list[RerankCandidate]:
        rows = samples().tables.corpus[:n]
        return [
            RerankCandidate(r.corpus_id, i + 1, 1.0 - i / 100, text=r.text, image=r.image)
            for i, r in enumerate(rows)
        ]

    def test_protocol(self) -> None:
        assert isinstance(self.make(), Reranker)

    def test_output_is_permutation(self) -> None:
        cands = self._candidates()
        for q in samples().queries[:4]:
            out = self.make().rerank(q, cands, self.input_mode)
            assert sorted(x.chunk_key for x in out) == sorted(c.chunk_key for c in cands)

    def test_ties_broken_by_retrieval_rank(self) -> None:
        row = samples().tables.corpus[0]
        cands = [
            RerankCandidate(f"dup{i}", i + 1, 0.5, text=row.text, image=row.image) for i in range(5)
        ]
        out = self.make().rerank(samples().queries[0], cands, self.input_mode)
        assert [x.chunk_key for x in out] == [f"dup{i}" for i in range(5)]

    def test_empty(self) -> None:
        assert self.make().rerank(QueryInput("q", text="x"), [], self.input_mode) == []


# --------------------------------------------------------------------------- RelevancePolicy


class RelevancePolicyContract(_Identity):
    def test_protocol(self) -> None:
        assert isinstance(self.make(), RelevancePolicy)

    def test_page_gold_matches_same_page_only(self) -> None:
        p = self.make()
        gold = GoldItem(Locator("doc", page_no=3), 2)
        assert p.covers([Locator("doc", page_no=3)], gold)
        assert not p.covers([Locator("doc", page_no=4)], gold)
        assert not p.covers([Locator("other", page_no=3)], gold)
        assert not p.covers([], gold)

    def test_any_span_suffices(self) -> None:
        gold = GoldItem(Locator("doc", page_no=3), 1)
        spans = [Locator("doc", page_no=2), Locator("doc", page_no=3)]
        assert self.make().covers(spans, gold)

    def test_pure(self) -> None:
        p = self.make()
        for gold_items in samples().gold.values():
            for g in gold_items:
                spans = [Locator(g.locator.document, page_no=g.locator.page_no)]
                assert p.covers(spans, g) == p.covers(spans, g)
