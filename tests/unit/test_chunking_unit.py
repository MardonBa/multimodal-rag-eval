from __future__ import annotations

from itertools import pairwise

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mmrag.chunking import FixedTokensChunker, PageImageChunker, get_chunker
from mmrag.chunking.chunkers import count_tokens
from mmrag.interfaces.contracts.kits import ChunkerContract
from mmrag.interfaces.types import DocumentInput, PageInput


class TestPageImageContract(ChunkerContract):
    def make(self) -> PageImageChunker:
        return PageImageChunker()


class TestFixedTokensContract(ChunkerContract):
    def make(self) -> FixedTokensChunker:
        return FixedTokensChunker(size=16, overlap=4)


def _doc(*pages: PageInput) -> DocumentInput:
    return DocumentInput(external_id="d", pages=pages)


def _page(no: int, text: str | None, blob: str | None = None) -> PageInput:
    return PageInput(page_no=no, corpus_id=f"d-{no}", canonical_text=text, image_blob_hash=blob)


TEXT = st.lists(
    st.one_of(
        st.characters(codec="utf-8", exclude_categories=("Cs",)),
        st.sampled_from(["é", "😀", "中文", " ", "\n", "\t", "  ", "\u00a0", "e\u0301"]),
    ),
    max_size=300,
).map("".join)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(text=TEXT, size=st.integers(1, 40), data=st.data())
def test_fixed_tokens_properties(text: str, size: int, data: st.DataObject) -> None:
    overlap = data.draw(st.integers(0, size - 1))
    chunks = FixedTokensChunker(size, overlap).chunk(_doc(_page(1, text)))
    if not text.strip():
        assert chunks == []
        return
    assert chunks
    for c in chunks:
        (span,) = c.spans
        assert span.char_start is not None and span.char_end is not None
        assert text[span.char_start : span.char_end] == c.text
        assert c.token_count is not None and 1 <= c.token_count <= size
    for prev, nxt in pairwise(chunks):
        assert prev.metadata["token_end"] - nxt.metadata["token_start"] == overlap
        assert prev.spans[0].char_start is not None and nxt.spans[0].char_start is not None
        assert nxt.spans[0].char_start >= prev.spans[0].char_start
    assert chunks[0].metadata["token_start"] == 0
    assert chunks[-1].metadata["token_end"] == count_tokens(text)
    assert chunks[0].spans[0].char_start == 0
    assert chunks[-1].spans[0].char_end == len(text)


def test_fixed_tokens_window_arithmetic() -> None:
    text = " ".join(f"w{i}" for i in range(200))
    chunks = FixedTokensChunker(32, 8).chunk(_doc(_page(1, text)))
    assert all(c.token_count is not None and c.token_count <= 32 for c in chunks)
    starts = [c.metadata["token_start"] for c in chunks]
    assert starts == list(range(0, starts[-1] + 1, 24))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_fixed_tokens_never_crosses_pages_and_skips_textless() -> None:
    doc = _doc(_page(1, "alpha beta gamma delta " * 20), _page(2, None, "h"), _page(3, "tail"))
    chunks = FixedTokensChunker(8, 2).chunk(doc)
    assert {c.spans[0].page_no for c in chunks} == {1, 3}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    last = chunks[-1]
    assert last.text == "tail" and last.spans[0].page_no == 3


def test_fixed_tokens_multibyte_split_widens_to_char() -> None:
    text = "😀" * 30  # emoji tokens often span several tokens
    chunks = FixedTokensChunker(3, 1).chunk(_doc(_page(1, text)))
    for c in chunks:
        s = c.spans[0]
        assert text[s.char_start : s.char_end] == c.text


def test_page_image_modalities_and_spans() -> None:
    doc = _doc(_page(1, "hello", "h1"), _page(2, None, "h2"), _page(3, "only text"))
    c1, c2, c3 = PageImageChunker().chunk(doc)
    assert (c1.modality, c2.modality, c3.modality) == ("mixed", "image", "text")
    assert c1.image_blob_hash == "h1" and c1.text == "hello"
    assert (c1.spans[0].char_start, c1.spans[0].char_end) == (0, 5)
    assert c2.spans[0].page_no == 2 and c2.spans[0].char_start is None
    assert c2.text is None and c3.image_blob_hash is None


def test_get_chunker_validation() -> None:
    assert dict(get_chunker("fixed_tokens").params) == {"size": 512, "overlap": 64}
    assert dict(get_chunker("fixed_tokens", {"size": "100", "overlap": 0}).params) == {
        "size": 100,
        "overlap": 0,
    }
    with pytest.raises(ValueError):
        get_chunker("nope")
    with pytest.raises(ValueError):
        get_chunker("fixed_tokens", {"size": 10, "overlap": 10})
    with pytest.raises(ValueError):
        get_chunker("fixed_tokens", {"bogus": 1})
    with pytest.raises(ValueError):
        get_chunker("page_image", {"size": 1})
