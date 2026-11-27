"""The Phase 1 chunkers: `page_image` and `fixed_tokens` (DESIGN.md §4, IMPLEMENTATION.md WS-B)."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from itertools import accumulate
from typing import Any

import tiktoken

from mmrag.interfaces.protocols import Chunker
from mmrag.interfaces.types import ChunkOut, DocumentInput, Locator, Modality, PageInput

ENCODING_NAME = "o200k_base"
DEFAULT_SIZE = 512
DEFAULT_OVERLAP = 64


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    return len(_encoding().encode_ordinary(text))


def _has_text(page: PageInput) -> bool:
    return bool(page.canonical_text and page.canonical_text.strip())


class PageImageChunker:
    """Exactly one chunk per page.

    The chunk carries the page image and, when the page has canonical text, that text too
    (modality `mixed`), so `text` input mode also works on page chunks. With text, the single
    span covers the page's whole char range (same as `FakeChunker`): it is still a page-level
    hit and also covers any span-level gold on the page. Without text the span is page-level.
    """

    name = "page_image"
    version = "1"

    @property
    def params(self) -> Mapping[str, Any]:
        return {}

    def chunk(self, document: DocumentInput) -> list[ChunkOut]:
        out: list[ChunkOut] = []
        for page in sorted(document.pages, key=lambda p: p.page_no):
            text = page.canonical_text if page.canonical_text else None
            has_image = page.image_blob_hash is not None
            if text is None and not has_image:
                continue
            modality: Modality = (
                "mixed"
                if text is not None and has_image
                else ("text" if text is not None else "image")
            )
            span = Locator(document=document.external_id, page_no=page.page_no)
            if text is not None:
                span = Locator(
                    document=document.external_id,
                    page_no=page.page_no,
                    char_start=0,
                    char_end=len(text),
                )
            out.append(
                ChunkOut(
                    ordinal=len(out),
                    modality=modality,
                    spans=[span],
                    text=text,
                    image_blob_hash=page.image_blob_hash,
                    token_count=count_tokens(text) if text is not None else None,
                )
            )
        return out


class FixedTokensChunker:
    """Sliding windows of `size` o200k_base tokens with `overlap` tokens shared by neighbours.

    Never crosses a page boundary. Each chunk has one char span into the page's canonical text
    and `text == canonical_text[char_start:char_end]`. A token window can start or end inside a
    multi-byte character; the span is then widened to the whole character so the slice stays
    valid text. `token_count` is the window length (<= size).
    """

    name = "fixed_tokens"
    version = "1"

    def __init__(self, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        if not 0 <= overlap < size:
            raise ValueError(f"overlap must be in [0, size), got {overlap} with size {size}")
        self._size = size
        self._overlap = overlap

    @property
    def params(self) -> Mapping[str, Any]:
        return {"size": self._size, "overlap": self._overlap}

    def chunk(self, document: DocumentInput) -> list[ChunkOut]:
        out: list[ChunkOut] = []
        for page in sorted(document.pages, key=lambda p: p.page_no):
            if not _has_text(page):
                continue
            assert page.canonical_text is not None
            self._chunk_page(document.external_id, page, page.canonical_text, out)
        return out

    def _chunk_page(self, document: str, page: PageInput, text: str, out: list[ChunkOut]) -> None:
        enc = _encoding()
        tokens = enc.encode_ordinary(text)
        # byte_ends[i] = end offset (in UTF-8 bytes) of token i.
        byte_ends = list(accumulate(len(b) for b in enc.decode_tokens_bytes(tokens)))
        char_of_byte = _char_index_by_byte(text)
        n = len(tokens)
        step = self._size - self._overlap
        start = 0
        while start < n:
            end = min(start + self._size, n)
            byte_start = byte_ends[start - 1] if start else 0
            byte_end = byte_ends[end - 1]
            char_start = char_of_byte[byte_start]
            char_end = char_of_byte[byte_end - 1] + 1  # whole char holding the last byte
            out.append(
                ChunkOut(
                    ordinal=len(out),
                    modality="text",
                    spans=[
                        Locator(
                            document=document,
                            page_no=page.page_no,
                            char_start=char_start,
                            char_end=char_end,
                        )
                    ],
                    text=text[char_start:char_end],
                    token_count=end - start,
                    metadata={"token_start": start, "token_end": end},
                )
            )
            if end == n:
                break
            start += step


def _char_index_by_byte(text: str) -> list[int]:
    """For each UTF-8 byte offset of `text`, the index of the character containing it."""
    if text.isascii():
        return list(range(len(text)))
    index: list[int] = []
    for i, ch in enumerate(text):
        index.extend([i] * len(ch.encode("utf-8")))
    return index


def get_chunker(name: str, params: Mapping[str, Any] | None = None) -> Chunker:
    """Build a chunker by name; unknown names or params raise ValueError."""
    given = dict(params or {})
    if name == "page_image":
        if given:
            raise ValueError(f"page_image takes no params, got {sorted(given)}")
        return PageImageChunker()
    if name == "fixed_tokens":
        unknown = set(given) - {"size", "overlap"}
        if unknown:
            raise ValueError(f"unknown fixed_tokens params {sorted(unknown)}")
        return FixedTokensChunker(
            size=int(given.get("size", DEFAULT_SIZE)),
            overlap=int(given.get("overlap", DEFAULT_OVERLAP)),
        )
    raise ValueError(f"unknown chunker {name!r}; available: fixed_tokens, page_image")
