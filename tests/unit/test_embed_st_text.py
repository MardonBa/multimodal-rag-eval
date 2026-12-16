"""Registry and factory wiring for the text-only sentence-transformers embedders (no download)."""

from __future__ import annotations

import pytest

from mmrag.core.registry import REGISTRY
from mmrag.embed import get_embedder
from mmrag.embed.st_text import QWEN3_QUERY_PROMPT, ST_MODELS


@pytest.mark.parametrize("slug", sorted(ST_MODELS))
def test_registered_with_pinned_revision_and_text_only(slug: str) -> None:
    spec = REGISTRY.get(slug)
    assert spec.role == "embedder" and spec.modalities == frozenset({"text"})
    assert spec.revision is not None and len(spec.revision) == 40
    e = get_embedder(slug, device="cpu")
    assert e.name == slug and e.dim == ST_MODELS[slug].dim
    assert set(e.supported_modes) == {"text", "caption"}
    with pytest.raises(ValueError):
        e.embed_corpus([], "image")


def test_query_prompt_is_part_of_params() -> None:
    qwen = get_embedder("qwen3-embedding-0.6b", device="cpu")
    assert qwen.params["query_prompt"] == QWEN3_QUERY_PROMPT
    assert get_embedder("bge-m3", device="cpu").params["query_prompt"] == ""
    custom = get_embedder("qwen3-embedding-0.6b", device="cpu", query_prompt="Q: ")
    assert custom.params["query_prompt"] == "Q: "
