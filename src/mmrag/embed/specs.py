"""Model registry entries for the embedders in this package (DESIGN.md §6.3 `model`)."""

from __future__ import annotations

from mmrag.core.registry import REGISTRY, ModelSpec

GEMMA_MODEL_ID = "google/embeddinggemma-2"
GEMMA_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
GEMMA_DIMS = (768, 512, 256, 128)
GEMMA_MAX_TOKENS = 8192

# USD per 1M input tokens (OpenAI list prices for the text-embedding-3 family).
OPENAI_PRICE_PER_1M: dict[str, float] = {
    "text-embedding-3-large": 0.13,
    "text-embedding-3-small": 0.02,
}
OPENAI_NATIVE_DIM: dict[str, int] = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
}

GEMMA_SPEC = ModelSpec(
    slug="embeddinggemma-2",
    role="embedder",
    provider="google",
    model_id=GEMMA_MODEL_ID,
    execution="local",
    modalities=frozenset({"text", "image"}),
    revision=GEMMA_REVISION,
    license="Apache-2.0",
    capabilities={
        "native_dim": 768,
        "supported_dims": list(GEMMA_DIMS),
        "mrl": True,
        "max_input_tokens": GEMMA_MAX_TOKENS,
        "multi_vector": False,
    },
)

OPENAI_SPECS = tuple(
    ModelSpec(
        slug=slug,
        role="embedder",
        provider="openai",
        model_id=model_id,
        execution="api",
        modalities=frozenset({"text"}),
        revision=model_id,
        capabilities={
            "native_dim": OPENAI_NATIVE_DIM[model_id],
            "supported_dims": [OPENAI_NATIVE_DIM[model_id], 1024, 512, 256],
            "mrl": True,
            "max_input_tokens": 8191,
            "multi_vector": False,
            "usd_per_1m_tokens": OPENAI_PRICE_PER_1M[model_id],
        },
    )
    for slug, model_id in (
        ("openai-te3-large", "text-embedding-3-large"),
        ("openai-te3-small", "text-embedding-3-small"),
    )
)

FAKE_SPEC = ModelSpec(
    slug="fake_embedder",
    role="embedder",
    provider="mmrag",
    model_id="fake",
    execution="local",
    modalities=frozenset({"text", "image"}),
    revision="1",
    capabilities={"native_dim": 64, "mrl": False, "multi_vector": False},
)


def _st_specs() -> tuple[ModelSpec, ...]:
    from mmrag.embed.st_text import ST_MODELS

    return tuple(
        ModelSpec(
            slug=m.slug,
            role="embedder",
            provider=m.model_id.split("/")[0].lower(),
            model_id=m.model_id,
            execution="local",
            modalities=frozenset({"text"}),
            revision=m.revision,
            license=m.license,
            capabilities={
                "native_dim": m.dim,
                "supported_dims": [m.dim],
                "mrl": False,
                "max_input_tokens": m.max_tokens,
                "multi_vector": False,
            },
        )
        for m in ST_MODELS.values()
    )


def register_specs() -> None:
    for spec in (GEMMA_SPEC, *OPENAI_SPECS, *_st_specs(), FAKE_SPEC):
        REGISTRY.register(spec, replace=True)
