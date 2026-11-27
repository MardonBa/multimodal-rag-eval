"""Registry entries for the rerankers (DESIGN.md §6.3 `model` table)."""

from __future__ import annotations

from mmrag.core.registry import REGISTRY, ModelSpec

D1_REVISION = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        slug="d1-2b",
        role="reranker",
        provider="liquidai",
        model_id="LiquidAI/d1-2B",
        execution="local",
        modalities=frozenset({"text", "image"}),
        revision=D1_REVISION,
        license="lfm1.0",
        capabilities={"kind": "decision", "runtime": "transformers", "trust_remote_code": True},
    ),
    ModelSpec(
        slug="d1-2b-llamacpp",
        role="reranker",
        provider="liquidai",
        model_id="LiquidAI/d1-2B-GGUF:Q8_0",
        execution="local",
        modalities=frozenset({"text", "image"}),
        revision=None,  # pin the GGUF commit and the llama.cpp build before using in a run
        license="lfm1.0",
        capabilities={"kind": "decision", "runtime": "llama.cpp", "endpoint": "/v1/systemone"},
    ),
    ModelSpec(
        slug="jev",
        role="reranker",
        provider="typesafe",
        model_id="jev-1.14.0",
        execution="api",
        modalities=frozenset({"text"}),
        revision="jev-1.14.0",
        license=None,
        capabilities={"kind": "decision", "routes": ["typesafe", "openrouter"]},
    ),
    ModelSpec(
        slug="bge-reranker-v2-m3",
        role="reranker",
        provider="baai",
        model_id="BAAI/bge-reranker-v2-m3",
        execution="local",
        modalities=frozenset({"text"}),
        revision=BGE_REVISION,
        license="apache-2.0",
        capabilities={"kind": "cross_encoder", "runtime": "sentence-transformers"},
    ),
)


def register_all() -> None:
    for spec in SPECS:
        REGISTRY.register(spec)
