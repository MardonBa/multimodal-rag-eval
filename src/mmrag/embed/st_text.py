"""Text-only sentence-transformers embedders, added as reference points against published scores.

The ViDoRe V3 paper (arXiv 2601.08620, Table 9) reports nDCG@10 for Qwen3-Embedding-0.6B and
BGE-M3 over page Markdown with English queries, so running them here checks that this harness
reproduces published numbers. Both are text-only: `text` and `caption` modes.

Qwen3 queries carry an instruction prompt (the model's own default `query` prompt unless
`query_prompt` is given); documents get none. BGE-M3 (dense head) uses no prompts.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mmrag.embed.gemma import resolve_device, resolve_dtype
from mmrag.interfaces.protocols import Vectors
from mmrag.interfaces.types import EmbedInput, InputMode, QueryInput

TEXT_MODES: frozenset[InputMode] = frozenset({"text", "caption"})  # type: ignore[assignment]

QWEN3_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


@dataclass(frozen=True)
class STModel:
    slug: str
    model_id: str
    revision: str
    dim: int
    max_tokens: int
    license: str
    query_prompt: str = ""


ST_MODELS: dict[str, STModel] = {
    m.slug: m
    for m in (
        STModel(
            slug="qwen3-embedding-0.6b",
            model_id="Qwen/Qwen3-Embedding-0.6B",
            revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            dim=1024,
            max_tokens=8192,
            license="Apache-2.0",
            query_prompt=QWEN3_QUERY_PROMPT,
        ),
        STModel(
            slug="bge-m3",
            model_id="BAAI/bge-m3",
            revision="5617a9f61b028005a4858fdac845db406aefb181",
            dim=1024,
            max_tokens=8192,
            license="MIT",
        ),
    )
}


class SentenceTransformerTextEmbedder:
    def __init__(
        self,
        slug: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 8,
        max_tokens: int | None = None,
        query_prompt: str | None = None,
    ) -> None:
        if slug not in ST_MODELS:
            raise KeyError(f"unknown sentence-transformers embedder {slug!r}")
        self._spec = ST_MODELS[slug]
        self._device = resolve_device(device)
        self._dtype = resolve_dtype(dtype, self._device)
        self._batch_size = batch_size
        self._max_tokens = max_tokens or self._spec.max_tokens
        self._query_prompt = self._spec.query_prompt if query_prompt is None else query_prompt
        self._model: Any = None
        self._usage: dict[str, float] = {"tokens": 0, "n_truncated": 0, "cost_usd": 0.0}
        self.load_s: float | None = None

    # ---- identity
    @property
    def name(self) -> str:
        return self._spec.slug

    @property
    def version(self) -> str:
        return "1"

    @property
    def params(self) -> Mapping[str, Any]:
        return {
            "model": self._spec.model_id,
            "revision": self._spec.revision,
            "dtype": self._dtype,
            "max_tokens": self._max_tokens,
            "query_prompt": self._query_prompt,
        }

    @property
    def dim(self) -> int:
        return self._spec.dim

    @property
    def native_dim(self) -> int:
        return self._spec.dim

    @property
    def normalized(self) -> bool:
        return True

    @property
    def supported_modes(self) -> frozenset[InputMode]:
        return TEXT_MODES

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def usage(self) -> Mapping[str, float]:
        return dict(self._usage)

    # ---- model
    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, Any] = {
            "revision": self._spec.revision,
            "device": self._device,
            "model_kwargs": {"torch_dtype": getattr(torch, self._dtype)},
        }
        t0 = time.perf_counter()
        try:
            model = SentenceTransformer(self._spec.model_id, local_files_only=True, **kwargs)
        except OSError:
            model = SentenceTransformer(self._spec.model_id, **kwargs)
        model.max_seq_length = self._max_tokens
        self.load_s = time.perf_counter() - t0
        self._model = model
        return model

    def load(self) -> None:
        self._load()

    def close(self) -> None:
        self._model = None
        import gc

        gc.collect()
        try:
            import torch

            if self._device == "mps":
                torch.mps.empty_cache()
        except (ImportError, RuntimeError):
            pass

    def _count(self, texts: Sequence[str]) -> None:
        tok = self._load().tokenizer
        for t in texts:
            n = len(tok(t, add_special_tokens=False)["input_ids"])
            self._usage["tokens"] += min(n, self._max_tokens)
            if n > self._max_tokens:
                self._usage["n_truncated"] += 1

    def _encode(self, texts: list[str], prompt: str = "") -> Vectors:
        out = self._load().encode(
            texts,
            prompt=prompt or None,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(out, dtype=np.float64)
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        return arr.astype(np.float32)

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        if mode not in TEXT_MODES:
            raise ValueError(f"{self.name} is text-only; unsupported mode {mode!r}")
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        texts = [i.text or "" for i in items]
        self._count(texts)
        # Longest first keeps padding low within a batch; restore the input order after.
        order = sorted(range(len(texts)), key=lambda k: -len(texts[k]))
        vecs = self._encode([texts[k] for k in order])
        out = np.empty_like(vecs)
        out[order] = vecs
        return out

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        if mode not in TEXT_MODES:
            raise ValueError(f"{self.name} is text-only; unsupported mode {mode!r}")
        if query.text is None:
            raise ValueError(f"{self.name} needs query text")
        return self._encode([query.text], self._query_prompt)[0]
