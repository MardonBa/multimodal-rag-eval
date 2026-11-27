"""OpenAI text-embedding-3 embedder (API; `dimensions` param for sub-native dims)."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import openai
import tiktoken

from mmrag.embed.specs import OPENAI_NATIVE_DIM, OPENAI_PRICE_PER_1M
from mmrag.interfaces.protocols import Vectors
from mmrag.interfaces.types import EmbedInput, InputMode, QueryInput

TEXT_MODES: frozenset[InputMode] = frozenset({"text", "caption", "text+caption"})
MAX_INPUT_TOKENS = 8191
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


class MissingApiKeyError(RuntimeError):
    """Raised when an API-backed embedder is built without its key; callers skip on this."""


class OpenAIEmbedder:
    def __init__(
        self,
        model_id: str = "text-embedding-3-large",
        *,
        dimensions: int | None = None,
        request_batch_size: int = 128,
        max_retries: int = 6,
        base_delay_s: float = 1.0,
        client: openai.OpenAI | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if model_id not in OPENAI_NATIVE_DIM:
            raise ValueError(f"unknown OpenAI embedding model {model_id!r}")
        native = OPENAI_NATIVE_DIM[model_id]
        if dimensions is not None and not 0 < dimensions <= native:
            raise ValueError(f"dimensions must be in 1..{native}, got {dimensions}")
        if client is None:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                raise MissingApiKeyError("OPENAI_API_KEY is not set; OpenAI embedders are skipped")
            client = openai.OpenAI(api_key=key, max_retries=0)
        self._client = client
        self._model_id = model_id
        self._native = native
        self._dimensions = dimensions if dimensions and dimensions < native else None
        self._request_batch_size = request_batch_size
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._sleep = sleep
        self._price = OPENAI_PRICE_PER_1M[model_id]
        self._enc = tiktoken.get_encoding("cl100k_base")
        self._usage: dict[str, float] = {
            "tokens": 0,
            "cost_usd": 0.0,
            "retries": 0,
            "n_truncated": 0,
            "requests": 0,
        }

    # ---- identity
    @property
    def name(self) -> str:
        return "openai-te3-" + self._model_id.rsplit("-", 1)[-1]

    @property
    def version(self) -> str:
        return "1"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"model": self._model_id, "dimensions": self._dimensions or self._native}

    @property
    def dim(self) -> int:
        return self._dimensions or self._native

    @property
    def native_dim(self) -> int:
        return self._native

    @property
    def normalized(self) -> bool:
        return True

    @property
    def supported_modes(self) -> frozenset[InputMode]:
        return TEXT_MODES

    @property
    def usage(self) -> Mapping[str, float]:
        """Cumulative counters (tokens, cost_usd, retries, n_truncated, requests)."""
        return dict(self._usage)

    # ---- embedding
    def _truncate(self, text: str) -> str:
        ids = self._enc.encode(text, disallowed_special=())
        if len(ids) <= MAX_INPUT_TOKENS:
            return text
        self._usage["n_truncated"] += 1
        return self._enc.decode(ids[:MAX_INPUT_TOKENS])

    def _request(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self._model_id, "input": texts}
        if self._dimensions is not None:
            kwargs["dimensions"] = self._dimensions
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.embeddings.create(encoding_format="float", **kwargs)
            except _RETRYABLE:
                if attempt == self._max_retries:
                    raise
                self._usage["retries"] += 1
                self._sleep(self._base_delay_s * 2**attempt * (0.5 + random.random() / 2))
                continue
            self._usage["requests"] += 1
            tokens = resp.usage.total_tokens if resp.usage else 0
            self._usage["tokens"] += tokens
            self._usage["cost_usd"] += tokens * self._price / 1e6
            ordered = sorted(resp.data, key=lambda d: d.index)
            return [list(d.embedding) for d in ordered]
        raise AssertionError("unreachable")

    def _embed_texts(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prepared = [self._truncate(t) if t.strip() else " " for t in texts]
        rows: list[list[float]] = []
        for i in range(0, len(prepared), self._request_batch_size):
            rows.extend(self._request(prepared[i : i + self._request_batch_size]))
        m = np.asarray(rows, dtype=np.float64)
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        return m.astype(np.float32)

    def _check_mode(self, mode: InputMode) -> None:
        if mode not in TEXT_MODES:
            raise ValueError(f"{self.name} supports {sorted(TEXT_MODES)}, not {mode!r}")

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        self._check_mode(mode)
        return self._embed_texts([i.text or "" for i in items])

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        self._check_mode(mode)
        return self._embed_texts([query.text or ""])[0]
