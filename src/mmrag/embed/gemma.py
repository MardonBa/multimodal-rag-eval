"""EmbeddingGemma 2 (local, sentence-transformers): text, image, caption, text+caption, text+image.

Prefixes apply to text only: documents use the `Document` prompt, queries `SearchQuery`; images
get none. The 8,192-token context is shared across modalities, so long text is truncated (and
counted in `usage["n_truncated"]`). bfloat16 and float32 are safe; float16 is never used.
"""

from __future__ import annotations

import io
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image

from mmrag.embed.specs import GEMMA_DIMS, GEMMA_MAX_TOKENS, GEMMA_MODEL_ID, GEMMA_REVISION
from mmrag.interfaces.protocols import Vectors
from mmrag.interfaces.types import INPUT_MODES, EmbedInput, InputMode, QueryInput

DOC_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "
SOFT_TOKENS = (70, 140, 280, 560, 1120)
_RESERVED_TOKENS = 16  # BOS/EOS and prompt slack


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def resolve_dtype(dtype: str, device: str) -> str:
    if dtype == "auto":
        return DEFAULT_DTYPE.get(device, "float32")
    if dtype not in ("bfloat16", "float32"):
        raise ValueError(f"dtype must be bfloat16 or float32 (never float16), got {dtype!r}")
    return dtype


# Chosen from the MPS-vs-CPU parity check (see data/scratch/embed/dtype_probe.json).
DEFAULT_DTYPE: dict[str, str] = {"mps": "float32", "cuda": "bfloat16", "cpu": "float32"}


class EmbeddingGemma2Embedder:
    def __init__(
        self,
        *,
        device: str = "auto",
        dtype: str = "auto",
        max_soft_tokens: int = 280,
        max_tokens: int = GEMMA_MAX_TOKENS,
        batch_size: int = 16,
    ) -> None:
        if max_soft_tokens not in SOFT_TOKENS:
            raise ValueError(f"max_soft_tokens must be one of {SOFT_TOKENS}")
        self._device = resolve_device(device)
        self._dtype = resolve_dtype(dtype, self._device)
        self._max_soft_tokens = max_soft_tokens
        self._max_tokens = max_tokens
        self._batch_size = batch_size
        self._model: Any = None
        self._usage: dict[str, float] = {"tokens": 0, "n_truncated": 0, "cost_usd": 0.0}
        self.load_s: float | None = None

    # ---- identity
    @property
    def name(self) -> str:
        return "embeddinggemma-2"

    @property
    def version(self) -> str:
        return "1"

    @property
    def params(self) -> Mapping[str, Any]:
        return {
            "model": GEMMA_MODEL_ID,
            "revision": GEMMA_REVISION,
            "dtype": self._dtype,
            "max_soft_tokens": self._max_soft_tokens,
            "max_tokens": self._max_tokens,
            "doc_prompt": DOC_PREFIX,
            "query_prompt": QUERY_PREFIX,
        }

    @property
    def dim(self) -> int:
        return GEMMA_DIMS[0]

    @property
    def native_dim(self) -> int:
        return GEMMA_DIMS[0]

    @property
    def normalized(self) -> bool:
        return True

    @property
    def supported_modes(self) -> frozenset[InputMode]:
        return frozenset(INPUT_MODES)  # type: ignore[arg-type]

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
            "revision": GEMMA_REVISION,
            "device": self._device,
            "model_kwargs": {"torch_dtype": getattr(torch, self._dtype)},
            "processor_kwargs": {"max_soft_tokens": self._max_soft_tokens},
        }
        t0 = time.perf_counter()
        try:
            model = SentenceTransformer(GEMMA_MODEL_ID, local_files_only=True, **kwargs)
        except OSError:
            model = SentenceTransformer(GEMMA_MODEL_ID, **kwargs)
        model.max_seq_length = self._max_tokens
        self.load_s = time.perf_counter() - t0
        self._model = model
        return model

    def load(self) -> None:
        """Load the weights now (they otherwise load on the first embedding call)."""
        self._load()

    def close(self) -> None:
        """Free the model (call before loading another large model)."""
        self._model = None
        import gc

        gc.collect()
        try:
            import torch

            if self._device == "mps":
                torch.mps.empty_cache()
        except (ImportError, RuntimeError):
            pass

    # ---- inputs
    def _truncate(self, text: str, budget: int) -> str:
        tok = self._load().tokenizer
        ids = tok(text, add_special_tokens=False)["input_ids"]
        prefix = len(tok(DOC_PREFIX, add_special_tokens=False)["input_ids"])
        allowed = max(budget - prefix - _RESERVED_TOKENS, 1)
        self._usage["tokens"] += min(len(ids), allowed) + prefix
        if len(ids) <= allowed:
            return text
        self._usage["n_truncated"] += 1
        return str(tok.decode(ids[:allowed]))

    @staticmethod
    def _pil(data: bytes) -> Image.Image:
        return Image.open(io.BytesIO(data)).convert("RGB")

    def _encode(self, payload: list[Any], **kwargs: Any) -> Vectors:
        m = self._load()
        out = m.encode(
            payload,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            **kwargs,
        )
        arr = np.asarray(out, dtype=np.float64)
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        return arr.astype(np.float32)

    def embed_corpus(self, items: Sequence[EmbedInput], mode: InputMode) -> Vectors:
        if mode not in INPUT_MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        if mode == "image":
            for i in items:
                if i.image is None:
                    raise ValueError(f"item {i.key!r} has no image for mode 'image'")
            self._usage["tokens"] += self._max_soft_tokens * len(items)
            return self._encode([self._pil(i.image) for i in items if i.image is not None])
        if mode == "text+image":
            payload: list[Any] = []
            for i in items:
                if i.image is None:
                    raise ValueError(f"item {i.key!r} has no image for mode 'text+image'")
                budget = self._max_tokens - self._max_soft_tokens
                text = self._truncate(i.text or "", budget)
                self._usage["tokens"] += self._max_soft_tokens
                payload.append(
                    {"text": f"{DOC_PREFIX}<|image|> {text}", "image": [self._pil(i.image)]}
                )
            return self._encode(payload)
        texts = [self._truncate(i.text or "", self._max_tokens) for i in items]
        return self._encode(texts, prompt_name="Document")

    def embed_query(self, query: QueryInput, mode: InputMode) -> Vectors:
        if mode not in INPUT_MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        if query.text is None and query.image is not None:
            return self._encode([self._pil(query.image)])[0]
        return self._encode([query.text or ""], prompt_name="SearchQuery")[0]
