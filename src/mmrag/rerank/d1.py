"""Liquid d1-2B decision reranker (Transformers, in-process).

Each candidate gets the same yes/no relevance question; all candidates go to the model in ONE
`system_one_batch` call (the model packs them into batches under its own token budget). The
score is P(yes). `trust_remote_code` runs code from the model repo, so it is only ever enabled
together with the revision pinned in the registry.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from PIL import Image

from mmrag.core.registry import REGISTRY
from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.rerank import templates
from mmrag.rerank.base import IMAGE_MODES, RerankerBase, order_by_score
from mmrag.rerank.systemone import image_for, state_for

SLUG = "d1-2b"


def resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_d1_model(device: str | None = None, *, compile: bool = False) -> Any:
    """Load d1-2B at the pinned revision (the only place `trust_remote_code=True` is passed)."""
    import torch
    from transformers import AutoModel

    spec = REGISTRY.get(SLUG)
    revision = spec.require_pinned()
    device = device or resolve_device()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModel.from_pretrained(
        spec.model_id, trust_remote_code=True, dtype=dtype, revision=revision
    ).to(device)
    if compile:
        model.compile()
    return model


def cap_pixels(image: Any, max_pixels: int | None) -> Any:
    """`image` scaled down (aspect kept) to at most `max_pixels` pixels; smaller ones are kept."""
    if image is None or max_pixels is None:
        return image
    width, height = image.size
    if width * height <= max_pixels:
        return image
    scale = (max_pixels / (width * height)) ** 0.5
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS
    )


class D1Reranker(RerankerBase):
    _name = SLUG
    kind = "decision"

    def __init__(
        self,
        *,
        input_mode: InputMode = "text",
        prompt_version: str = templates.RELEVANCE_V1,
        device: str | None = None,
        compile: bool = False,
        max_pixels: int | None = None,
        token_budget: int | None = None,
        model: Any = None,
    ) -> None:
        super().__init__(input_mode=input_mode)
        templates.questions(prompt_version)  # validates the version
        spec = REGISTRY.get(SLUG)
        self.prompt_version = prompt_version
        self._device = device
        self._compile = compile
        self._max_pixels = max_pixels
        self._token_budget = token_budget
        self._model = model
        self._params.update(
            {
                "prompt_version": prompt_version,
                "batch_mode": "packed",
                "includes_network": False,
                "runtime": "transformers",
                "revision": spec.revision,
                "compile": compile,
                "max_pixels": max_pixels,  # None: the model's own cap (~1024 x 1024)
            }
        )
        if token_budget is not None:
            # Padded tokens per forward pass (the model's default is 65,536). Only changes how the
            # candidates are batched, not what is scored; long OCR pages at the default exhaust a
            # 24 GB Mac. Left out of the params when unset so earlier run hashes are unchanged.
            self._params["token_budget"] = token_budget

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = load_d1_model(self._device, compile=self._compile)
            if self._token_budget is not None:
                self._model.engine.token_budget = self._token_budget
        return self._model

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        self._prepare(candidates, input_mode)
        if not candidates:
            return []
        questions = templates.questions(self.prompt_version)
        requests: list[tuple[Any, ...]] = []
        for c in candidates:
            state = state_for(query, c, input_mode)
            if input_mode in IMAGE_MODES:
                image = cap_pixels(image_for(c, input_mode), self._max_pixels)
                requests.append((state, questions, [image]))
            else:
                requests.append((state, questions))
        kwargs: dict[str, Any] = {}
        if templates.is_graded(self.prompt_version):
            kwargs["score_readout"] = "mean"
        start = time.perf_counter()
        responses = self.model.system_one_batch(requests, **kwargs)
        self.stats.last_ms = (time.perf_counter() - start) * 1000
        self.stats.calls += 1
        self.stats.requests += len(requests)
        scores = [
            templates.answer_score(r["answers"][templates.QUESTION_NAME], self.prompt_version)
            for r in responses
        ]
        return order_by_score(candidates, scores)
