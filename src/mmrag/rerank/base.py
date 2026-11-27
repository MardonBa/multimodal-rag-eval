"""Shared pieces of every reranker: input validation, ordering, params, run statistics."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from PIL import Image

from mmrag.interfaces.types import INPUT_MODES, InputMode, RerankCandidate, ScoredChunk

BatchMode = Literal["packed", "concurrent", "sequential"]

TEXT_MODES: frozenset[str] = frozenset({"text", "caption", "text+caption"})
IMAGE_MODES: frozenset[str] = frozenset({"image", "text+image"})


class RerankError(RuntimeError):
    """A reranker could not score its candidates (after retries, for network rerankers)."""


class MissingApiKeyError(RerankError):
    """An API-backed reranker was used without its key in the environment."""


@dataclass
class RerankStats:
    """Cumulative counters, so the runner can record retries/errors next to latency."""

    calls: int = 0
    requests: int = 0
    retries: int = 0
    errors: int = 0
    last_retries: int = 0
    last_ms: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "calls": self.calls,
            "requests": self.requests,
            "retries": self.retries,
            "errors": self.errors,
            "last_retries": self.last_retries,
            "last_ms": self.last_ms,
        }


class RerankerBase:
    """Identity (`name`/`version`/`params`) plus the helpers every reranker needs.

    Subclasses set `_name`, `_version`, `kind`, `supported_modes`, fill `self._params` and
    implement `rerank`.
    """

    _name = "reranker"
    _version = "1"
    kind = "decision"
    supported_modes: frozenset[str] = INPUT_MODES

    def __init__(self, *, input_mode: InputMode = "text") -> None:
        self._check_mode(input_mode)
        self.input_mode: InputMode = input_mode
        self.stats = RerankStats()
        self._params: dict[str, Any] = {"input_mode": input_mode}

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def params(self) -> Mapping[str, Any]:
        return MappingProxyType(self._params)

    def _check_mode(self, mode: str) -> None:
        if mode not in INPUT_MODES:
            raise ValueError(f"unknown input_mode {mode!r}; known: {sorted(INPUT_MODES)}")
        if mode not in self.supported_modes:
            raise ValueError(
                f"{self._name} does not support input_mode {mode!r}; "
                f"supported: {sorted(self.supported_modes)}"
            )

    def _prepare(self, candidates: Sequence[RerankCandidate], input_mode: InputMode) -> None:
        """Validate the mode and that every candidate carries what the mode needs."""
        self._check_mode(input_mode)
        for c in candidates:
            if input_mode in TEXT_MODES | {"text+image"} and c.text is None:
                raise ValueError(f"candidate {c.chunk_key!r} has no text for mode {input_mode!r}")
            if input_mode in IMAGE_MODES and c.image is None:
                raise ValueError(f"candidate {c.chunk_key!r} has no image for mode {input_mode!r}")


def order_by_score(
    candidates: Sequence[RerankCandidate], scores: Sequence[float]
) -> list[ScoredChunk]:
    """Sort by score descending; ties by retrieval rank, then input position."""
    if len(scores) != len(candidates):
        raise RerankError(f"got {len(scores)} scores for {len(candidates)} candidates")
    for c, s in zip(candidates, scores, strict=True):
        if not math.isfinite(s):
            raise RerankError(f"non-finite score {s!r} for candidate {c.chunk_key!r}")
    order = sorted(
        range(len(candidates)), key=lambda i: (-scores[i], candidates[i].retrieval_rank, i)
    )
    return [ScoredChunk(candidates[i].chunk_key, float(scores[i])) for i in order]


def to_pil(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGB")
