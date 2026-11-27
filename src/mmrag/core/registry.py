"""In-process model registry (mirrors the `model` table, DESIGN.md §6.3).

Workstreams register real models as they implement them (WS-C embedders, WS-D captioners,
WS-E rerankers). Local models must be pinned to a revision before they are used in a run;
`ModelSpec.require_pinned()` enforces that.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

Role = Literal["embedder", "reranker", "captioner", "generator", "judge"]
Execution = Literal["local", "api"]

ROLES: frozenset[str] = frozenset({"embedder", "reranker", "captioner", "generator", "judge"})
EXECUTIONS: frozenset[str] = frozenset({"local", "api"})
MODALITIES: frozenset[str] = frozenset({"text", "image", "audio", "video"})


class UnpinnedModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    role: Role
    provider: str
    model_id: str
    execution: Execution
    modalities: frozenset[str]
    revision: str | None = None
    license: str | None = None
    capabilities: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.slug:
            raise ValueError("slug must be non-empty")
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")
        if self.execution not in EXECUTIONS:
            raise ValueError(f"unknown execution {self.execution!r}")
        unknown = set(self.modalities) - MODALITIES
        if unknown:
            raise ValueError(f"unknown modalities {sorted(unknown)}")

    def require_pinned(self) -> str:
        """Return the pinned revision, or raise if this model can't be reproduced."""
        if not self.revision:
            raise UnpinnedModelError(
                f"model {self.slug!r} has no pinned revision (HF commit SHA, API snapshot, "
                "or CLI version); pin it before using it in a run"
            )
        return self.revision

    def to_row(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "role": self.role,
            "provider": self.provider,
            "model_id": self.model_id,
            "revision": self.revision,
            "execution": self.execution,
            "modalities": sorted(self.modalities),
            "capabilities": dict(self.capabilities),
            "license": self.license,
        }


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec, *, replace: bool = False) -> ModelSpec:
        existing = self._models.get(spec.slug)
        if existing is not None and existing != spec and not replace:
            raise ValueError(f"model {spec.slug!r} already registered with a different spec")
        self._models[spec.slug] = spec
        return spec

    def get(self, slug: str) -> ModelSpec:
        try:
            return self._models[slug]
        except KeyError:
            raise KeyError(f"unknown model {slug!r}; registered: {sorted(self._models)}") from None

    def by_role(self, role: Role) -> list[ModelSpec]:
        return sorted((m for m in self._models.values() if m.role == role), key=lambda m: m.slug)

    def __iter__(self) -> Iterator[ModelSpec]:
        return iter(sorted(self._models.values(), key=lambda m: m.slug))

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, slug: object) -> bool:
        return slug in self._models


REGISTRY = ModelRegistry()
