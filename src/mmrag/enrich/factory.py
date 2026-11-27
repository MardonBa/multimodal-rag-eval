"""`get_captioner(kind, **params)`: construct a captioner by kind."""

from __future__ import annotations

from typing import Any

from mmrag.interfaces.fakes import FakeCaptioner
from mmrag.interfaces.protocols import Captioner

KINDS = (
    "cli:muse",
    "cli:claude",
    "cli:gemini",
    "cli:codex",
    "api:anthropic",
    "api:openai",
    "api:gemini",
    "api:openai_compatible",
    "local:transformers",
    "precomputed",
    "fake",
)


def get_captioner(kind: str, **params: Any) -> Captioner:
    if kind == "cli:muse":
        from mmrag.enrich.cli import MuseCaptioner

        return MuseCaptioner(**params)
    if kind == "cli:claude":
        from mmrag.enrich.cli import ClaudeCliCaptioner

        return ClaudeCliCaptioner(**params)
    if kind == "cli:gemini":
        from mmrag.enrich.cli import GeminiCliCaptioner

        return GeminiCliCaptioner(**params)
    if kind == "cli:codex":
        from mmrag.enrich.cli import CodexCliCaptioner

        return CodexCliCaptioner(**params)
    if kind == "api:anthropic":
        from mmrag.enrich.api import AnthropicCaptioner

        return AnthropicCaptioner(**params)
    if kind == "api:openai":
        from mmrag.enrich.api import OpenAICaptioner

        return OpenAICaptioner(**params)
    if kind == "api:gemini":
        from mmrag.enrich.api import GeminiCaptioner

        return GeminiCaptioner(**params)
    if kind == "api:openai_compatible":
        from mmrag.enrich.api import OpenAICompatibleCaptioner

        return OpenAICompatibleCaptioner(**params)
    if kind == "local:transformers":
        from mmrag.enrich.local import TransformersCaptioner

        return TransformersCaptioner(**params)
    if kind == "precomputed":
        from mmrag.enrich.precomputed import PrecomputedCaptioner

        return PrecomputedCaptioner(**params)
    if kind == "fake":
        return FakeCaptioner()
    raise ValueError(f"unknown captioner kind {kind!r}; choose from {list(KINDS)}")
