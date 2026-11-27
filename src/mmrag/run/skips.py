"""Why a component can't run on this machine (missing API key, unsupported input mode)."""

from __future__ import annotations

from mmrag.core.settings import load_settings

# Longest matching prefix wins. Model slugs and captioner kinds share one table.
KEY_PREFIXES: dict[str, str] = {
    "openai-": "OPENAI_API_KEY",
    "api:openai": "OPENAI_API_KEY",
    "api:anthropic": "ANTHROPIC_API_KEY",
    "api:gemini": "GEMINI_API_KEY",
    "jev": "TYPESAFE_API_KEY",
}


def required_key(slug: str) -> str | None:
    matches = [p for p in KEY_PREFIXES if slug.startswith(p)]
    return KEY_PREFIXES[max(matches, key=len)] if matches else None


def missing_key_reason(slug: str) -> str | None:
    key = required_key(slug)
    if key is not None and load_settings().api_key(key) is None:
        return f"missing API key {key} (needed by {slug})"
    return None
