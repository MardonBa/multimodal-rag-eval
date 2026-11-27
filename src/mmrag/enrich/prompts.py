"""Versioned caption prompts (files under `prompts/<version>.txt`) and the output schema."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from mmrag.core.hashing import sha256_hex

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SCHEMA_PATH = Path(__file__).resolve().parent / "caption_schema.json"


class UnknownPromptError(KeyError):
    pass


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str

    @property
    def sha256(self) -> str:
        return sha256_hex(self.text.encode("utf-8"))


def available_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))


@cache
def load_prompt(version: str) -> Prompt:
    path = PROMPTS_DIR / f"{version}.txt"
    if "/" in version or not path.is_file():
        raise UnknownPromptError(
            f"unknown caption prompt {version!r}; available: {available_prompts()}"
        )
    return Prompt(version, path.read_text(encoding="utf-8").strip())
