"""Shared captioner plumbing: errors, the config hash, image sniffing, model rows."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from PIL import Image

from mmrag.core.hashing import config_hash
from mmrag.core.registry import REGISTRY, Execution, ModelSpec
from mmrag.enrich.prompts import load_prompt
from mmrag.interfaces.protocols import Captioner
from mmrag.interfaces.types import CaptionResult, CaptionTarget


class CaptionError(RuntimeError):
    """A single caption attempt failed."""


class RetryableCaptionError(CaptionError):
    """Transient failure (non-zero exit, missing event, timeout, 429/5xx): safe to retry."""


class MissingApiKeyError(CaptionError):
    pass


class Pinned(Protocol):
    """Optional: captioners with a fixed config hash (precomputed sets) expose it here."""

    fixed_config_hash: str


def caption_config_hash(captioner: Captioner, prompt_version: str) -> str:
    """The `enrichment.config_hash` for captioning with `captioner` and `prompt_version`.

    Covers captioner kind + model + revision + params (via `params`), the prompt version and the
    hash of the prompt text, so editing a prompt file invalidates cached captions.
    """
    fixed = getattr(captioner, "fixed_config_hash", None)
    if fixed:
        return str(fixed)
    prompt = load_prompt(prompt_version)
    return config_hash(
        captioner.name,
        captioner.version,
        dict(captioner.params),
        {"prompt_version": prompt.version, "prompt_text_sha256": prompt.sha256},
    )


def image_format(data: bytes) -> tuple[str, str]:
    """(file extension, media type) sniffed from the encoded image bytes."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "PNG").upper()
    except Exception:
        fmt = "PNG"
    ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif"}.get(fmt, "png")
    media = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "gif": "image/gif"}
    return ext, media[ext]


def json_object(text: str) -> Mapping[str, Any] | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None  # pyright: ignore[reportUnknownVariableType]


def strip_caption_json(text: str) -> str:
    """Unwrap `{"caption": ...}` when a model followed the prompt's JSON instruction."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    obj = json_object(text)
    if obj is not None and isinstance(obj.get("caption"), str):
        return str(obj["caption"]).strip()
    return text


class CaptionerBase:
    """Common identity for all captioner kinds.

    Subclasses set `kind`, `model`, `revision`, `provider`, `execution` and implement
    `caption`; `params` (hashed) is `kind` + `model` + `revision` + `_extra_params()`.
    """

    version = "1"
    kind: str = ""
    model: str = ""
    _revision: str | None = None
    provider: str = ""
    execution: Execution = "api"

    @property
    def name(self) -> str:
        return f"caption:{self.kind}"

    @property
    def revision(self) -> str | None:
        """Pinned model revision: HF commit SHA, API snapshot, or CLI version."""
        return self._revision

    def _extra_params(self) -> Mapping[str, Any]:
        return {}

    @property
    def params(self) -> Mapping[str, Any]:
        return {
            "kind": self.kind,
            "model": self.model,
            "revision": self.revision,
            **self._extra_params(),
        }

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        raise NotImplementedError

    def caption_batch(self, targets: Sequence[CaptionTarget], prompt: str) -> list[CaptionResult]:
        return [self.caption(t, prompt) for t in targets]

    def model_spec(self) -> ModelSpec:
        slug = f"{self.kind}/{self.model}" + (f"@{self.revision}" if self.revision else "")
        return ModelSpec(
            slug=slug,
            role="captioner",
            provider=self.provider or self.kind,
            model_id=self.model,
            execution=self.execution,
            modalities=frozenset({"image", "text"}),
            revision=self.revision,
        )

    def register(self) -> ModelSpec:
        return REGISTRY.register(self.model_spec(), replace=True)
