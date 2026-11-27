"""`api` captioners (official SDKs): Anthropic, OpenAI, Gemini, any OpenAI-compatible endpoint.

Each takes `api_key` (default: the provider's environment variable) and an optional prebuilt
`client` (tests pass one wired to a mocked HTTP transport). Usage and cost are recorded; cost
uses a small built-in price table (USD per million tokens) overridable with `price_in_per_mtok`
/ `price_out_per_mtok`, and is None for unknown models.
"""

from __future__ import annotations

import base64
import os
import time
from collections.abc import Mapping
from typing import Any

from mmrag.enrich.base import (
    CaptionerBase,
    MissingApiKeyError,
    RetryableCaptionError,
    image_format,
    strip_caption_json,
)
from mmrag.interfaces.types import CaptionResult, CaptionTarget

# (input, output) USD per million tokens; approximate list prices, override per run if needed.
PRICES_PER_MTOK: Mapping[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-4-1": (15.0, 75.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.5-pro": (1.25, 10.0),
}


class ApiCaptioner(CaptionerBase):
    execution = "api"
    env_var = ""
    max_tokens = 4096

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        client: Any = None,
        revision: str | None = None,
        max_tokens: int | None = None,
        price_in_per_mtok: float | None = None,
        price_out_per_mtok: float | None = None,
        max_retries: int = 3,
        timeout_s: float = 300.0,
    ) -> None:
        self.model = model
        self._revision = revision or model
        self.max_tokens = max_tokens or self.max_tokens
        self._prices = (
            (price_in_per_mtok, price_out_per_mtok)
            if price_in_per_mtok is not None and price_out_per_mtok is not None
            else PRICES_PER_MTOK.get(model)
        )
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        if client is None:
            key = api_key or (os.environ.get(self.env_var, "").strip() if self.env_var else "")
            if not key and self.require_key:
                raise MissingApiKeyError(f"{self.env_var} is not set (needed for {self.kind})")
            client = self._make_client(key)
        self._client = client

    require_key = True

    def _extra_params(self) -> Mapping[str, Any]:
        return {"max_tokens": self.max_tokens}

    def _make_client(self, api_key: str) -> Any:
        raise NotImplementedError

    def _cost(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        if self._prices is None or input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * self._prices[0] + output_tokens * self._prices[1]) / 1_000_000

    def _call(self, target: CaptionTarget, prompt: str) -> tuple[str, int | None, int | None]:
        raise NotImplementedError

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        started = time.perf_counter()
        try:
            raw, tin, tout = self._call(target, prompt)
        except MissingApiKeyError:
            raise
        except Exception as exc:
            raise RetryableCaptionError(f"{self.kind} call failed: {exc}") from exc
        text = strip_caption_json(raw)
        if not text:
            raise RetryableCaptionError(f"{self.kind} returned an empty caption")
        return CaptionResult(
            text=text,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=self._cost(tin, tout),
            metadata={"model": self.model},
        )


class AnthropicCaptioner(ApiCaptioner):
    kind = "api:anthropic"
    provider = "anthropic"
    env_var = "ANTHROPIC_API_KEY"

    def __init__(self, model: str = "claude-sonnet-5-5", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def _make_client(self, api_key: str) -> Any:
        import anthropic

        return anthropic.Anthropic(
            api_key=api_key, max_retries=self.max_retries, timeout=self.timeout_s
        )

    def _call(self, target: CaptionTarget, prompt: str) -> tuple[str, int | None, int | None]:
        _, media = image_format(target.image)
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media,
                                "data": base64.b64encode(target.image).decode(),
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return text, resp.usage.input_tokens, resp.usage.output_tokens


class OpenAICaptioner(ApiCaptioner):
    """OpenAI chat completions with an image data URI."""

    kind = "api:openai"
    provider = "openai"
    env_var = "OPENAI_API_KEY"

    def __init__(self, model: str = "gpt-4o", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def _make_client(self, api_key: str) -> Any:
        import openai

        return openai.OpenAI(
            api_key=api_key or "not-needed",
            base_url=getattr(self, "base_url", None),
            max_retries=self.max_retries,
            timeout=self.timeout_s,
        )

    def _call(self, target: CaptionTarget, prompt: str) -> tuple[str, int | None, int | None]:
        _, media = image_format(target.image)
        uri = f"data:{media};base64,{base64.b64encode(target.image).decode()}"
        resp = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        usage = resp.usage
        return (
            resp.choices[0].message.content or "",
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )


class OpenAICompatibleCaptioner(OpenAICaptioner):
    """Any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, llama.cpp server)."""

    kind = "api:openai_compatible"
    provider = "openai_compatible"
    env_var = "OPENAI_COMPATIBLE_API_KEY"
    require_key = False

    def __init__(self, model: str, *, base_url: str, **kwargs: Any) -> None:
        self.base_url = base_url
        super().__init__(model, **kwargs)

    def _extra_params(self) -> Mapping[str, Any]:
        return {**super()._extra_params(), "base_url": self.base_url}


class GeminiCaptioner(ApiCaptioner):
    kind = "api:gemini"
    provider = "google"
    env_var = "GEMINI_API_KEY"

    def __init__(self, model: str = "gemini-2.5-flash", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def _make_client(self, api_key: str) -> Any:
        from google import genai

        return genai.Client(api_key=api_key)

    def _call(self, target: CaptionTarget, prompt: str) -> tuple[str, int | None, int | None]:
        from google.genai import types

        _, media = image_format(target.image)
        resp = self._client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=target.image, mime_type=media), prompt],
            config=types.GenerateContentConfig(max_output_tokens=self.max_tokens),
        )
        usage = resp.usage_metadata
        return (
            resp.text or "",
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
        )
