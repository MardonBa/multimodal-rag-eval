"""Other captioner kinds: CLI templates, mocked API SDK calls, local, precomputed, factory."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

from mmrag.enrich import KINDS, MissingApiKeyError, get_captioner
from mmrag.enrich.api import (
    AnthropicCaptioner,
    GeminiCaptioner,
    OpenAICaptioner,
    OpenAICompatibleCaptioner,
)
from mmrag.enrich.base import RetryableCaptionError, caption_config_hash
from mmrag.enrich.cli import (
    ClaudeCliCaptioner,
    CodexCliCaptioner,
    CommandOutput,
    GeminiCliCaptioner,
)
from mmrag.interfaces.contracts import CaptionerContract
from mmrag.interfaces.types import CaptionTarget
from tests.unit.test_enrich_fakes import make_image

PNG = make_image(3)


def target() -> CaptionTarget:
    return CaptionTarget("page", "p", PNG)


# --------------------------------------------------------------------------- CLI templates


class Recorder:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout, self.returncode, self.calls = stdout, returncode, []

    def __call__(self, argv: Any, cwd: Path, timeout_s: float) -> CommandOutput:
        if "--version" in argv:
            return CommandOutput(0, "tool 1.2.3\n", "")
        self.calls.append((list(argv), sorted(p.name for p in cwd.iterdir())))
        return CommandOutput(self.returncode, self.stdout, "err")


def test_claude_command_and_parse() -> None:
    out = json.dumps(
        {
            "result": '{"caption": "claude says hi"}',
            "usage": {"input_tokens": 12, "output_tokens": 5},
            "total_cost_usd": 0.0123,
            "is_error": False,
        }
    )
    rec = Recorder(out)
    res = ClaudeCliCaptioner(runner=rec).caption(target(), "DESCRIBE")
    argv, cwd_entries = rec.calls[0]
    assert argv[:3] == ["claude", "-p", argv[2]] and "DESCRIBE" in argv[2]
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--allowedTools") + 1] == "Read"  # read-only
    assert "page.png" in argv[2] and cwd_entries == []
    assert res.text == "claude says hi"
    assert (res.input_tokens, res.output_tokens, res.cost_usd) == (12, 5, 0.0123)


def test_claude_error_result_is_retryable() -> None:
    rec = Recorder(json.dumps({"is_error": True, "result": "rate limited"}))
    with pytest.raises(RetryableCaptionError):
        ClaudeCliCaptioner(runner=rec, max_retries=0).caption(target(), "p")


def test_gemini_command_and_parse() -> None:
    rec = Recorder(json.dumps({"response": "gemini caption"}))
    res = GeminiCliCaptioner(runner=rec).caption(target(), "DESCRIBE")
    argv, _ = rec.calls[0]
    assert argv[0] == "gemini" and argv[argv.index("--model") + 1] == "gemini-2.5-pro"
    prompt = argv[argv.index("--prompt") + 1]
    assert prompt.startswith("DESCRIBE") and "@" in prompt and prompt.endswith("page.png")
    assert res.text == "gemini caption"


def test_codex_command_and_parse() -> None:
    rec = Recorder("```json\n" + json.dumps({"caption": "codex caption"}) + "\n```")
    res = CodexCliCaptioner(runner=rec).caption(target(), "DESCRIBE")
    argv, _ = rec.calls[0]
    assert argv[:2] == ["codex", "exec"] and argv[argv.index("--sandbox") + 1] == "read-only"
    assert argv[argv.index("--image") + 1].endswith("page.png")
    assert argv[-2:] == ["--", "DESCRIBE"]
    assert res.text == "codex caption"


@pytest.mark.parametrize("cls", [ClaudeCliCaptioner, GeminiCliCaptioner, CodexCliCaptioner])
def test_cli_nonzero_exit_retries_bounded(cls: Any) -> None:
    rec = Recorder("", returncode=1)
    cap = cls(runner=rec, max_retries=1, sleep=lambda _s: None)
    with pytest.raises(RetryableCaptionError):
        cap.caption(target(), "p")
    assert len(rec.calls) == 2
    assert cap.revision == "tool 1.2.3"


class TestClaudeCliContract(CaptionerContract):
    def make(self) -> ClaudeCliCaptioner:
        return ClaudeCliCaptioner(
            runner=Recorder(json.dumps({"result": "cap", "usage": {}})), revision="1"
        )


class TestGeminiCliContract(CaptionerContract):
    def make(self) -> GeminiCliCaptioner:
        return GeminiCliCaptioner(runner=Recorder(json.dumps({"response": "cap"})), revision="1")


class TestCodexCliContract(CaptionerContract):
    def make(self) -> CodexCliCaptioner:
        return CodexCliCaptioner(runner=Recorder("cap"), revision="1")


# --------------------------------------------------------------------------- API (mocked HTTP)


def _client_for(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _client2_for(handler: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.Client:
    """Anthropic and OpenAI SDKs take `httpx2` clients; google-genai takes `httpx`."""
    return httpx2.Client(transport=httpx2.MockTransport(handler))


def anthropic_client(seen: list[dict[str, Any]]) -> Any:
    import anthropic

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(req.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": '{"caption": "anthropic caption"}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 200},
            },
        )

    return anthropic.Anthropic(
        api_key="k",
        http_client=_client2_for(handler),
        max_retries=0,
    )


def openai_client(seen: list[dict[str, Any]], base_url: str | None = None) -> Any:
    import openai

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(req.content))
        return httpx2.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "openai caption"},
                    }
                ],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 100, "total_tokens": 2100},
            },
        )

    return openai.OpenAI(
        api_key="k", base_url=base_url, http_client=_client2_for(handler), max_retries=0
    )


def gemini_client(seen: list[dict[str, Any]]) -> Any:
    from google import genai
    from google.genai import types

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "gemini api caption"}]}}
                ],
                "usageMetadata": {"promptTokenCount": 3000, "candidatesTokenCount": 50},
            },
        )

    return genai.Client(
        api_key="k", http_options=types.HttpOptions(httpx_client=_client_for(handler))
    )


def test_anthropic_request_usage_and_cost() -> None:
    seen: list[dict[str, Any]] = []
    cap = AnthropicCaptioner(client=anthropic_client(seen))
    res = cap.caption(target(), "DESCRIBE")
    body = seen[0]
    blocks = body["messages"][0]["content"]
    assert blocks[0]["source"]["data"] == base64.b64encode(PNG).decode()
    assert blocks[0]["source"]["media_type"] == "image/png"
    assert blocks[1]["text"] == "DESCRIBE" and body["model"] == "claude-sonnet-5-5"
    assert res.text == "anthropic caption"
    assert (res.input_tokens, res.output_tokens) == (1000, 200)
    assert res.cost_usd == pytest.approx((1000 * 3.0 + 200 * 15.0) / 1e6)


def test_openai_request_usage_and_cost() -> None:
    seen: list[dict[str, Any]] = []
    res = OpenAICaptioner(client=openai_client(seen)).caption(target(), "DESCRIBE")
    content = seen[0]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1]["text"] == "DESCRIBE"
    assert res.text == "openai caption"
    assert res.cost_usd == pytest.approx((2000 * 2.5 + 100 * 10.0) / 1e6)


def test_openai_compatible_params_and_unknown_price() -> None:
    seen: list[dict[str, Any]] = []
    cap = OpenAICompatibleCaptioner(
        "qwen2.5-vl", base_url="http://localhost:11434/v1", client=openai_client(seen)
    )
    assert cap.params["base_url"] == "http://localhost:11434/v1"
    assert cap.caption(target(), "p").cost_usd is None
    priced = OpenAICompatibleCaptioner(
        "qwen2.5-vl",
        base_url="http://x/v1",
        client=openai_client(seen),
        price_in_per_mtok=1.0,
        price_out_per_mtok=2.0,
    )
    assert priced.caption(target(), "p").cost_usd == pytest.approx((2000 + 200) / 1e6)


def test_gemini_request_usage_and_cost() -> None:
    seen: list[dict[str, Any]] = []
    res = GeminiCaptioner(client=gemini_client(seen)).caption(target(), "DESCRIBE")
    parts = seen[0]["contents"][0]["parts"]
    inline = parts[0].get("inlineData") or parts[0]["inline_data"]
    assert (inline.get("mimeType") or inline["mime_type"]) == "image/png"
    assert res.text == "gemini api caption"
    assert (res.input_tokens, res.output_tokens) == (3000, 50)
    assert res.cost_usd == pytest.approx((3000 * 0.3 + 50 * 2.5) / 1e6)


def test_api_http_error_is_retryable() -> None:
    import openai

    client = openai.OpenAI(
        api_key="k",
        http_client=_client2_for(lambda r: httpx2.Response(500, json={"error": {"message": "x"}})),
        max_retries=0,
    )
    with pytest.raises(RetryableCaptionError):
        OpenAICaptioner(client=client).caption(target(), "p")


@pytest.mark.parametrize(
    ("cls", "env"),
    [
        (AnthropicCaptioner, "ANTHROPIC_API_KEY"),
        (OpenAICaptioner, "OPENAI_API_KEY"),
        (GeminiCaptioner, "GEMINI_API_KEY"),
    ],
)
def test_missing_key_raises_clear_error(
    cls: Any, env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(MissingApiKeyError, match=env):
        cls()


def test_api_hash_depends_on_model() -> None:
    a = AnthropicCaptioner("claude-haiku-4-5", client=object())
    b = AnthropicCaptioner("claude-sonnet-4-5", client=object())
    assert caption_config_hash(a, "dense_v1") != caption_config_hash(b, "dense_v1")


class _ApiContract(CaptionerContract):
    deterministic_output = False


class TestAnthropicContract(_ApiContract):
    def make(self) -> AnthropicCaptioner:
        return AnthropicCaptioner(client=anthropic_client([]))


class TestOpenAIContract(_ApiContract):
    def make(self) -> OpenAICaptioner:
        return OpenAICaptioner(client=openai_client([]))


class TestOpenAICompatibleContract(_ApiContract):
    def make(self) -> OpenAICompatibleCaptioner:
        return OpenAICompatibleCaptioner("m", base_url="http://x/v1", client=openai_client([]))


class TestGeminiApiContract(_ApiContract):
    def make(self) -> GeminiCaptioner:
        return GeminiCaptioner(client=gemini_client([]))


# --------------------------------------------------------------------------- factory / local


def test_factory_kinds() -> None:
    assert set(KINDS) >= {
        "cli:muse", "cli:claude", "cli:gemini", "cli:codex", "api:anthropic", "api:openai",
        "api:gemini", "api:openai_compatible", "local:transformers", "precomputed", "fake",
    }  # fmt: skip
    assert get_captioner("cli:muse", revision="v").params["kind"] == "cli:muse"
    assert (
        get_captioner("cli:muse", revision="v", model="muse-spark-1.2").params["model"]
        == "muse-spark-1.2"
    )
    assert get_captioner("fake").name
    assert get_captioner("local:transformers", model="x/y", revision="abc").params["model"] == "x/y"
    with pytest.raises(ValueError, match="unknown captioner kind"):
        get_captioner("nope")
