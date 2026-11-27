"""`cli` captioners: headless subscription CLIs driven through a command template.

Every call runs in a fresh, empty temp directory (the CLIs default their workspace root to the
cwd, so project files must not be in scope); the image, prompt and schema live in a sibling
directory. Non-zero exit, timeout, or a missing result are `RetryableCaptionError`s and are
retried a bounded number of times.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmrag.enrich.base import (
    CaptionerBase,
    RetryableCaptionError,
    image_format,
    json_object,
    strip_caption_json,
)
from mmrag.enrich.prompts import SCHEMA_PATH
from mmrag.interfaces.types import CaptionResult, CaptionTarget

MUSE_DEFAULT_MODEL = "muse-spark-1.3"


@dataclass(frozen=True)
class CommandOutput:
    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[Sequence[str], Path, float], CommandOutput]


def subprocess_runner(argv: Sequence[str], cwd: Path, timeout_s: float) -> CommandOutput:
    try:
        proc = subprocess.run(
            list(argv),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RetryableCaptionError(f"{argv[0]} timed out after {timeout_s:.0f}s") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(f"command not found: {argv[0]}") from exc
    return CommandOutput(proc.returncode, proc.stdout, proc.stderr)


def cli_version(executable: str, runner: Runner = subprocess_runner) -> str:
    with tempfile.TemporaryDirectory(prefix="mmrag-ver-") as tmp:
        out = runner([executable, "--version"], Path(tmp), 60.0)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"`{executable} --version` failed: {out.stderr.strip()[:200]}")
    return out.stdout.strip().splitlines()[0]


class CliCaptioner(CaptionerBase):
    """Template-driven CLI captioner; subclasses define `build_command` and `parse_output`."""

    execution = "api"
    executable = ""

    def __init__(
        self,
        model: str,
        *,
        executable: str | None = None,
        revision: str | None = None,
        timeout_s: float = 300.0,
        max_retries: int = 2,
        retry_backoff_s: float = 5.0,
        runner: Runner | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.executable = executable or self.executable
        self._revision = revision
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self._runner: Runner = runner or subprocess_runner
        self._sleep = sleep

    @property
    def revision(self) -> str | None:
        """The CLI version, recorded as the model revision (subscription CLIs drift)."""
        if self._revision is None:
            self._revision = cli_version(self.executable, self._runner)
        return self._revision

    def build_command(self, files: CallFiles, prompt: str) -> list[str]:
        raise NotImplementedError

    def parse_output(self, out: CommandOutput) -> CaptionResult:
        raise NotImplementedError

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        attempts = 0
        while True:
            attempts += 1
            try:
                res = self._attempt(target, prompt)
            except RetryableCaptionError:
                if attempts > self.max_retries:
                    raise
                self._sleep(self.retry_backoff_s * attempts)
                continue
            meta = {**res.metadata, "attempts": attempts}
            return CaptionResult(
                text=res.text,
                latency_ms=res.latency_ms,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                cost_usd=res.cost_usd,
                metadata=meta,
            )

    def _attempt(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        ext, _ = image_format(target.image)
        with tempfile.TemporaryDirectory(prefix="mmrag-cap-") as tmp:
            root = Path(tmp)
            work, inputs = root / "work", root / "in"
            work.mkdir()
            inputs.mkdir()
            image = inputs / f"page.{ext}"
            image.write_bytes(target.image)
            prompt_file = inputs / "prompt.txt"
            prompt_file.write_text(prompt, encoding="utf-8")
            files = CallFiles(image, prompt_file, SCHEMA_PATH)
            argv = self.build_command(files, prompt)
            started = time.perf_counter()
            out = self._runner(argv, work, self.timeout_s)
            latency_ms = (time.perf_counter() - started) * 1000.0
        if out.returncode != 0:
            raise RetryableCaptionError(
                f"{self.executable} exited {out.returncode}: {out.stderr.strip()[-300:]}"
            )
        res = self.parse_output(out)
        return CaptionResult(
            text=res.text,
            latency_ms=latency_ms,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            cost_usd=res.cost_usd,
            metadata={**res.metadata, "cli_version": self.revision, "model": self.model},
        )


@dataclass(frozen=True)
class CallFiles:
    image: Path
    prompt: Path
    schema: Path


# --------------------------------------------------------------------------- Muse


def parse_jsonl_events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)  # pyright: ignore[reportUnknownArgumentType]
    return events


def _sum_models(models: Sequence[Mapping[str, Any]], key: str) -> int:
    return sum(int(m.get(key) or 0) for m in models)


class MuseCaptioner(CliCaptioner):
    """Muse Code via `muse exec` (DESIGN.md section 3.3, template tested 2026-11-19)."""

    kind = "cli:muse"
    provider = "meta"
    executable = "muse"

    def __init__(
        self,
        model: str = MUSE_DEFAULT_MODEL,
        *,
        reasoning_effort: str = "low",
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.reasoning_effort = reasoning_effort

    def _extra_params(self) -> Mapping[str, Any]:
        return {"reasoning_effort": self.reasoning_effort, "pages_per_call": 1}

    def build_command(self, files: CallFiles, prompt: str) -> list[str]:
        return [
            self.executable,
            "exec",
            "--preset",
            "empty",
            "--model",
            self.model,
            "--reasoning-effort",
            self.reasoning_effort,
            "--image",
            str(files.image),
            "--prompt-file",
            str(files.prompt),
            "--output-schema",
            str(files.schema),
            "--json",
            "--disable-shell",
            "--disable-write",
            "--disable-web-tools",
            "--no-foreign-personal-context",
            "--no-session-log",
        ]

    def parse_output(self, out: CommandOutput) -> CaptionResult:
        events = parse_jsonl_events(out.stdout)
        completed = [e for e in events if e.get("payload_type") == "run.terminal.completed"]
        if not completed:
            raise RetryableCaptionError("no run.terminal.completed event in muse output")
        raw = (completed[-1].get("payload") or {}).get("text")
        try:
            # raw_decode: the first JSON object; Muse occasionally appends text after it.
            caption = (
                json.JSONDecoder().raw_decode(raw.strip())[0]["caption"]
                if isinstance(raw, str)
                else None
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RetryableCaptionError(f"unparseable muse caption payload: {exc}") from exc
        if not isinstance(caption, str) or not caption.strip():
            raise RetryableCaptionError("muse returned an empty caption")
        usage = [e for e in events if e.get("payload_type") == "run.usage"]
        payload: Mapping[str, Any] = (usage[-1].get("payload") or {}) if usage else {}
        models: list[Mapping[str, Any]] = list(payload.get("models") or [])
        meta: dict[str, Any] = {
            "reasoning_tokens": _sum_models(models, "reasoning_tokens"),
            "cached_tokens": _sum_models(models, "cached_tokens"),
        }
        allowance = payload.get("allowance")
        if isinstance(allowance, Mapping):
            meta["allowance"] = {
                key: {
                    "used_percent": (allowance.get(key) or {}).get("used_percent"),  # pyright: ignore[reportUnknownMemberType]
                    "resets_at_ms": (allowance.get(key) or {}).get("resets_at_ms"),  # pyright: ignore[reportUnknownMemberType]
                }
                for key in ("window", "weekly")
            }
        return CaptionResult(
            text=caption.strip(),
            latency_ms=0.0,
            input_tokens=_sum_models(models, "input_tokens") if models else None,
            output_tokens=_sum_models(models, "output_tokens") if models else None,
            metadata=meta,
        )


# --------------------------------------------------------------------------- other CLIs


class ClaudeCliCaptioner(CliCaptioner):
    """`claude -p` headless; the image is read through the read-only `Read` tool."""

    kind = "cli:claude"
    provider = "anthropic"
    executable = "claude"

    def __init__(self, model: str = "sonnet", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def build_command(self, files: CallFiles, prompt: str) -> list[str]:
        full = f"{prompt}\n\nThe page image is at: {files.image}"
        return [
            self.executable,
            "-p",
            full,
            "--output-format",
            "json",
            "--model",
            self.model,
            "--allowedTools",
            "Read",
            "--add-dir",
            str(files.image.parent),
            "--no-session-persistence",
        ]

    def parse_output(self, out: CommandOutput) -> CaptionResult:
        obj = json_object(out.stdout.strip())
        if obj is None or obj.get("is_error") or not isinstance(obj.get("result"), str):
            raise RetryableCaptionError("claude -p returned no usable `result`")
        usage: Mapping[str, Any] = obj.get("usage") or {}
        cost = obj.get("total_cost_usd")
        return CaptionResult(
            text=strip_caption_json(str(obj["result"])),
            latency_ms=0.0,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cost_usd=float(cost) if cost is not None else None,
        )


class GeminiCliCaptioner(CliCaptioner):
    """`gemini -p` headless; the image is attached with an `@path` reference."""

    kind = "cli:gemini"
    provider = "google"
    executable = "gemini"

    def __init__(self, model: str = "gemini-2.5-pro", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def build_command(self, files: CallFiles, prompt: str) -> list[str]:
        return [
            self.executable,
            "--model",
            self.model,
            "--output-format",
            "json",
            "--prompt",
            f"{prompt}\n\n@{files.image}",
        ]

    def parse_output(self, out: CommandOutput) -> CaptionResult:
        obj = json_object(out.stdout.strip())
        text = obj.get("response") if obj is not None else out.stdout
        if not isinstance(text, str) or not text.strip():
            raise RetryableCaptionError("gemini returned no response text")
        return CaptionResult(text=strip_caption_json(text), latency_ms=0.0)


class CodexCliCaptioner(CliCaptioner):
    """`codex exec` headless, read-only sandbox, image attached with `--image`."""

    kind = "cli:codex"
    provider = "openai"
    executable = "codex"

    def __init__(self, model: str = "gpt-5", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)

    def build_command(self, files: CallFiles, prompt: str) -> list[str]:
        return [
            self.executable,
            "exec",
            "--model",
            self.model,
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--image",
            str(files.image),
            "--",
            prompt,
        ]

    def parse_output(self, out: CommandOutput) -> CaptionResult:
        if not out.stdout.strip():
            raise RetryableCaptionError("codex exec produced no output")
        return CaptionResult(text=strip_caption_json(out.stdout), latency_ms=0.0)
