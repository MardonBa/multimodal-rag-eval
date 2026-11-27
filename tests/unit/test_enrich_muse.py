"""Muse captioner: exact command line, JSONL parsing, retryable failures, config hash."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mmrag.enrich import caption_config_hash, load_prompt
from mmrag.enrich.base import RetryableCaptionError
from mmrag.enrich.cli import CommandOutput, MuseCaptioner
from mmrag.enrich.prompts import SCHEMA_PATH
from mmrag.interfaces.contracts import CaptionerContract
from mmrag.interfaces.protocols import Captioner
from mmrag.interfaces.types import CaptionTarget
from tests.unit.test_enrich_fakes import (
    fake_muse_calls,
    install_fake_muse,
    make_image,
    muse_events,
    set_fake_muse_config,
)

ALLOWANCE = {
    "window": {"used_percent": 0, "resets_at_ms": 1795151269000},
    "weekly": {"used_percent": 4, "resets_at_ms": 1795392000000},
}


class ScriptedRunner:
    """Records invocations and replays scripted outputs."""

    def __init__(self, outputs: list[CommandOutput | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: Any, cwd: Path, timeout_s: float) -> CommandOutput:
        if "--version" in argv:
            return CommandOutput(0, "Muse Code 1.4.24 (1.4.24-R9131.1)\n", "")
        self.calls.append(
            {
                "argv": list(argv),
                "cwd": cwd,
                "cwd_entries": sorted(p.name for p in cwd.iterdir()),
                "image_exists": Path(argv[argv.index("--image") + 1]).is_file(),
                "prompt": Path(argv[argv.index("--prompt-file") + 1]).read_text(),
                "timeout": timeout_s,
            }
        )
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def ok(caption: str = "a caption") -> CommandOutput:
    return CommandOutput(0, muse_events(caption, allowance=ALLOWANCE), "muse: info\n")


def target() -> CaptionTarget:
    return CaptionTarget("page", "p1", make_image(1))


def make(runner: ScriptedRunner, **kw: Any) -> MuseCaptioner:
    return MuseCaptioner(runner=runner, sleep=lambda _s: None, **kw)


def test_exact_command_line_and_empty_cwd() -> None:
    runner = ScriptedRunner([ok()])
    make(runner).caption(target(), "PROMPT TEXT")
    call = runner.calls[0]
    argv = call["argv"]
    assert argv[:2] == ["muse", "exec"]
    image, prompt_file = argv[argv.index("--image") + 1], argv[argv.index("--prompt-file") + 1]
    assert image.endswith("page.png")
    assert argv == [
        "muse", "exec", "--preset", "empty", "--model", "muse-spark-1.3",
        "--reasoning-effort", "low", "--image", image, "--prompt-file", prompt_file,
        "--output-schema", str(SCHEMA_PATH), "--json", "--disable-shell", "--disable-write",
        "--disable-web-tools", "--no-foreign-personal-context", "--no-session-log",
    ]  # fmt: skip
    assert call["cwd_entries"] == []  # fresh, empty working directory
    assert call["image_exists"] and call["prompt"] == "PROMPT TEXT"
    assert Path(image).parent != call["cwd"] and not str(call["cwd"]).startswith(str(Path.cwd()))


def test_fresh_temp_dir_per_call() -> None:
    runner = ScriptedRunner([ok(), ok()])
    cap = make(runner)
    cap.caption(target(), "p")
    cap.caption(target(), "p")
    assert runner.calls[0]["cwd"] != runner.calls[1]["cwd"]
    assert not runner.calls[0]["cwd"].exists()  # cleaned up


def test_parses_caption_tokens_and_allowance() -> None:
    res = make(ScriptedRunner([ok("hello | 1,234")])).caption(target(), "p")
    assert res.text == "hello | 1,234"
    assert (res.input_tokens, res.output_tokens) == (21103, 238)
    assert res.metadata["reasoning_tokens"] == 143
    assert res.metadata["allowance"] == ALLOWANCE
    assert res.metadata["cli_version"] == "Muse Code 1.4.24 (1.4.24-R9131.1)"
    assert res.latency_ms >= 0 and res.metadata["attempts"] == 1


def test_revision_is_cli_version() -> None:
    cap = make(ScriptedRunner([]))
    assert cap.revision == "Muse Code 1.4.24 (1.4.24-R9131.1)"
    assert cap.params["revision"] == cap.revision


def test_nonzero_exit_retries_then_succeeds() -> None:
    runner = ScriptedRunner([CommandOutput(2, "", "boom"), ok("second try")])
    res = make(runner).caption(target(), "p")
    assert res.text == "second try" and res.metadata["attempts"] == 2


def test_missing_terminal_event_is_retryable_and_bounded() -> None:
    bad = CommandOutput(0, muse_events(None), "")
    runner = ScriptedRunner([bad, bad, bad, ok()])
    with pytest.raises(RetryableCaptionError, match=r"run\.terminal\.completed"):
        make(runner, max_retries=2).caption(target(), "p")
    assert len(runner.calls) == 3  # 1 + max_retries, never the 4th


def test_timeout_is_retryable() -> None:
    runner = ScriptedRunner([RetryableCaptionError("timed out"), ok()])
    assert make(runner).caption(target(), "p").text == "a caption"


@pytest.mark.parametrize("payload", ["not json", '{"other": 1}', '{"caption": "  "}'])
def test_bad_payload_is_retryable(payload: str) -> None:
    out = CommandOutput(
        0,
        '{"payload_type": "run.terminal.completed", "payload": {"text": '
        + json.dumps(payload)
        + "}}\n",
        "",
    )
    with pytest.raises(RetryableCaptionError):
        make(ScriptedRunner([out]), max_retries=0).caption(target(), "p")


def test_config_hash_covers_model_effort_revision_and_prompt() -> None:
    def h(**kw: Any) -> str:
        kw.setdefault("revision", "v1")
        return caption_config_hash(MuseCaptioner(**kw), "dense_v1")

    base = h()
    assert base == h()
    assert base != h(model="muse-spark-1.2")
    assert base != h(reasoning_effort="minimal")
    assert base != h(revision="v2")
    assert base != caption_config_hash(MuseCaptioner(revision="v1"), "brief_v1")
    # executable path / timeouts are not part of the identity
    assert base == h(executable="/opt/muse", timeout_s=5.0)


def test_prompts_versioned_files() -> None:
    brief, dense = load_prompt("brief_v1"), load_prompt("dense_v1")
    assert brief.sha256 != dense.sha256
    assert "Markdown table" in dense.text and "every" in dense.text.lower()
    with pytest.raises(KeyError):
        load_prompt("nope_v9")


class TestMuseWithFakeExecutable(CaptionerContract):
    """The real subprocess path against a fake `muse` script."""

    deterministic_output = True

    @pytest.fixture(autouse=True)
    def _fake(self, tmp_path: Path) -> None:
        self.dir = tmp_path / "bin"
        self.exe = str(install_fake_muse(self.dir))

    def make(self) -> MuseCaptioner:
        return MuseCaptioner(executable=self.exe, retry_backoff_s=0)

    def test_subprocess_cwd_is_empty(self) -> None:
        self.make().caption(self._target(), self.prompt)
        call = fake_muse_calls(self.dir)[0]
        assert call["cwd_entries"] == []
        assert "--no-session-log" in call["argv"]

    def test_nonzero_exit_then_ok(self) -> None:
        set_fake_muse_config(self.dir, fail_calls=[1])
        res = self.make().caption(self._target(), self.prompt)
        assert res.metadata["attempts"] == 2
        assert len(fake_muse_calls(self.dir)) == 2

    def test_is_captioner(self) -> None:
        assert isinstance(self.make(), Captioner)


def test_trailing_data_after_payload_object_is_ignored() -> None:
    payload = '{"caption": "first"}\n{"caption": "second"}'  # seen in practice: "Extra data"
    out = CommandOutput(
        0,
        '{"payload_type": "run.terminal.completed", "payload": {"text": '
        + json.dumps(payload)
        + "}}\n",
        "",
    )
    assert make(ScriptedRunner([out]), max_retries=0).caption(target(), "p").text == "first"
