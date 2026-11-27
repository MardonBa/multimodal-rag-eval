"""Real captioners: Muse (user's plan, one call), API kinds (keys), a small local VLM.

All marked `model` / `api`: excluded from the default run.
"""

from __future__ import annotations

import os
import shutil

import pytest

from mmrag.enrich import caption_config_hash, get_captioner
from mmrag.interfaces.contracts import samples
from mmrag.interfaces.types import CaptionTarget

pytestmark = pytest.mark.integration


def _target(i: int = 0) -> CaptionTarget:
    row = [r for r in samples().tables.corpus if r.image][i]
    assert row.image is not None
    return CaptionTarget("page", row.corpus_id, row.image)


@pytest.mark.model
@pytest.mark.skipif(shutil.which("muse") is None, reason="muse CLI not installed")
def test_real_muse_one_call() -> None:
    from mmrag.enrich.prompts import load_prompt

    cap = get_captioner("cli:muse")
    res = cap.caption(_target(), load_prompt("brief_v1").text)
    assert res.text.strip() and res.input_tokens and res.output_tokens
    assert set(res.metadata["allowance"]) == {"window", "weekly"}
    assert "Muse" in str(cap.params["revision"])
    assert len(caption_config_hash(cap, "brief_v1")) == 64


@pytest.mark.api
@pytest.mark.parametrize(
    ("kind", "env"),
    [
        ("api:anthropic", "ANTHROPIC_API_KEY"),
        ("api:openai", "OPENAI_API_KEY"),
        ("api:gemini", "GEMINI_API_KEY"),
    ],
)
def test_real_api_caption(kind: str, env: str) -> None:
    if not os.environ.get(env):
        pytest.skip(f"{env} not set")
    res = get_captioner(kind).caption(_target(), "Describe this page in one sentence.")
    assert res.text.strip() and res.cost_usd is not None


@pytest.mark.model
def test_real_local_transformers_smoke() -> None:
    model = os.environ.get("MMRAG_ENRICH_LOCAL_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")
    cap = get_captioner("local:transformers", model=model, max_new_tokens=64, max_image_side=768)
    for i in (0, 1):
        res = cap.caption(_target(i), "Describe this page briefly.")
        assert res.text.strip() and res.cost_usd == 0.0
