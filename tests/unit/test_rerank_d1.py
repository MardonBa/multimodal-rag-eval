from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from PIL import Image

from mmrag.core.registry import REGISTRY, ModelSpec, UnpinnedModelError
from mmrag.interfaces.contracts import samples
from mmrag.interfaces.types import QueryInput, RerankCandidate
from mmrag.rerank import d1, get_reranker, templates
from mmrag.rerank.models import D1_REVISION
from tests.unit.test_rerank_support import SpyD1Model


def _cands(n: int) -> list[RerankCandidate]:
    rows = samples().tables.corpus
    return [
        RerankCandidate(r.corpus_id, i + 1, 1.0 - i / 100, text=r.text, image=r.image)
        for i, r in enumerate((list(rows) * 3)[:n])
    ]


QUERY = QueryInput("q", text="quarterly revenue table")


def test_twenty_candidates_one_packed_batch() -> None:
    spy = SpyD1Model()
    rr = get_reranker("d1-2b", model=spy)
    out = rr.rerank(QUERY, _cands(20), "text")
    assert len(spy.batch_calls) == 1 and spy.single_calls == 0
    assert len(spy.batch_calls[0][0]) == 20
    assert len(out) == 20
    assert all(0.0 <= x.score <= 1.0 for x in out)
    assert rr.params["batch_mode"] == "packed" and rr.params["includes_network"] is False


def test_text_request_shape() -> None:
    spy = SpyD1Model()
    get_reranker("d1-2b", model=spy).rerank(QUERY, _cands(2), "text")
    request = spy.batch_calls[0][0][0]
    assert len(request) == 2  # no media
    assert set(request[0]) == {"query", "document"}
    assert request[1] == templates.questions("relevance_v1")


def test_image_modes_pass_pil_media() -> None:
    for mode, has_doc in (("image", False), ("text+image", True)):
        spy = SpyD1Model()
        get_reranker("d1-2b", input_mode=mode, model=spy).rerank(QUERY, _cands(3), mode)  # pyright: ignore[reportArgumentType]
        for request in spy.batch_calls[0][0]:
            assert ("document" in request[0]) is has_doc
            assert len(request[2]) == 1 and isinstance(request[2][0], Image.Image)


def test_missing_inputs_rejected() -> None:
    rr = get_reranker("d1-2b", model=SpyD1Model())
    with pytest.raises(ValueError, match="no image"):
        rr.rerank(QUERY, [RerankCandidate("a", 1, 1.0, text="x")], "image")
    with pytest.raises(ValueError, match="no text"):
        rr.rerank(QUERY, [RerankCandidate("a", 1, 1.0, image=b"x")], "text")


def test_graded_scores_normalised_expected_level() -> None:
    spy = SpyD1Model()
    rr = get_reranker("d1-2b", prompt_version="relevance_graded_v1", model=spy)
    out = rr.rerank(QUERY, _cands(5), "text")
    assert spy.batch_calls[0][1] == {"score_readout": "mean"}
    assert all(0.0 <= x.score <= 1.0 for x in out)


def test_prompt_version_in_params() -> None:
    a = get_reranker("d1-2b", model=SpyD1Model())
    b = get_reranker("d1-2b", prompt_version="relevance_graded_v1", model=SpyD1Model())
    assert a.params["prompt_version"] != b.params["prompt_version"]
    with pytest.raises(ValueError, match="prompt_version"):
        get_reranker("d1-2b", prompt_version="nope")


def test_loader_pins_revision_with_trust_remote_code(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeModel:
        def to(self, device: str) -> FakeModel:
            captured["device"] = device
            return self

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> FakeModel:
            captured["model_id"] = model_id
            captured.update(kwargs)
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = FakeAutoModel  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    d1.load_d1_model("cpu")
    assert captured["trust_remote_code"] is True
    assert captured["revision"] == D1_REVISION == REGISTRY.get("d1-2b").revision
    assert captured["model_id"] == "LiquidAI/d1-2B"


def test_loader_refuses_unpinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = REGISTRY.get("d1-2b")
    unpinned = ModelSpec(
        slug=spec.slug,
        role=spec.role,
        provider=spec.provider,
        model_id=spec.model_id,
        execution=spec.execution,
        modalities=spec.modalities,
        revision=None,
    )
    monkeypatch.setitem(REGISTRY._models, "d1-2b", unpinned)  # pyright: ignore[reportPrivateUsage]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = object  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(UnpinnedModelError):
        d1.load_d1_model("cpu")


def test_max_pixels_caps_images_and_is_a_recorded_param() -> None:
    from PIL import Image

    from mmrag.rerank.d1 import D1Reranker, cap_pixels

    big = Image.new("RGB", (2000, 1000))
    small = Image.new("RGB", (100, 100))
    capped = cap_pixels(big, 589_824)
    assert capped.size[0] * capped.size[1] <= 589_824
    assert abs(capped.size[0] / capped.size[1] - 2.0) < 0.01
    assert cap_pixels(small, 589_824) is small and cap_pixels(big, None) is big
    assert D1Reranker(max_pixels=589_824).params["max_pixels"] == 589_824
    assert D1Reranker().params["max_pixels"] is None


def test_token_budget_is_recorded_only_when_set_and_applied_on_load(monkeypatch: Any) -> None:
    from types import SimpleNamespace

    assert "token_budget" not in d1.D1Reranker().params  # unset: earlier run hashes unchanged
    assert d1.D1Reranker(token_budget=8192).params["token_budget"] == 8192
    fake = SimpleNamespace(engine=SimpleNamespace(token_budget=65536))
    monkeypatch.setattr(d1, "load_d1_model", lambda *a, **k: fake)
    assert d1.D1Reranker(token_budget=8192).model.engine.token_budget == 8192
