from __future__ import annotations

import numpy as np
import pytest

from mmrag.embed import get_embedder
from mmrag.embed.gemma import DEFAULT_DTYPE, EmbeddingGemma2Embedder, resolve_dtype
from mmrag.index.dense import truncate_renormalize, vector_literal
from mmrag.interfaces.contracts.kits import EmbedderContract


class TestFakeEmbedderViaFactory(EmbedderContract):
    def make(self):  # type: ignore[no-untyped-def]
        return get_embedder("fake")


def test_truncate_renormalize_unit_norm() -> None:
    v = np.random.default_rng(0).standard_normal(768).astype(np.float32)
    v /= np.linalg.norm(v)
    t = truncate_renormalize(v, 256)
    assert t.shape == (256,) and t.dtype == np.float32
    assert abs(float(np.linalg.norm(t)) - 1.0) < 1e-6
    ref = v[:256] / np.linalg.norm(v[:256])
    np.testing.assert_allclose(t, ref, atol=1e-6)


def test_vector_literal_round_trips() -> None:
    v = np.array([0.1, -0.25, 1e-9], dtype=np.float32)
    parsed = np.array([float(x) for x in vector_literal(v).strip("[]").split(",")], np.float32)
    np.testing.assert_array_equal(parsed, v)


def test_float16_is_never_allowed() -> None:
    with pytest.raises(ValueError, match="float16"):
        resolve_dtype("float16", "mps")
    assert "float16" not in DEFAULT_DTYPE.values()


def test_gemma_identity_without_loading_model() -> None:
    e = EmbeddingGemma2Embedder(device="cpu", dtype="float32", max_soft_tokens=560)
    assert e.name == "embeddinggemma-2" and e.dim == 768 and e.normalized
    assert e.params["max_soft_tokens"] == 560 and e.params["revision"].startswith("f9972ac2")
    assert e.supported_modes == {"text", "image", "caption", "text+caption", "text+image"}
    with pytest.raises(ValueError):
        EmbeddingGemma2Embedder(max_soft_tokens=100)
    with pytest.raises(ValueError):
        e.embed_corpus([], "audio")  # type: ignore[arg-type]
