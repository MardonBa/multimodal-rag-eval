"""EmbeddingGemma 2 on real hardware (downloads/loads the pinned model: `model` tier)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine

from mmrag.core.blobstore import BlobStore
from mmrag.embed import build_embedding_set, derive_truncated, get_embedder
from mmrag.embed.gemma import EmbeddingGemma2Embedder
from mmrag.embed.specs import GEMMA_MODEL_ID, GEMMA_REVISION
from mmrag.index import DenseRetriever
from mmrag.interfaces.contracts.kits import EmbedderContract
from mmrag.interfaces.contracts.samples import samples
from mmrag.interfaces.types import EmbedInput, QueryInput
from tests.integration.test_embed_fixtures import make_tiny_mm_chunk_set

pytestmark = [pytest.mark.integration, pytest.mark.model]


def _devices() -> list[str]:
    import torch

    return ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])]


class TestGemmaContract(EmbedderContract):
    def make(self) -> EmbeddingGemma2Embedder:
        return EmbeddingGemma2Embedder(device="cpu", dtype="float32")


def test_pinned_revision_is_what_is_loaded() -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(GEMMA_MODEL_ID, revision=GEMMA_REVISION, local_files_only=True)
    assert Path(path).name == GEMMA_REVISION
    assert get_embedder("embeddinggemma-2").params["revision"] == GEMMA_REVISION


def test_all_five_modes_and_prefix_behaviour() -> None:
    e = EmbeddingGemma2Embedder(device="cpu", dtype="float32")
    s = samples()
    img = s.image_items[0].image
    txt = s.text_items[0].text
    item = EmbedInput("x", text=txt, image=img)
    vecs = {m: e.embed_corpus([item], m) for m in sorted(e.supported_modes)}
    for v in vecs.values():
        assert v.shape == (1, 768) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-5
    # Different inputs give different embeddings; text+caption differs from text.
    assert float(vecs["text"][0] @ vecs["image"][0]) < 0.999
    both = e.embed_corpus([EmbedInput("x", text=f"{txt}\n\nA bar chart.")], "text+caption")
    assert float(both[0] @ vecs["text"][0]) < 0.9999
    q = e.embed_query(QueryInput("q", text="quarterly revenue"), "text")
    assert q.shape == (768,)


def test_long_text_is_truncated_and_counted() -> None:
    e = EmbeddingGemma2Embedder(device="cpu", dtype="float32", max_tokens=256)
    v = e.embed_corpus([EmbedInput("x", text="alpha beta gamma delta " * 400)], "text")
    assert v.shape == (1, 768) and np.isfinite(v).all()
    assert e.usage["n_truncated"] == 1


@pytest.mark.skipif("mps" not in _devices(), reason="no MPS")
def test_mps_matches_cpu_fp32() -> None:
    s = samples()
    images = list(s.image_items[:4])
    texts = list(s.text_items[:4])
    cpu = EmbeddingGemma2Embedder(device="cpu", dtype="float32")
    ref_i, ref_t = cpu.embed_corpus(images, "image"), cpu.embed_corpus(texts, "text")
    cpu.close()
    mps = EmbeddingGemma2Embedder(device="mps")  # default dtype for MPS
    cos_i = (mps.embed_corpus(images, "image") * ref_i).sum(1)
    cos_t = (mps.embed_corpus(texts, "text") * ref_t).sum(1)
    assert cos_i.min() >= 0.99 and cos_t.min() >= 0.99


@pytest.mark.parametrize("device", _devices())
def test_tiny_mm_image_recall_at_5_beats_3x_random(
    engine: Engine, tmp_path: Path, device: str
) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    tiny = make_tiny_mm_chunk_set(engine, blobs)
    emb = EmbeddingGemma2Embedder(device=device)
    set_id = build_embedding_set(engine, blobs, tiny.chunk_set_id, emb, "image", batch_size=8)
    retriever = DenseRetriever(engine, set_id, emb, "image")
    by_chunk = {str(cid): corpus for corpus, cid in tiny.chunk_ids.items()}
    recalls = []
    for qid, gold in tiny.gold.items():
        top = [
            by_chunk[r.chunk_key] for r in retriever.search(QueryInput(qid, tiny.queries[qid]), 5)
        ]
        recalls.append(len(set(top) & set(gold)) / len(gold))
    recall = float(np.mean(recalls))
    random_recall = 5 / len(tiny.chunk_ids)
    assert recall >= 3 * random_recall, (device, recall, random_recall)

    child = derive_truncated(engine, set_id, 256)
    assert child != set_id
