"""Every fake must pass its contract kit (IMPLEMENTATION.md §3.3)."""

from mmrag.interfaces.contracts import (
    AdapterContract,
    CaptionerContract,
    ChunkerContract,
    EmbedderContract,
    RelevancePolicyContract,
    RerankerContract,
    RetrieverContract,
    samples,
)
from mmrag.interfaces.fakes import (
    FakeCaptioner,
    FakeChunker,
    FakeDatasetAdapter,
    FakeEmbedder,
    FakePagePolicy,
    FakeReranker,
    FakeRetriever,
)


class TestFakeAdapter(AdapterContract):
    def make(self) -> FakeDatasetAdapter:
        return FakeDatasetAdapter()

    def source(self) -> str:
        return "tiny_mm"


class TestFakeChunker(ChunkerContract):
    def make(self) -> FakeChunker:
        return FakeChunker()


class TestFakeCaptioner(CaptionerContract):
    def make(self) -> FakeCaptioner:
        return FakeCaptioner()


class TestFakeEmbedder(EmbedderContract):
    def make(self) -> FakeEmbedder:
        return FakeEmbedder(dim=64)


class TestFakeRetriever(RetrieverContract):
    def make(self) -> FakeRetriever:
        emb = FakeEmbedder(dim=64)
        items = samples().text_items
        return FakeRetriever(emb, [i.key for i in items], emb.embed_corpus(items, "text"), "text")


class TestFakeReranker(RerankerContract):
    def make(self) -> FakeReranker:
        return FakeReranker()


class TestFakePagePolicy(RelevancePolicyContract):
    def make(self) -> FakePagePolicy:
        return FakePagePolicy()


def test_fake_text_retrieval_is_meaningful() -> None:
    """Hashed bag-of-words should put a table query's gold page in the top 5."""
    emb = FakeEmbedder(dim=256)
    items = samples().text_items
    r = FakeRetriever(emb, [i.key for i in items], emb.embed_corpus(items, "text"), "text")
    q = next(q for q in samples().queries if q.query_id == "q05")  # torque spec table
    assert "pump_service_manual_p200-p05" in [x.chunk_key for x in r.search(q, 5)]
