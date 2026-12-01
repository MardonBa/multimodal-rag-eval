"""Dense (pgvector exact), lexical (BM25) and hybrid (RRF) retrieval (WS-C, WS-L)."""

from __future__ import annotations

from mmrag.index.bm25 import BM25Retriever, build_lexical_index, lexical_index_config_hash
from mmrag.index.dense import DenseRetriever
from mmrag.index.hybrid import DEFAULT_RRF_K, HybridRetriever, rrf_fuse

__all__ = [
    "DEFAULT_RRF_K",
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "build_lexical_index",
    "lexical_index_config_hash",
    "rrf_fuse",
]
