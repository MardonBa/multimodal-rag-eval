"""SciFact sanity / reproduction anchor: BM25 top-20 -> reranker, nDCG@10 vs no reranking.

First stage follows LiteLLM's Jev benchmark: `bm25s` (lucene, k1=1.5, b=0.75), English stop
words, PyStemmer, document text = page canonical text (title + "\\n\\n" + text). Rankings are
cached per reranker in a JSONL file so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text

from mmrag.interfaces.protocols import Reranker
from mmrag.interfaces.types import QueryInput, RerankCandidate


@dataclass(frozen=True)
class SciFactData:
    doc_ids: list[str]  # page external ids
    doc_texts: list[str]
    queries: dict[str, str]  # external id -> text (only queries with gold)
    qrels: dict[str, dict[str, int]]  # query external id -> {doc id: grade}


def load_scifact(engine: Engine, slug: str = "scifact") -> SciFactData:
    """Read corpus, queries and page-level gold of the latest dataset version from the DB."""
    with engine.connect() as conn:
        dataset_id = conn.execute(
            text("SELECT id FROM dataset WHERE slug = :s ORDER BY id DESC LIMIT 1"), {"s": slug}
        ).scalar_one()
        pages = conn.execute(
            text(
                "SELECT p.external_id, p.canonical_text FROM page p "
                "JOIN document d ON d.id = p.document_id WHERE d.dataset_id = :d "
                "ORDER BY p.external_id"
            ),
            {"d": dataset_id},
        ).all()
        rows = conn.execute(
            text(
                "SELECT q.external_id, q.text, p.external_id, g.grade FROM query q "
                "JOIN query_set qs ON qs.id = q.query_set_id "
                "JOIN gold_evidence g ON g.query_id = q.id "
                "JOIN page p ON p.document_id = g.document_id "
                "AND (g.page_no IS NULL OR g.page_no = p.page_no) "
                "WHERE qs.dataset_id = :d"
            ),
            {"d": dataset_id},
        ).all()
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for qid, qtext, doc_id, grade in rows:
        queries[qid] = qtext
        qrels.setdefault(qid, {})[doc_id] = max(int(grade), qrels.get(qid, {}).get(doc_id, 0))
    return SciFactData(
        [r[0] for r in pages], [r[1] or "" for r in pages], dict(sorted(queries.items())), qrels
    )


def bm25_top_k(
    data: SciFactData, k: int = 20, *, k1: float = 1.5, b: float = 0.75
) -> dict[str, list[tuple[str, float]]]:
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(
        data.doc_texts, stopwords="en", stemmer=stemmer, show_progress=False
    )
    index = bm25s.BM25(method="lucene", k1=k1, b=b)
    index.index(corpus_tokens, show_progress=False)
    qids = list(data.queries)
    query_tokens = bm25s.tokenize(
        [data.queries[q] for q in qids], stopwords="en", stemmer=stemmer, show_progress=False
    )
    docs, scores = index.retrieve(query_tokens, k=k, show_progress=False)
    return {
        qid: [(data.doc_ids[int(d)], float(s)) for d, s in zip(docs[i], scores[i], strict=True)]
        for i, qid in enumerate(qids)
    }


def ndcg_at_10(
    qrels: Mapping[str, Mapping[str, int]], runs: Mapping[str, Sequence[tuple[str, float]]]
) -> float:
    from ranx import Qrels, Run, evaluate

    ranx_qrels = Qrels({q: dict(d) for q, d in qrels.items()})
    ranx_run = Run({q: {doc: float(s) for doc, s in ranked} for q, ranked in runs.items()})
    score: Any = evaluate(ranx_qrels, ranx_run, "ndcg@10")
    return float(score)


def _ranking_with_rank_scores(ranked: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """ranx sorts by score; make scores strictly follow list order so ties cannot reorder."""
    n = len(ranked)
    return [(doc, float(n - i)) for i, (doc, _) in enumerate(ranked)]


def rerank_all(
    reranker: Reranker,
    data: SciFactData,
    first_stage: Mapping[str, Sequence[tuple[str, float]]],
    cache_path: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, list[tuple[str, float]]]:
    """Rerank every query's candidates (resumable through `cache_path`)."""
    doc_text = dict(zip(data.doc_ids, data.doc_texts, strict=True))
    done: dict[str, list[tuple[str, float]]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["qid"]] = [(d, s) for d, s in rec["ranked"]]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a") as fh:
        for i, (qid, qtext) in enumerate(data.queries.items()):
            if qid in done:
                continue
            cands = [
                RerankCandidate(doc, rank, score, text=doc_text[doc])
                for rank, (doc, score) in enumerate(first_stage[qid], 1)
            ]
            out = reranker.rerank(QueryInput(qid, text=qtext), cands, "text")
            done[qid] = [(x.chunk_key, x.score) for x in out]
            fh.write(json.dumps({"qid": qid, "ranked": done[qid]}) + "\n")
            fh.flush()
            if progress:
                progress(i + 1, len(data.queries))
    return {qid: done[qid] for qid in data.queries}


def summarize(
    data: SciFactData,
    first_stage: Mapping[str, Sequence[tuple[str, float]]],
    reranked: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n_queries": len(data.queries),
        "n_docs": len(data.doc_ids),
        "bm25_ndcg@10": ndcg_at_10(data.qrels, first_stage),
        "bm25_ndcg@10_top20_only": ndcg_at_10(
            data.qrels, {q: _ranking_with_rank_scores(r) for q, r in first_stage.items()}
        ),
        "rerankers": {},
    }
    for name, runs in reranked.items():
        score = ndcg_at_10(data.qrels, {q: _ranking_with_rank_scores(r) for q, r in runs.items()})
        result["rerankers"][name] = {
            "ndcg@10": score,
            "lift_vs_bm25": score - result["bm25_ndcg@10"],
        }
    return result
