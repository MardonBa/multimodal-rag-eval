"""Per-query retrieval metrics on evidence-level crediting (DESIGN.md §7.2, §7.3).

Everything derives from `ranks`: for each gold item, the 1-based rank of the first returned
chunk that covers it under a relevance policy (0 = never covered). A gold item is credited once,
at that rank, however many later chunks also cover it.

Definitions (G gold items with grades g_j, ranked list of n chunks):
* Evidence Recall@k = |{j : 0 < rank_j <= k}| / G
* Hit@k             = 1 if any gold item has 0 < rank_j <= k
* MRR               = 1 / min rank_j over covered items (over the whole list; 0 if none)
* nDCG@k            = DCG@k / IDCG@k with gain(i) = sum of gain(g_j) over items first covered at
                      rank i and discount 1/log2(i+1). IDCG uses the gold grades sorted
                      descending (evidence level), so with whole-page chunks and the `page`
                      policy this is exactly standard qrels nDCG.
* Recall@Budget(B)  = recall over the longest ranked prefix whose cumulative cost is <= B. Chunks
                      are taken in rank order and the prefix stops at the first chunk that would
                      push the total past B (a total exactly equal to B still fits).

Gain convention: `linear` (default) uses the grade itself as gain, which is what `ranx.ndcg`
(Jarvelin et al.) does, so results match ranx exactly. `exponential` uses 2**grade - 1, matching
`ranx.ndcg_burges`.

Chunk cost for Recall@Budget (`chunk_cost`): text chunks cost their `o200k_base` token count;
`image` and `mixed` chunks (which carry a page image) cost a fixed `image_token_cost`
(default 1,000) and their text is not added on top, because it is the same page content.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

import numpy as np
import tiktoken
from numpy.typing import NDArray

from mmrag.interfaces.protocols import RelevancePolicy
from mmrag.interfaces.types import GoldItem, Locator

Gain = Literal["linear", "exponential"]
MetricKey = tuple[str, int | None]  # (metric name, k or budget B)

RECALL = "evidence_recall"
NDCG = "ndcg"
HIT = "hit"
MRR = "mrr"
BUDGET_RECALL = "recall_at_budget"

DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 20)
DEFAULT_BUDGETS: tuple[int, ...] = (2000, 4000, 8000)
DEFAULT_IMAGE_TOKEN_COST = 1000

_Ints = NDArray[np.int64]
_Floats = NDArray[np.float64]


def chunk_cost(
    modality: str, token_count: int | None, image_token_cost: int, text: str | None = None
) -> int:
    """Budget cost of a chunk; falls back to counting `text` with o200k_base if no count."""
    if modality in ("image", "mixed"):
        return image_token_cost
    if token_count is not None:
        return token_count
    if not text:
        return 0
    return count_tokens(text)


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def first_cover_ranks(
    ranked_spans: Sequence[Sequence[Locator]],
    gold: Sequence[GoldItem],
    policy: RelevancePolicy,
) -> _Ints:
    """Rank (1-based) of the first chunk covering each gold item; 0 where none does."""
    out = np.zeros(len(gold), dtype=np.int64)
    for j, item in enumerate(gold):
        for i, spans in enumerate(ranked_spans):
            if policy.covers(spans, item):
                out[j] = i + 1
                break
    return out


@lru_cache(maxsize=8)
def _discounts(n: int) -> _Floats:
    return 1.0 / np.log2(np.arange(2, n + 2, dtype=np.float64))


def _gain(grades: _Floats, gain: Gain) -> _Floats:
    return grades if gain == "linear" else np.power(2.0, grades) - 1.0


def ndcg_at_k(ranks: _Ints, grades: _Floats, n_ranked: int, k: int, gain: Gain) -> float:
    if grades.size == 0:
        return 0.0
    gains = _gain(grades, gain)
    ideal = np.sort(gains)[::-1][:k]
    idcg = float(np.sum(ideal * _discounts(max(k, 1))[: ideal.size]))
    if idcg == 0.0:
        return 0.0
    n = min(n_ranked, k)
    by_rank = np.zeros(n, dtype=np.float64)
    for r, g in zip(ranks, gains, strict=True):
        if 0 < r <= n:
            by_rank[r - 1] += g
    return float(np.sum(by_rank * _discounts(max(n, 1))[:n])) / idcg


def query_metrics(
    ranks: _Ints,
    grades: _Floats,
    costs: _Ints,
    ks: Sequence[int],
    budgets: Sequence[int],
    gain: Gain = "linear",
) -> dict[MetricKey, float]:
    """All metrics for one query. `costs[i]` is the budget cost of the chunk at rank i+1."""
    g = ranks.size
    covered = ranks[ranks > 0]
    out: dict[MetricKey, float] = {}
    for k in ks:
        n_hit = int(np.count_nonzero(covered <= k))
        out[(RECALL, k)] = n_hit / g
        out[(HIT, k)] = 1.0 if n_hit else 0.0
        out[(NDCG, k)] = ndcg_at_k(ranks, grades, costs.size, k, gain)
    out[(MRR, None)] = 1.0 / float(covered.min()) if covered.size else 0.0
    cumulative = np.cumsum(costs)
    for budget in budgets:
        n_fit = int(np.searchsorted(cumulative, budget, side="right"))
        out[(BUDGET_RECALL, budget)] = int(np.count_nonzero(covered <= n_fit)) / g
    return out
