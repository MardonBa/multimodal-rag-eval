"""Shared fakes for the rerank unit tests (contains no tests)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np

from mmrag.interfaces.fakes import tokens


def overlap(state: Any) -> float:
    """Deterministic pseudo-probability: query/document token overlap in [0, 1)."""
    q = set(tokens(state["query"]))
    d = set(tokens(state.get("document")))
    return len(q & d) / (len(q) + 1)


class SpyD1Model:
    """Stands in for the d1 model: records every `system_one_batch` call."""

    def __init__(self) -> None:
        self.batch_calls: list[tuple[Sequence[tuple[Any, ...]], dict[str, Any]]] = []
        self.single_calls = 0

    def system_one(self, *args: Any, **kwargs: Any) -> Any:
        self.single_calls += 1
        raise AssertionError("rerankers must use system_one_batch")

    def system_one_batch(self, requests: Sequence[tuple[Any, ...]], **kwargs: Any) -> list[Any]:
        self.batch_calls.append((list(requests), kwargs))
        out: list[Any] = []
        for req in requests:
            state, questions = req[0], req[1]
            q = questions["relevant"]
            p = overlap(state)
            if q["type"] == "noul":
                out.append({"answers": {"relevant": {"type": "noul", "noul": p}}})
            else:
                n = len(q["criteria"])
                probs = np.zeros(n)
                probs[min(n - 1, int(p * n))] = 1.0
                out.append(
                    {
                        "answers": {
                            "relevant": {
                                "type": "score",
                                "score": float(np.argmax(probs)),
                                "probabilities": {str(i): float(x) for i, x in enumerate(probs)},
                            }
                        }
                    }
                )
        return out


class FakePredictModel:
    """Stands in for a sentence-transformers CrossEncoder."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, pairs: Sequence[tuple[str, str]], **kwargs: Any) -> list[float]:
        self.calls += 1
        return [overlap({"query": q, "document": d}) * 10 - 5 for q, d in pairs]


def systemone_handler(seen: list[dict[str, Any]], *, fail_first: int = 0, status: int = 503) -> Any:
    """httpx.MockTransport handler answering System One requests like the Jev API."""
    state = {"failures": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if state["failures"] < fail_first:
            state["failures"] += 1
            return httpx.Response(status)
        p = overlap(body["state"])
        return httpx.Response(
            200, json={"answers": {"relevant": {"type": "noul", "noul": p, "confidence": 0.9}}}
        )

    return handler
