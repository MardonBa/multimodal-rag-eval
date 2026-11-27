"""Pointwise System One rerankers over HTTP (Jev API, llama.cpp `/v1/systemone`).

One request per candidate, issued with bounded concurrency. Transient failures (transport
errors, HTTP 408/429/5xx) are retried with exponential backoff; every retry and final failure
is counted in `stats`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate, ScoredChunk
from mmrag.rerank import templates
from mmrag.rerank.base import RerankerBase, RerankError, order_by_score
from mmrag.rerank.systemone import score_from_payload

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class HttpDecisionReranker(RerankerBase):
    """Subclasses provide `_url`, `_headers()` and `_body(query, candidate, input_mode)`."""

    kind = "decision"

    def __init__(
        self,
        *,
        input_mode: InputMode,
        prompt_version: str,
        concurrency: int,
        max_retries: int,
        timeout_s: float,
        backoff_s: float,
        transport: httpx.BaseTransport | None,
        sleep: Callable[[float], None],
    ) -> None:
        super().__init__(input_mode=input_mode)
        templates.questions(prompt_version)
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.prompt_version = prompt_version
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.backoff_s = backoff_s
        self._transport = transport
        self._sleep = sleep
        self._lock = threading.Lock()
        self._params.update(
            {
                "prompt_version": prompt_version,
                "concurrency": concurrency,
                "max_retries": max_retries,
            }
        )

    # -- subclass hooks -------------------------------------------------------------------
    @property
    def _url(self) -> str:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        return {}

    def _body(
        self, query: QueryInput, candidate: RerankCandidate, input_mode: InputMode
    ) -> dict[str, Any]:
        raise NotImplementedError

    # -- machinery ------------------------------------------------------------------------
    def _bump(self, **deltas: int) -> None:
        with self._lock:
            for key, value in deltas.items():
                setattr(self.stats, key, getattr(self.stats, key) + value)

    def _post(self, client: httpx.Client, body: Mapping[str, Any]) -> Any:
        """POST with retries; returns the decoded JSON payload."""
        attempt = 0
        while True:
            failure: str
            try:
                resp = client.post(self._url, json=body, headers=self._headers())
            except httpx.TransportError as exc:
                failure = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code < 300:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        self._bump(errors=1)
                        raise RerankError(f"{self._url}: response is not JSON") from exc
                failure = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in RETRY_STATUS:
                    self._bump(errors=1)
                    raise RerankError(f"{self._url}: {failure}")
            if attempt >= self.max_retries:
                self._bump(errors=1)
                raise RerankError(f"{self._url}: giving up after {attempt} retries ({failure})")
            attempt += 1
            self._bump(retries=1)
            self._sleep(self.backoff_s * 2 ** (attempt - 1))

    def _score_one(
        self,
        client: httpx.Client,
        query: QueryInput,
        candidate: RerankCandidate,
        input_mode: InputMode,
    ) -> float:
        payload = self._post(client, self._body(query, candidate, input_mode))
        try:
            return score_from_payload(payload, self.prompt_version)
        except RerankError:
            self._bump(errors=1)
            raise

    def rerank(
        self, query: QueryInput, candidates: Sequence[RerankCandidate], input_mode: InputMode
    ) -> list[ScoredChunk]:
        self._prepare(candidates, input_mode)
        if not candidates:
            return []
        self._before_call()
        retries_before = self.stats.retries
        start = time.perf_counter()
        with (
            httpx.Client(transport=self._transport, timeout=self.timeout_s) as client,
            ThreadPoolExecutor(max_workers=self.concurrency) as pool,
        ):
            scores = list(
                pool.map(lambda c: self._score_one(client, query, c, input_mode), candidates)
            )
        self.stats.last_ms = (time.perf_counter() - start) * 1000
        self.stats.calls += 1
        self.stats.requests += len(candidates)
        self.stats.last_retries = self.stats.retries - retries_before
        return order_by_score(candidates, scores)

    def _before_call(self) -> None:
        """Hook: raise before any request is sent (e.g. missing API key)."""
