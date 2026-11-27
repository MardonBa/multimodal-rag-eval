"""Liquid d1-2B through a llama.cpp server (`llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 ...`).

`POST {base_url}/v1/systemone` with `state`, `questions` and, for image modes, `images` as
base64 data URIs. Candidates are sent one request each (bounded concurrency; the server's
parallel slots decide whether that actually overlaps). The response format is parsed tolerantly.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate
from mmrag.rerank import templates
from mmrag.rerank.base import IMAGE_MODES
from mmrag.rerank.http import HttpDecisionReranker
from mmrag.rerank.systemone import data_uri, state_for

SLUG = "d1-2b-llamacpp"
DEFAULT_URL = "http://127.0.0.1:8080"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def server_reachable(base_url: str = DEFAULT_URL, timeout_s: float = 1.0) -> bool:
    try:
        return httpx.get(base_url.rstrip("/") + "/health", timeout=timeout_s).status_code < 500
    except httpx.HTTPError:
        return False


class D1LlamaCppReranker(HttpDecisionReranker):
    _name = SLUG

    def __init__(
        self,
        *,
        input_mode: InputMode = "text",
        base_url: str = DEFAULT_URL,
        prompt_version: str = templates.RELEVANCE_V1,
        concurrency: int = 1,
        max_retries: int = 2,
        timeout_s: float = 120.0,
        backoff_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            input_mode=input_mode,
            prompt_version=prompt_version,
            concurrency=concurrency,
            max_retries=max_retries,
            timeout_s=timeout_s,
            backoff_s=backoff_s,
            transport=transport,
            sleep=sleep,
        )
        self.base_url = base_url.rstrip("/")
        local = (urlparse(self.base_url).hostname or "") in LOCAL_HOSTS
        self._params.update(
            {
                "batch_mode": "sequential" if concurrency == 1 else "concurrent",
                "includes_network": not local,
                "runtime": "llama.cpp",
                "base_url": self.base_url,
            }
        )

    @property
    def _url(self) -> str:
        return self.base_url + "/v1/systemone"

    def _body(
        self, query: QueryInput, candidate: RerankCandidate, input_mode: InputMode
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "state": state_for(query, candidate, input_mode),
            "questions": templates.questions(self.prompt_version),
        }
        if input_mode in IMAGE_MODES:
            assert candidate.image is not None
            body["images"] = [data_uri(candidate.image)]
        return body
