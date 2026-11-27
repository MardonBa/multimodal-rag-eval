"""Jev (TypeSafe AI) decision reranker, over HTTP.

Jev is a decision model with the System One interface: one `noul` relevance question per
(query, passage); the answer's `noul` is P(yes). Text input only (image pages go through their
caption). Two routes: TypeSafe native (`TYPESAFE_API_KEY`, optional `TYPESAFE_ENDPOINT` base
URL; the raw path `/v1/systemone` is unverified) and OpenRouter (`OPENROUTER_API_KEY`,
`POST /api/v1/systemone`, model `typesafe/jev-1.13`).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate
from mmrag.rerank import templates
from mmrag.rerank.base import MissingApiKeyError
from mmrag.rerank.http import HttpDecisionReranker
from mmrag.rerank.systemone import state_for

SLUG = "jev"
ROUTES: dict[str, dict[str, str]] = {
    "typesafe": {
        "base_url": "https://api.typesafe.ai",
        "path": "/v1/systemone",
        "key_env": "TYPESAFE_API_KEY",
        "endpoint_env": "TYPESAFE_ENDPOINT",
        "model": "jev-1.14.0",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api",
        "path": "/v1/systemone",
        "key_env": "OPENROUTER_API_KEY",
        "endpoint_env": "",
        "model": "typesafe/jev-1.13",
    },
}


def jev_key_available(route: str = "typesafe") -> bool:
    return bool(os.environ.get(ROUTES[route]["key_env"]))


class JevReranker(HttpDecisionReranker):
    _name = SLUG
    supported_modes = frozenset({"text", "caption", "text+caption"})

    def __init__(
        self,
        *,
        input_mode: InputMode = "text",
        route: str = "typesafe",
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        prompt_version: str = templates.RELEVANCE_V1,
        concurrency: int = 8,
        max_retries: int = 4,
        timeout_s: float = 60.0,
        backoff_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if route not in ROUTES:
            raise ValueError(f"unknown Jev route {route!r}; known: {sorted(ROUTES)}")
        if templates.is_graded(prompt_version):
            raise ValueError("Jev is scored with the yes/no template (relevance_v1) only")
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
        defaults = ROUTES[route]
        self.route = route
        self.model_name = model or defaults["model"]
        endpoint_env = defaults["endpoint_env"]
        self.base_url = (
            base_url
            or (os.environ.get(endpoint_env) if endpoint_env else None)
            or defaults["base_url"]
        ).rstrip("/")
        self.api_key_env = api_key_env or defaults["key_env"]
        self._path = defaults["path"]
        self._params.update(
            {
                "batch_mode": "concurrent",
                "includes_network": True,
                "route": route,
                "model": self.model_name,
                "base_url": self.base_url,
            }
        )

    @property
    def _url(self) -> str:
        return self.base_url + self._path

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise MissingApiKeyError(f"{self.api_key_env} is not set; Jev needs an API key")
        return key

    def _before_call(self) -> None:
        self._api_key()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key()}"}

    def _body(
        self, query: QueryInput, candidate: RerankCandidate, input_mode: InputMode
    ) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "state": state_for(query, candidate, input_mode),
            "questions": templates.questions(self.prompt_version),
        }
