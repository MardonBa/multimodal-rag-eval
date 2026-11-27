"""The checked-in OpenAPI document (web/openapi.json) matches the app: the frozen API contract."""

from __future__ import annotations

import json
from pathlib import Path

from mmrag.api.app import openapi_schema

SCHEMA = Path(__file__).resolve().parents[2] / "web" / "openapi.json"


def test_openapi_json_is_current() -> None:
    current = json.loads(json.dumps(openapi_schema(), sort_keys=True))
    assert json.loads(SCHEMA.read_text()) == current, (
        "API changed: run `uv run mmrag api-schema` and commit web/openapi.json"
    )


def test_every_route_documents_the_error_envelope() -> None:
    doc = openapi_schema()
    for path, ops in doc["paths"].items():
        for op in ops.values():
            assert "404" in op["responses"], path
