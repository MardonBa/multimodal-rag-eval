"""Dataset format adapters. Each exposes `load(source, revision) -> ContractTables` and
`stream(source, revision) -> ContractStream` (lazy corpus, used by ingest)."""

from __future__ import annotations

from collections.abc import Mapping

from mmrag.datasets.adapters.beir import BeirAdapter
from mmrag.datasets.adapters.contract import ContractAdapter
from mmrag.datasets.adapters.vidore_v3 import VidoreV3Adapter
from mmrag.datasets.model import DatasetLoadError

ADAPTERS = ("contract", "beir", "vidore_v3")
Adapter = ContractAdapter | BeirAdapter | VidoreV3Adapter


def detect_adapter(source: str) -> str:
    repo = source.lower().removeprefix("hf://")
    if repo.startswith("vidore/vidore_v3"):
        return "vidore_v3"
    if repo.startswith(("beir/", "mteb/")):
        return "beir"
    return "contract"


def get_adapter(
    name: str | None,
    source: str,
    *,
    query_language: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> Adapter:
    name = name or detect_adapter(source)
    if name == "vidore_v3":
        return VidoreV3Adapter(query_language=query_language)
    if name == "beir":
        return BeirAdapter()
    if name == "contract":
        return ContractAdapter(column_map=column_map)
    raise DatasetLoadError(f"unknown adapter {name!r}; choose from {', '.join(ADAPTERS)}")
