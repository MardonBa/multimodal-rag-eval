"""Canonical JSON and config hashing (DESIGN.md §10).

`config_hash` identifies every cacheable artifact (chunk sets, enrichments, embedding sets,
pipeline configs, runs). Identical inputs must give identical hashes across processes,
dict key order, and operating systems, so canonicalization is strict:

- dict keys must be strings and are sorted;
- tuples become lists; sets/frozensets become sorted lists;
- floats must be finite (NaN/inf are rejected) and integral floats stay floats (1.0 != 1);
- bytes are rejected (hash them yourself and pass the hex digest);
- anything else that isn't a JSON scalar raises TypeError.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

HASH_ALGORITHM = "sha256"


def _normalize(value: Any, path: str = "$") -> Any:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}: {value!r}")
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(key, str):
                raise TypeError(f"non-string dict key at {path}: {key!r}")
            out[key] = _normalize(item, f"{path}.{key}")
        return out
    if isinstance(value, list | tuple):
        return [_normalize(v, f"{path}[{i}]") for i, v in enumerate(value)]  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
    if isinstance(value, set | frozenset):
        items = [_normalize(v, f"{path}{{}}") for v in value]  # pyright: ignore[reportUnknownVariableType]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
    raise TypeError(f"unsupported type at {path}: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Deterministic JSON text for `value` (see module docstring for the rules)."""
    return json.dumps(
        _normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_hash(
    component: str,
    version: str,
    params: Mapping[str, Any] | None = None,
    upstream: Mapping[str, str] | None = None,
) -> str:
    """Hash of {component, version, params, upstream hashes} as canonical JSON.

    `upstream` maps a role name (e.g. "chunk_set") to that artifact's config hash, which is
    how the hash chain dataset -> chunk_set -> enrichment -> embedding_set -> run is formed.
    """
    if not component:
        raise ValueError("component must be non-empty")
    if not version:
        raise ValueError("version must be non-empty")
    payload = {
        "component": component,
        "version": version,
        "params": dict(params or {}),
        "upstream": dict(upstream or {}),
    }
    return sha256_hex(canonical_json(payload).encode("utf-8"))
