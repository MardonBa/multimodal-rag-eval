"""PrecomputedCaptioner passes the contract kit and looks captions up without a model."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mmrag.core.hashing import config_hash
from mmrag.enrich import caption_config_hash
from mmrag.enrich.base import CaptionError
from mmrag.enrich.precomputed import META_KEY, PrecomputedCaptioner
from mmrag.interfaces.contracts import CaptionerContract, samples
from mmrag.interfaces.types import CaptionTarget


def write_set(path: Path, captions: dict[str, str]) -> Path:
    meta = {
        "config_hash": config_hash("caption:cli:muse", "1", {"model": "m"}, {"prompt": "dense_v1"}),
        "prompt_version": "dense_v1",
        "model": "m",
        "revision": "r",
        "kind": "cli:muse",
        "captioner_name": "caption:cli:muse",
        "captioner_version": "1",
        "captioner_params": {"model": "m"},
    }
    ids = list(captions)
    table = pa.table(
        {
            "corpus_id": ids,
            "caption": [captions[i] for i in ids],
            "latency_ms": pa.array([1.5] * len(ids), pa.float64()),
            "input_tokens": pa.array([10] * len(ids), pa.int64()),
            "output_tokens": pa.array([None] * len(ids), pa.int64()),
            "cost_usd": pa.array([None] * len(ids), pa.float64()),
            "metadata_json": [json.dumps({"k": i}) for i in ids],
        }
    ).replace_schema_metadata({META_KEY: json.dumps(meta).encode()})
    pq.write_table(table, path)
    return path


class TestPrecomputedContract(CaptionerContract):
    @pytest.fixture(autouse=True)
    def _path(self, tmp_path: Path) -> None:
        rows = [r for r in samples().tables.corpus if r.image]
        self.path = write_set(
            tmp_path / "set.parquet", {r.corpus_id: f"cap {r.corpus_id}" for r in rows}
        )

    def make(self) -> PrecomputedCaptioner:
        return PrecomputedCaptioner(self.path)


def test_lookup_hash_and_missing(tmp_path: Path) -> None:
    pre = PrecomputedCaptioner(write_set(tmp_path / "s.parquet", {"a": "alpha"}))
    res = pre.caption(CaptionTarget("page", "a", b""), "ignored")
    assert (res.text, res.latency_ms, res.input_tokens, res.metadata) == (
        "alpha",
        1.5,
        10,
        {"k": "a"},
    )
    assert caption_config_hash(pre, "anything") == pre.meta["config_hash"]
    with pytest.raises(CaptionError):
        pre.caption(CaptionTarget("page", "zzz", b""), "p")


def test_rejects_non_caption_set(tmp_path: Path) -> None:
    pq.write_table(pa.table({"x": [1]}), tmp_path / "plain.parquet")
    with pytest.raises(ValueError, match="not an mmrag caption set"):
        PrecomputedCaptioner(tmp_path / "plain.parquet")
