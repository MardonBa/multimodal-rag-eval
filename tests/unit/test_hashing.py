import os
import subprocess
import sys
from collections import OrderedDict
from typing import Any

import pytest

from mmrag.core.hashing import canonical_json, config_hash

GOLDEN_INPUT = {
    "component": "fixed_tokens",
    "version": "1",
    "params": {
        "size": 512,
        "overlap": 64,
        "tokenizer": "o200k_base",
        "ratio": 0.5,
        "flag": True,
        "tags": ["b", "a"],
        "nested": {"z": None, "a": [1, 2.5, "x"]},
        "unicode": "café",
    },
    "upstream": {"dataset": "abc123"},
}
# Changing this value means every cached artifact hash changes. Only update it deliberately,
# with a Decisions-log entry in docs/DESIGN.md.
GOLDEN_HASH = "3516ada82bf9864e14b82f515bd90adceb3907334c2b089ddff78181fee23011"


def _golden() -> str:
    g = GOLDEN_INPUT
    return config_hash(g["component"], g["version"], g["params"], g["upstream"])


def test_golden_hash() -> None:
    assert _golden() == GOLDEN_HASH


def test_key_order_independent() -> None:
    a = {"b": 1, "a": {"y": 2, "x": 3}}
    b: OrderedDict[str, Any] = OrderedDict([("a", OrderedDict([("x", 3), ("y", 2)])), ("b", 1)])
    assert config_hash("c", "1", a) == config_hash("c", "1", b)


@pytest.mark.parametrize("seed", ["0", "1", "12345"])
def test_stable_across_processes(seed: str) -> None:
    code = "from tests.unit.test_hashing import _golden; print(_golden())"
    env = {**os.environ, "PYTHONHASHSEED": seed}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        cwd=os.getcwd(),
    )
    assert out.stdout.strip() == _golden()


def test_tuple_equals_list_and_sets_sorted() -> None:
    assert canonical_json({"a": (1, 2)}) == canonical_json({"a": [1, 2]})
    assert canonical_json({"s": {"b", "a", "c"}}) == '{"s":["a","b","c"]}'


def test_int_and_float_are_distinct() -> None:
    assert config_hash("c", "1", {"x": 1}) != config_hash("c", "1", {"x": 1.0})


def test_upstream_and_version_change_hash() -> None:
    base = config_hash("c", "1", {"x": 1}, {"up": "h1"})
    assert base != config_hash("c", "2", {"x": 1}, {"up": "h1"})
    assert base != config_hash("c", "1", {"x": 1}, {"up": "h2"})


@pytest.mark.parametrize(
    "bad",
    [
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": b"bytes"},
        {1: "non-str key"},
        {"x": object()},
    ],
)
def test_rejects_non_canonical_values(bad: dict) -> None:  # type: ignore[type-arg]
    with pytest.raises((TypeError, ValueError)):
        config_hash("c", "1", bad)


def test_requires_component_and_version() -> None:
    with pytest.raises(ValueError):
        config_hash("", "1")
    with pytest.raises(ValueError):
        config_hash("c", "")
