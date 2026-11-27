"""Deterministic query sampling."""

from __future__ import annotations

from mmrag.core.sampling import sample_external_ids, sampled_ids_from_metadata

IDS = [f"q{i}" for i in range(100)]


def test_sample_is_deterministic_and_independent_of_input_order() -> None:
    a = sample_external_ids(IDS, 10, 0)
    assert a == sample_external_ids(reversed(IDS), 10, 0)
    assert len(a) == 10 and a <= set(IDS)


def test_seed_changes_the_sample() -> None:
    assert sample_external_ids(IDS, 10, 0) != sample_external_ids(IDS, 10, 1)


def test_sample_larger_than_the_set_keeps_every_id() -> None:
    assert sample_external_ids(IDS, 500) == frozenset(IDS)


def test_metadata_without_sampling_means_every_query() -> None:
    assert sampled_ids_from_metadata(None, IDS) is None
    assert sampled_ids_from_metadata({"queries": None}, IDS) is None
    assert sampled_ids_from_metadata({}, IDS) is None


def test_metadata_sample_matches_direct_sampling() -> None:
    meta = {"queries": {"sample": 7, "seed": 3}}
    assert sampled_ids_from_metadata(meta, IDS) == sample_external_ids(IDS, 7, 3)
