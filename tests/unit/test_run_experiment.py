"""Experiment parsing, matrix expansion, hashing and skip rules (no DB)."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from mmrag.run import ExperimentError, expand, load_experiment, parse_experiment
from mmrag.run.plan import PlanHasher
from mmrag.run.timing import time_stage


def exp(**over: Any) -> Any:
    data: dict[str, Any] = {
        "name": "t",
        "datasets": ["tiny_mm"],
        "chunkers": ["page_image", {"fixed_tokens": {"size": 512, "overlap": 64}}],
        "embedders": [{"model": "fake-embedder", "modes": ["text", "image"], "dims": [64, 32]}],
        "retrievers": ["bm25", "dense"],
        "rerankers": ["none", {"fake-reranker": {"input_modes": ["text", "image"]}}],
    }
    data.update(over)
    return parse_experiment(data)


def test_example_files_load_and_expand() -> None:
    for name in ("tiny_mm_fakes", "phase1"):
        e = load_experiment(f"experiments/{name}.yaml")
        assert expand(e)
    assert len(expand(load_experiment("experiments/tiny_mm_fakes.yaml"))) == 8


def test_expansion_is_deterministic_and_unique() -> None:
    a, b = expand(exp()), expand(exp())
    assert [x.run_hash for x in a] == [x.run_hash for x in b]
    assert len({x.run_hash for x in a}) == len(a)
    assert [x.index for x in a] == list(range(len(a)))


def test_bm25_ignores_embedders_and_dims() -> None:
    specs = expand(exp())
    bm25 = [s for s in specs if s.retriever == "bm25"]
    # 2 chunkers x 1 bm25 mode x (none + 2 reranker modes)
    assert len(bm25) == 6
    assert all(s.embedder is None and s.dim is None and s.lexical_hash for s in bm25)
    dense = [s for s in specs if s.retriever == "dense"]
    assert len(dense) == 2 * 2 * 2 * 3  # chunkers x modes x dims x rerankers
    assert all(s.embedding_hash and not s.lexical_hash for s in dense)


def test_reranker_none_has_no_mode_and_others_get_one_config_per_input_mode() -> None:
    specs = [s for s in expand(exp()) if s.retriever == "bm25" and s.chunker.name == "page_image"]
    assert sorted(str(s.reranker_mode) for s in specs) == ["None", "image", "text"]
    assert {s.reranker.name for s in specs if s.reranker_mode is None} == {"none"}


def test_mrl_children_are_truncated_siblings_of_the_native_set() -> None:
    specs = [
        s
        for s in expand(exp())
        if s.retriever == "dense" and s.mode == "text" and s.reranker_mode is None
    ]
    native = next(s for s in specs if s.dim == 64 and s.chunker.name == "page_image")
    child = next(s for s in specs if s.dim == 32 and s.chunker.name == "page_image")
    assert not native.truncated and native.embedding_hash == native.parent_embedding_hash
    assert child.truncated and child.parent_embedding_hash == native.embedding_hash
    assert child.embedding_hash != native.embedding_hash
    assert child.chunk_set_hash == native.chunk_set_hash


def test_hashes_follow_the_upstream_chain() -> None:
    base = expand(exp())[0]
    other_chunker = expand(exp(chunkers=[{"fixed_tokens": {"size": 256}}]))[0]
    assert base.chunk_set_hash != other_chunker.chunk_set_hash
    by_version = expand(exp(), dataset_versions={"tiny_mm": "v2"})[0]
    assert by_version.chunk_set_hash != base.chunk_set_hash
    assert by_version.run_hash != base.run_hash
    # rerankers don't change the index, only the pipeline and run
    specs = [
        s for s in expand(exp()) if s.retriever == "dense" and s.dim == 64 and s.mode == "text"
    ]
    assert len({s.embedding_hash for s in specs if s.chunker.name == "page_image"}) == 1
    assert len({s.pipeline_hash for s in specs if s.chunker.name == "page_image"}) == 3


def test_exclude_rules_match_subsets_and_any_of() -> None:
    all_ = expand(exp())
    fewer = expand(exp(exclude=[{"chunker": "fixed_tokens", "mode": "image"}]))
    assert not any(s.chunker.name == "fixed_tokens" and s.mode == "image" for s in fewer)
    assert any(s.chunker.name == "fixed_tokens" and s.mode == "text" for s in fewer)
    assert len(fewer) < len(all_)
    anyof = expand(exp(exclude=[{"dataset": "tiny_mm", "mode": ["image", "text"]}]))
    assert not anyof  # bm25 counts as mode text
    by_alias = expand(exp(exclude=[{"model": "fake-embedder"}]))
    assert {s.retriever for s in by_alias} == {"bm25"}
    by_dim = expand(exp(exclude=[{"dim": 32}]))
    assert not any(s.dim == 32 for s in by_dim)
    assert len(by_dim) < len(all_)


def test_final_k_is_not_part_of_any_hash_and_is_validated() -> None:
    a = expand(exp(final_k=[1, 5]))
    b = expand(exp(final_k=[1, 5, 10, 20]))
    assert [s.run_hash for s in a] == [s.run_hash for s in b]
    assert a[0].final_ks == (1, 5)
    assert expand(exp(final_k=10))[0].final_ks == (10,)
    with pytest.raises(ExperimentError, match="exceeds candidate_k"):
        exp(final_k=[5, 30])
    assert expand(exp(candidate_k=5))[0].final_ks == (1, 5)  # default k's capped at candidate_k


def test_candidate_k_and_latency_change_hashes() -> None:
    base = expand(exp())[0]
    assert expand(exp(candidate_k=10))[0].pipeline_hash != base.pipeline_hash
    assert expand(exp(latency={"warmup": 1}))[0].run_hash != base.run_hash
    assert expand(exp(latency={"warmup": 1}))[0].pipeline_hash == base.pipeline_hash


def test_skip_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    e = exp(
        embedders=[{"model": "openai-te3-small", "modes": ["text"]}],
        retrievers=["dense"],
        rerankers=["none", "jev"],
    )
    reasons = {s.reranker.name: s.skip_reason for s in expand(e)}
    assert "OPENAI_API_KEY" in (reasons["none"] or "")
    assert "OPENAI_API_KEY" in (reasons["jev"] or "")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    reasons = {s.reranker.name: s.skip_reason for s in expand(e)}
    assert reasons["none"] is None
    assert "TYPESAFE_API_KEY" in (reasons["jev"] or "")


def test_caption_modes_need_a_captions_block() -> None:
    caption_embedder = [{"model": "fake-embedder", "modes": ["caption"]}]
    with pytest.raises(ExperimentError, match="captions"):
        exp(embedders=caption_embedder)
    e = exp(embedders=caption_embedder, captions={"kind": "fake", "prompt_version": "v1"})
    specs = [s for s in expand(e) if s.retriever == "dense"]
    assert all(s.enrichment_hash for s in specs)
    assert PlanHasher().enrichment_hash(e.captions) == specs[0].enrichment_hash
    text_only = [s for s in expand(e) if s.retriever == "bm25"]
    assert all(s.enrichment_hash is None for s in text_only)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"datasets": []}, "datasets"),
        ({"bogus": 1}, "unknown key"),
        ({"embedders": [{"model": "m", "modes": ["pixels"]}]}, "unknown input mode"),
        ({"embedders": [{"model": "m", "dims": [64, 64]}]}, "duplicate"),
        ({"embedders": [{"model": "m", "dims": [64], "native_dim": 32}]}, "exceeds native_dim"),
        ({"retrievers": ["late_interaction"]}, "unknown retriever"),
        ({"exclude": [{"flavor": "x"}]}, "unknown axis"),
        ({"exclude": [{}]}, "empty rule"),
        ({"latency": {"repetitions": 0}}, "repetitions"),
        ({"candidate_k": "twenty"}, "candidate_k"),
        ({"rerankers": [{"none": {"x": 1}}]}, "takes no parameters"),
        ({"embedders": []}, "embedders: required"),
    ],
)
def test_validation_errors_name_the_problem(over: dict[str, Any], match: str) -> None:
    with pytest.raises(ExperimentError, match=match):
        exp(**over)


def test_load_experiment_errors(tmp_path: Any) -> None:
    with pytest.raises(ExperimentError, match="cannot read"):
        load_experiment(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed")
    with pytest.raises(ExperimentError, match="invalid YAML"):
        load_experiment(bad)
    good = tmp_path / "x.yaml"
    good.write_text(yaml.safe_dump({"name": "x", "datasets": ["d"], "retrievers": ["bm25"]}))
    with pytest.raises(ExperimentError, match=r"x\.yaml.*chunkers"):
        load_experiment(good)


def test_timer_overhead_is_below_0_1_ms_per_stage() -> None:
    n = 20_000
    total = sum(time_stage(lambda: None)[1] for _ in range(n))
    assert total / n < 0.1


def test_query_sampling_experiment_level_and_per_reranker_override() -> None:
    e = exp(
        queries={"sample": 60, "seed": 1},
        rerankers=["none", {"fake-reranker": {"input_modes": ["text"], "queries": {"sample": 20}}}],
    )
    assert e.queries is not None and (e.queries.sample, e.queries.seed) == (60, 1)
    specs = expand(e)
    plain = [s for s in specs if s.reranker.name == "none"]
    reranked = [s for s in specs if s.reranker.name != "none"]
    assert all(s.queries is not None and s.queries.sample == 60 for s in plain)
    assert all(
        s.queries is not None and (s.queries.sample, s.queries.seed) == (20, 1) for s in reranked
    )


def test_sampling_is_part_of_the_run_hash_but_not_the_artifact_hashes() -> None:
    base = expand(exp())[0]
    sampled = expand(exp(queries={"sample": 5}))[0]
    assert sampled.run_hash != base.run_hash
    assert sampled.chunk_set_hash == base.chunk_set_hash
    assert sampled.pipeline_hash == base.pipeline_hash if hasattr(base, "pipeline_hash") else True
    assert expand(exp(queries={"sample": 5}))[0].run_hash == sampled.run_hash
    assert expand(exp(queries={"sample": 5, "seed": 2}))[0].run_hash != sampled.run_hash


def test_bad_sampling_is_rejected() -> None:
    with pytest.raises(ExperimentError, match="queries"):
        exp(queries={"sample": 5, "bogus": 1})


def test_truncated_exclude_rule_matches_boolean_axis() -> None:
    e = exp(
        embedders=[{"model": "fake-embedder", "modes": ["text"], "dims": [64, 32]}],
        rerankers=["none", "fake-reranker"],
        exclude=[{"reranker": "!none", "truncated": True}],
    )
    specs = expand(e)
    truncated = [s for s in specs if s.dim == 32]
    assert truncated and all(s.reranker.name == "none" for s in truncated)
    assert any(s.dim == 64 and s.reranker.name != "none" for s in specs)


def test_query_set_changes_only_the_run_hash_and_shows_in_label_and_axes() -> None:
    base = expand(exp())
    hand = expand(exp(query_set="hand-v1"))
    assert len(hand) == len(base)
    for b, h in zip(base, hand, strict=True):
        assert b.query_set is None and h.query_set == "hand-v1"
        assert h.run_hash != b.run_hash
        assert (h.chunk_set_hash, h.embedding_hash, h.lexical_hash, h.pipeline_hash) == (
            b.chunk_set_hash, b.embedding_hash, b.lexical_hash, b.pipeline_hash
        )  # fmt: skip
        assert "query_set" not in b.axes and h.axes["query_set"] == "hand-v1"
        assert h.label.startswith("tiny_mm/hand-v1 | ")
    assert expand(exp(query_set="hand-v2"))[0].run_hash != hand[0].run_hash


def test_query_set_must_be_a_string() -> None:
    with pytest.raises(ExperimentError, match="query_set"):
        exp(query_set=["a"])
