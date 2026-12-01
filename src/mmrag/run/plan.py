"""Matrix expansion and dry-run planning (IMPLEMENTATION.md WS-G).

`expand()` is a pure function of the experiment (plus, optionally, the ingested dataset
versions and a `Hasher`), so the result is deterministic. Every `RunSpec` carries the hash of
each artifact it depends on, computed with the same `config_hash` chain the builders use
(dataset -> chunk_set -> enrichment -> embedding_set (-> truncated child) / lexical_index ->
pipeline_config -> run), so a dry run can tell which artifacts already exist.

Design decision (`final_k` list): retrieval and reranking run once per config at depth
`candidate_k`; both full ranked lists are stored in `run_result`, and metrics are scored at
every `final_k` (`score_run(ks=...)`). That is cheaper than one pipeline config per k and gives
identical numbers, because top-k of a stored ranking is the ranking truncated. The `final_k`
column of `pipeline_config` therefore holds the stored depth (`candidate_k`), and the k list
is kept in `run.metadata`, not in any hash.

Hybrid (`retriever: hybrid`): a spec carries both the dense side (`embedder`, `mode`, `dim`,
`embedding_hash`) and the BM25 side (`lexical_mode`, `lexical_hash`), each hashed exactly as the
plain `dense` / `bm25` configs hash them so the artifacts are shared. The run's index identity is
`hybrid_index_hash(embedding_hash, lexical_hash, fusion)`; `fusion` (RRF k, resolved depth,
weights) also goes into the pipeline hash. bm25 and dense hashes are unchanged.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import Engine, func, select

from mmrag.core.hashing import config_hash
from mmrag.db import schema as s
from mmrag.run.experiment import (
    DEFAULT_RRF_K,
    NO_RERANKER,
    CaptionSpec,
    ChunkerSpec,
    EmbedderSpec,
    Experiment,
    LatencySpec,
    QuerySampling,
    RerankerSpec,
)

HASH_VERSION = "1"
UNINGESTED = "uningested"
CAPTION_MODES = frozenset({"caption", "text+caption"})


class Hasher(Protocol):
    """Artifact hash recipes and skip rules; `Resolver`s implement this."""

    def chunk_set_hash(self, dataset: str, dataset_version: str, chunker: ChunkerSpec) -> str: ...

    def enrichment_hash(self, captions: CaptionSpec) -> str: ...

    def embedding_set_hash(
        self,
        chunk_set_hash: str,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> str: ...

    def truncated_hash(self, parent_hash: str, mode: str, dim: int) -> str: ...

    def lexical_index_hash(
        self,
        chunk_set_hash: str,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> str: ...

    def skip_reason(self, role: str, slug: str, mode: str | None) -> str | None:
        """Why a component can't run here (missing key, unsupported mode), else None."""
        ...

    def captions_skip_reason(self, captions: CaptionSpec) -> str | None: ...

    def captions_incomplete_reason(
        self, engine: Engine, dataset_id: int, enrichment_hash: str
    ) -> str | None: ...


class PlanHasher:
    """Pure recipes (no model construction); used when no resolver is supplied."""

    def chunk_set_hash(self, dataset: str, dataset_version: str, chunker: ChunkerSpec) -> str:
        return config_hash(
            "chunk_set", HASH_VERSION, {"chunker": chunker.name, "params": chunker.params},
            {"dataset": f"{dataset}@{dataset_version}"},
        )  # fmt: skip

    def enrichment_hash(self, captions: CaptionSpec) -> str:
        return config_hash(
            "enrichment", HASH_VERSION,
            {"kind": captions.kind, "prompt_version": captions.prompt_version,
             "params": captions.params},
        )  # fmt: skip

    def embedding_set_hash(
        self,
        chunk_set_hash: str,
        embedder: EmbedderSpec,
        mode: str,
        enrichment_hash: str | None,
    ) -> str:
        upstream = {"chunk_set": chunk_set_hash}
        if mode in CAPTION_MODES and enrichment_hash:
            upstream["enrichment"] = enrichment_hash
        return config_hash(
            "embedding_set", HASH_VERSION,
            {"model": embedder.model, "params": embedder.params, "mode": mode,
             "dim": embedder.native_dim},
            upstream,
        )  # fmt: skip

    def truncated_hash(self, parent_hash: str, mode: str, dim: int) -> str:
        return config_hash(
            "embedding_set", HASH_VERSION,
            {"derivation": "truncated", "dim": dim, "input_mode": mode},
            {"parent": parent_hash},
        )  # fmt: skip

    def lexical_index_hash(
        self,
        chunk_set_hash: str,
        mode: str,
        params: Mapping[str, Any],
        enrichment_hash: str | None,
    ) -> str:
        upstream = {"chunk_set": chunk_set_hash}
        if mode in CAPTION_MODES and enrichment_hash:
            upstream["enrichment"] = enrichment_hash
        return config_hash(
            "lexical_index", HASH_VERSION, {"mode": mode, "params": params}, upstream
        )

    def skip_reason(self, role: str, slug: str, mode: str | None) -> str | None:
        from mmrag.run.skips import missing_key_reason

        return missing_key_reason(slug)

    def captions_skip_reason(self, captions: CaptionSpec) -> str | None:
        from mmrag.run.skips import missing_key_reason

        return missing_key_reason(captions.kind)

    def captions_incomplete_reason(
        self, engine: Engine, dataset_id: int, enrichment_hash: str
    ) -> str | None:
        """Why configs using these captions can't run yet (None = nothing to report)."""
        return None


# --------------------------------------------------------------------------- RunSpec


@dataclass(frozen=True)
class RunSpec:
    index: int
    dataset: str
    chunker: ChunkerSpec
    retriever: str  # bm25 | dense | hybrid
    mode: str  # input mode of the searched index (hybrid: of the dense side)
    embedder: EmbedderSpec | None  # dense / hybrid
    dim: int | None  # dense / hybrid; None = native
    truncated: bool  # dim < native_dim -> child embedding set
    reranker: RerankerSpec
    reranker_mode: str | None  # None for `none`
    candidate_k: int
    final_ks: tuple[int, ...]
    latency: LatencySpec
    captions: CaptionSpec | None
    chunk_set_hash: str
    enrichment_hash: str | None
    parent_embedding_hash: str | None  # native set (== embedding_hash unless truncated)
    embedding_hash: str | None  # the set that is searched (dense / hybrid)
    lexical_hash: str | None  # bm25 / hybrid
    pipeline_hash: str
    run_hash: str
    skip_reason: str | None = None
    lexical_params: Mapping[str, Any] = field(default_factory=dict)
    queries: QuerySampling | None = None
    query_set: str | None = None  # None = the dataset's benchmark query set
    lexical_mode: str | None = None  # hybrid: input mode of the BM25 side
    fusion: Mapping[str, Any] = field(default_factory=dict)  # hybrid: k, depth, weights

    @property
    def lexical_input_mode(self) -> str:
        """Input mode of the lexical index (bm25: `mode`; hybrid: `lexical_mode`)."""
        return self.lexical_mode or self.mode

    @property
    def label(self) -> str:
        dataset = self.dataset if self.query_set is None else f"{self.dataset}/{self.query_set}"
        parts = [dataset, self.chunker.name]
        dense = (
            f"{self.embedder.model}/{self.mode}/d{self.dim or 'native'}" if self.embedder else ""
        )
        if self.retriever == "hybrid":
            tag = _fusion_tag(self.fusion, self.candidate_k)
            parts.append(f"hybrid{tag}({dense} + bm25/{self.lexical_input_mode})")
        elif self.retriever == "dense" and self.embedder is not None:
            parts.append(dense)
        else:
            parts.append(f"bm25/{self.mode}")
        parts.append(
            self.reranker.name
            if self.reranker_mode is None
            else f"{self.reranker.name}/{self.reranker_mode}"
        )
        return " | ".join(parts)

    @property
    def axes(self) -> dict[str, Any]:
        axes: dict[str, Any] = {
            "dataset": self.dataset,
            "chunker": self.chunker.name,
            "retriever": self.retriever,
            "embedder": self.embedder.model if self.embedder else None,
            "mode": self.mode,
            "dim": self.dim,
            "reranker": self.reranker.name,
            "reranker_mode": self.reranker_mode,
            "truncated": self.truncated,
        }
        if self.query_set is not None:  # benchmark-set runs keep their original axes
            axes["query_set"] = self.query_set
        if self.retriever == "hybrid":  # bm25/dense runs keep their original axes
            axes["bm25_mode"] = self.lexical_input_mode
        return axes


def _fusion_tag(fusion: Mapping[str, Any], candidate_k: int) -> str:
    """`[k=30,depth=100]` for non-default fusion parameters ('' for plain RRF)."""
    tags: list[str] = []
    if fusion.get("k", DEFAULT_RRF_K) != DEFAULT_RRF_K:
        tags.append(f"k={fusion['k']}")
    if fusion.get("depth", candidate_k) != candidate_k:
        tags.append(f"depth={fusion['depth']}")
    weights = fusion.get("weights") or {}
    if any(float(w) != 1.0 for w in weights.values()):
        tags.append("w=" + "/".join(f"{weights[s]:g}" for s in ("dense", "bm25")))
    return f"[{','.join(tags)}]" if tags else ""


def is_excluded(axes: Mapping[str, Any], rules: Iterable[Mapping[str, tuple[str, ...]]]) -> bool:
    """A rule matches when every axis it lists matches (list values are any-of)."""
    for rule in rules:
        if all(_axis_matches(axes.get(axis), values) for axis, values in rule.items()):
            return True
    return False


def _axis_matches(actual: Any, values: tuple[str, ...]) -> bool:
    """Any-of match; a value starting with `!` matches everything except that value."""
    if actual is None:
        return False
    text = str(actual).lower() if isinstance(actual, bool) else str(actual)
    negated = [v[1:] for v in values if v.startswith("!")]
    plain = [v for v in values if not v.startswith("!")]
    return (not plain or text in plain) and text not in negated


def run_hash_for(
    pipeline_hash: str,
    index_hash: str,
    dataset_version: str,
    latency: LatencySpec,
    queries: QuerySampling | None = None,
    query_set: str | None = None,
) -> str:
    protocol: dict[str, Any] = {
        "warmup": latency.warmup, "repetitions": latency.repetitions,
        "concurrency": latency.concurrency,
    }  # fmt: skip
    if queries is not None:  # unsampled runs keep their pre-sampling hashes
        protocol["queries"] = queries.to_metadata()
    if query_set is not None:  # benchmark-set runs keep their hashes
        protocol["query_set"] = query_set
    return config_hash(
        "run", HASH_VERSION, protocol,
        {"pipeline": pipeline_hash, "index": index_hash, "dataset": dataset_version},
    )  # fmt: skip


def pipeline_hash_for(
    retriever: str,
    reranker: RerankerSpec,
    reranker_mode: str | None,
    candidate_k: int,
    retriever_params: Mapping[str, Any] | None = None,
) -> str:
    params: dict[str, Any] = {
        "retriever": retriever, "first_k": candidate_k,
        "reranker": reranker.name, "reranker_params": reranker.params,
        "reranker_mode": reranker_mode, "candidate_k": candidate_k,
    }  # fmt: skip
    if retriever_params is not None:  # bm25/dense pipelines keep their hashes
        params["retriever_params"] = retriever_params
    return config_hash("pipeline", HASH_VERSION, params)


def hybrid_index_hash(embedding_hash: str, lexical_hash: str, fusion: Mapping[str, Any]) -> str:
    """Index identity of a hybrid run: both artifacts plus the fusion parameters."""
    return config_hash(
        "hybrid_index", HASH_VERSION, {"fusion": "rrf", **fusion},
        {"embedding_set": embedding_hash, "lexical_index": lexical_hash},
    )  # fmt: skip


def resolve_fusion(fusion: Mapping[str, Any], candidate_k: int) -> dict[str, Any]:
    """Fusion parameters with the default depth (`candidate_k`) filled in, as hashed."""
    weights = dict(fusion.get("weights") or {})
    return {
        "k": int(fusion.get("k", DEFAULT_RRF_K)),
        "depth": int(fusion.get("depth") or candidate_k),
        "weights": {
            "dense": float(weights.get("dense", 1.0)),
            "bm25": float(weights.get("bm25", 1.0)),
        },
    }


def expand(
    experiment: Experiment,
    *,
    hasher: Hasher | None = None,
    dataset_versions: Mapping[str, str] | None = None,
) -> list[RunSpec]:
    """Deterministic, hashed list of run configurations (excluded ones are dropped).

    `bm25` ignores embedders and dims; `none` has no reranker input mode. Skippable
    configs (missing API key, unsupported input mode) are kept with `skip_reason` set.
    Dataset versions default to a placeholder when the dataset isn't ingested yet.
    """
    h: Hasher = hasher or PlanHasher()
    versions = dataset_versions or {}
    exp = experiment
    enrichment = h.enrichment_hash(exp.captions) if exp.captions else None
    caption_skip = h.captions_skip_reason(exp.captions) if exp.captions else None
    specs: dict[str, RunSpec] = {}

    for dataset, chunker in itertools.product(exp.datasets, exp.chunkers):
        version = versions.get(dataset, UNINGESTED)
        cs_hash = h.chunk_set_hash(dataset, version, chunker)
        for retriever in exp.retrievers:
            for embedder, mode, dim, lex_mode in _index_axes(exp, retriever.name, retriever.modes):
                for reranker in exp.rerankers:
                    rr_modes: Sequence[str | None] = (
                        [None] if reranker.name == NO_RERANKER else reranker.input_modes
                    )
                    for rr_mode in rr_modes:
                        axes = {
                            "dataset": dataset,
                            "chunker": chunker.name,
                            "retriever": retriever.name,
                            "embedder": embedder.model if embedder else None,
                            "mode": mode,
                            "dim": dim,
                            "reranker": reranker.name,
                            "reranker_mode": rr_mode,
                            "truncated": _is_truncated(embedder, dim),
                        }
                        if lex_mode is not None:
                            axes["bm25_mode"] = lex_mode
                        if is_excluded(axes, exp.exclude):
                            continue
                        spec = _build_spec(
                            exp, h, len(specs), dataset, version, chunker, cs_hash, enrichment,
                            caption_skip, retriever.name, retriever.params, mode, embedder, dim,
                            reranker, rr_mode, lex_mode, retriever.fusion,
                        )  # fmt: skip
                        specs.setdefault(spec.run_hash, spec)
    return list(specs.values())


def _is_truncated(embedder: EmbedderSpec | None, dim: int | None) -> bool:
    return (
        embedder is not None
        and dim is not None
        and embedder.native_dim is not None
        and dim < embedder.native_dim
    )


def _index_axes(
    exp: Experiment, retriever: str, bm25_modes: tuple[str, ...]
) -> Iterable[tuple[EmbedderSpec | None, str, int | None, str | None]]:
    """(embedder, mode, dim, lexical mode); the last is set for hybrid only."""
    if retriever == "bm25":
        for mode in bm25_modes:
            yield None, mode, None, None
        return
    lexical: Sequence[str | None] = bm25_modes if retriever == "hybrid" else (None,)
    for embedder in exp.embedders:
        for mode in embedder.modes:
            for dim in embedder.dims or (None,):
                for lex_mode in lexical:
                    yield embedder, mode, dim, lex_mode


def _build_spec(
    exp: Experiment,
    h: Hasher,
    index: int,
    dataset: str,
    version: str,
    chunker: ChunkerSpec,
    cs_hash: str,
    enrichment: str | None,
    caption_skip: str | None,
    retriever: str,
    retriever_params: Mapping[str, Any],
    mode: str,
    embedder: EmbedderSpec | None,
    dim: int | None,
    reranker: RerankerSpec,
    rr_mode: str | None,
    lex_mode: str | None = None,
    fusion_params: Mapping[str, Any] | None = None,
) -> RunSpec:
    uses_captions = mode in CAPTION_MODES or rr_mode in CAPTION_MODES or lex_mode in CAPTION_MODES
    enr = enrichment if uses_captions else None
    parent_hash = embedding_hash = lexical_hash = None
    truncated = _is_truncated(embedder, dim)
    fusion: dict[str, Any] = {}
    index_hash = ""
    if retriever in ("dense", "hybrid") and embedder is not None:
        parent_hash = h.embedding_set_hash(cs_hash, embedder, mode, enr)
        embedding_hash = (
            h.truncated_hash(parent_hash, mode, dim) if truncated and dim else parent_hash
        )
        index_hash = embedding_hash
    if retriever == "hybrid":
        assert embedding_hash is not None and lex_mode is not None
        lexical_hash = h.lexical_index_hash(cs_hash, lex_mode, retriever_params, enr)
        fusion = resolve_fusion(fusion_params or {}, exp.candidate_k)
        index_hash = hybrid_index_hash(embedding_hash, lexical_hash, fusion)
    elif embedding_hash is None:
        lexical_hash = h.lexical_index_hash(cs_hash, mode, retriever_params, enr)
        index_hash = lexical_hash
    pipeline = pipeline_hash_for(
        retriever, reranker, rr_mode, exp.candidate_k, fusion if retriever == "hybrid" else None
    )
    sampling = reranker.queries or exp.queries

    skip = None
    if embedder is not None:
        skip = h.skip_reason("embedder", embedder.model, mode)
    if skip is None and rr_mode is not None:
        skip = h.skip_reason("reranker", reranker.name, rr_mode)
    if skip is None and uses_captions:
        skip = caption_skip

    return RunSpec(
        index=index,
        dataset=dataset,
        chunker=chunker,
        retriever=retriever,
        mode=mode,
        embedder=embedder,
        dim=dim,
        truncated=truncated,
        reranker=reranker,
        reranker_mode=rr_mode,
        candidate_k=exp.candidate_k,
        final_ks=exp.final_k,
        latency=exp.latency,
        captions=exp.captions if uses_captions else None,
        chunk_set_hash=cs_hash,
        enrichment_hash=enr,
        parent_embedding_hash=parent_hash,
        embedding_hash=embedding_hash,
        lexical_hash=lexical_hash,
        pipeline_hash=pipeline,
        run_hash=run_hash_for(pipeline, index_hash, version, exp.latency, sampling, exp.query_set),
        skip_reason=skip,
        lexical_params=dict(retriever_params),
        queries=sampling,
        query_set=exp.query_set,
        lexical_mode=lex_mode,
        fusion=fusion,
    )


# --------------------------------------------------------------------------- dry-run plan


@dataclass(frozen=True)
class ArtifactPlan:
    kind: str  # chunk_set | enrichment | embedding_set | lexical_index
    hash: str
    label: str
    dataset: str
    status: str  # complete | missing | <db status>

    @property
    def cached(self) -> bool:
        return self.status == "complete"


@dataclass(frozen=True)
class Plan:
    experiment: str
    specs: tuple[RunSpec, ...]
    n_excluded: int
    artifacts: tuple[ArtifactPlan, ...]
    run_status: Mapping[str, str]  # run_hash -> new | running | complete | ...

    @property
    def runnable(self) -> list[RunSpec]:
        return [sp for sp in self.specs if sp.skip_reason is None]

    @property
    def skipped(self) -> list[RunSpec]:
        return [sp for sp in self.specs if sp.skip_reason is not None]


def count_excluded(experiment: Experiment, n_kept: int) -> int:
    """Configs removed by `exclude` rules (before de-duplication)."""
    return _raw_count(experiment) - n_kept


def _raw_count(exp: Experiment) -> int:
    n = 0
    for _ in itertools.product(exp.datasets, exp.chunkers):
        for retriever in exp.retrievers:
            n_index = sum(1 for _ in _index_axes(exp, retriever.name, retriever.modes))
            n_rr = sum(
                max(len(r.input_modes), 1) if r.name != NO_RERANKER else 1 for r in exp.rerankers
            )
            n += n_index * n_rr
    return n


def _status(engine: Engine, table: Any, hash_: str) -> str:
    with engine.connect() as conn:
        row = conn.execute(select(table.c.status).where(table.c.config_hash == hash_)).first()
    return "missing" if row is None else str(row[0])


def build_plan(
    experiment: Experiment,
    specs: Sequence[RunSpec],
    engine: Engine,
    *,
    dataset_ids: Mapping[str, int] | None = None,
) -> Plan:
    """Look up artifact and run status in the DB (no work is done)."""
    ids = dataset_ids or {}
    seen: dict[tuple[str, str], ArtifactPlan] = {}

    def add(kind: str, hash_: str, label: str, dataset: str, status: str) -> None:
        seen.setdefault((kind, hash_), ArtifactPlan(kind, hash_, label, dataset, status))

    for sp in specs:
        if sp.skip_reason is not None:
            continue
        base = f"{sp.dataset}/{sp.chunker.name}"
        add("chunk_set", sp.chunk_set_hash, base, sp.dataset,
            _status(engine, s.chunk_set, sp.chunk_set_hash))  # fmt: skip
        if sp.enrichment_hash and sp.captions:
            status = _captions_status_by_hash(engine, ids.get(sp.dataset), sp.enrichment_hash)
            add("enrichment", sp.enrichment_hash, f"{sp.dataset}/captions:{sp.captions.kind}",
                sp.dataset, status)  # fmt: skip
        if sp.embedding_hash and sp.embedder:
            label = f"{base}/{sp.embedder.model}/{sp.mode}"
            if sp.parent_embedding_hash and sp.parent_embedding_hash != sp.embedding_hash:
                add("embedding_set", sp.parent_embedding_hash, f"{label}/native", sp.dataset,
                    _status(engine, s.embedding_set, sp.parent_embedding_hash))  # fmt: skip
            add("embedding_set", sp.embedding_hash, f"{label}/d{sp.dim or 'native'}", sp.dataset,
                _status(engine, s.embedding_set, sp.embedding_hash))  # fmt: skip
        if sp.lexical_hash:
            add("lexical_index", sp.lexical_hash, f"{base}/bm25/{sp.lexical_input_mode}",
                sp.dataset,
                _status(engine, s.lexical_index, sp.lexical_hash))  # fmt: skip

    run_status: dict[str, str] = {}
    with engine.connect() as conn:
        for sp in specs:
            row = conn.execute(
                select(s.run.c.status)
                .where(s.run.c.config_hash == sp.run_hash)
                .order_by(s.run.c.id.desc())
            ).first()
            run_status[sp.run_hash] = "new" if row is None else str(row[0])
    return Plan(
        experiment=experiment.name,
        specs=tuple(specs),
        n_excluded=count_excluded(experiment, len(specs)),
        artifacts=tuple(seen.values()),
        run_status=run_status,
    )


def captions_progress(engine: Engine, dataset_id: int, hash_: str) -> tuple[int, int]:
    """(captioned, total) image pages of the dataset for the enrichment config `hash_`."""
    pages = s.page.join(s.document, s.page.c.document_id == s.document.c.id)
    where = (s.document.c.dataset_id == dataset_id, s.page.c.image_blob_hash.is_not(None))
    with engine.connect() as conn:
        total = conn.execute(select(func.count()).select_from(pages).where(*where)).scalar_one()
        missing = conn.execute(
            select(func.count())
            .select_from(pages)
            .where(
                *where,
                ~select(s.enrichment.c.id)
                .where(
                    s.enrichment.c.target_type == "page",
                    s.enrichment.c.target_id == s.page.c.id,
                    s.enrichment.c.config_hash == hash_,
                )
                .exists(),
            )
        ).scalar_one()
    return int(total) - int(missing), int(total)


def _captions_status_by_hash(engine: Engine, dataset_id: int | None, hash_: str) -> str:
    """Captions are cached when every image page of the dataset has an enrichment row."""
    if dataset_id is None:
        return "missing"
    done, total = captions_progress(engine, dataset_id, hash_)
    return "complete" if done == total else "missing"


def apply_caption_skips(
    specs: Sequence[RunSpec], hasher: Hasher, engine: Engine, dataset_ids: Mapping[str, int]
) -> list[RunSpec]:
    """Mark configs whose captions are not complete yet as skipped (never caption from a run)."""
    reasons: dict[tuple[str, str], str | None] = {}
    out: list[RunSpec] = []
    for sp in specs:
        ds = dataset_ids.get(sp.dataset)
        if sp.skip_reason is None and sp.enrichment_hash and ds is not None:
            key = (sp.dataset, sp.enrichment_hash)
            if key not in reasons:
                reasons[key] = hasher.captions_incomplete_reason(engine, ds, sp.enrichment_hash)
            if reasons[key] is not None:
                sp = dataclasses.replace(sp, skip_reason=reasons[key])
        out.append(sp)
    return out


def format_plan(plan: Plan) -> str:
    """Human-readable dry-run report."""
    lines = [f"Experiment {plan.experiment!r}"]
    lines.append(
        f"  {len(plan.specs)} configs: {len(plan.runnable)} runnable, {len(plan.skipped)} skipped"
        f" ({plan.n_excluded} more removed by exclude rules)"
    )
    by_status: dict[str, int] = {}
    for sp in plan.runnable:
        st = plan.run_status[sp.run_hash]
        by_status[st] = by_status.get(st, 0) + 1
    if by_status:
        lines.append("  runs: " + ", ".join(f"{n} {st}" for st, n in sorted(by_status.items())))
    cached = [a for a in plan.artifacts if a.cached]
    todo = [a for a in plan.artifacts if not a.cached]
    lines.append(f"  artifacts: {len(cached)} cached, {len(todo)} to build")
    for a in plan.artifacts:
        mark = (
            "cached" if a.cached else ("build" if a.status == "missing" else f"resume({a.status})")
        )
        lines.append(f"    [{mark:>6}] {a.kind:<13} {a.label}  {a.hash[:10]}")
    if plan.skipped:
        lines.append("  skipped configs:")
        for sp in plan.skipped:
            lines.append(f"    - {sp.label}: {sp.skip_reason}")
    return "\n".join(lines)
