"""Experiment YAML -> typed `Experiment` (IMPLEMENTATION.md WS-G).

Schema (all keys except `name` and `datasets` are optional)::

    name: phase1-core
    datasets: [tiny_mm]
    chunkers: [page_image, {fixed_tokens: {size: 512, overlap: 64}}]
    captions: {kind: fake, prompt_version: v1, params: {}}      # needed for caption modes
    embedders:
      - {model: embeddinggemma-2, modes: [image, text], dims: [768, 512], params: {}}
    retrievers: [dense, {bm25: {modes: [text]}}, {hybrid: {k: 60}}]  # default [dense]
    rerankers: [none, {d1-2b: {input_modes: [text, image]}}]   # default [none]
    candidate_k: 20
    final_k: [1, 5, 10, 20]        # metrics at several k; see `plan.py` for the design
    latency: {warmup: 10, repetitions: 3, concurrency: 1}
    queries: {sample: 60, seed: 0}  # optional: evaluate a deterministic sample of the queries
    query_set: hand-v1              # optional: score a named query set (default: the benchmark one)
    exclude:
      - {chunker: fixed_tokens, mode: image}
      - {dataset: scifact, mode: [image, caption]}
      - {reranker: "!none", truncated: true}       # "!x" = anything but x

`dims` lists the native dimension (the largest, or `native_dim`) plus Matryoshka truncations.
Exclude rules may match on: dataset, chunker, retriever, embedder (alias `model`), mode, dim,
truncated (true for a dim below the native one), reranker, reranker_mode, bm25_mode (hybrid
only). A rule matches when every listed axis matches (a list is any-of; a value starting with
`!` negates).

`hybrid` fuses a dense and a BM25 ranking with Reciprocal Rank Fusion (`mmrag.index.hybrid`):
score = sum over the two lists of weight / (k + rank). Parameters (all optional)::

    {hybrid: {k: 60,                 # RRF constant
              depth: 100,            # candidates per side (default and minimum: candidate_k)
              bm25_mode: text,       # or a list, e.g. [text, caption]; default text
              bm25_params: {k1: 1.2},  # BM25 index params, as in `{bm25: {...}}`
              weights: {dense: 1, bm25: 1}}}  # per-side weights (default plain RRF)

Pairing rule: the dense side is every (embedder, mode, dim) of the `embedders` axis, exactly the
configs a `dense` retriever would run, and each is paired with a BM25 index for every
`bm25_mode` over the *same chunk set*. So `hybrid` adds |dense configs| x |bm25 modes| configs.
For exclude rules a hybrid config has `retriever: hybrid`, the dense side's `embedder`, `mode`,
`dim` and `truncated`, plus `bm25_mode`; e.g. `{retriever: hybrid, mode: image}` drops the
pairings with image embeddings, `{retriever: hybrid, truncated: true}` keeps native dims only.
Both sides reuse the same embedding set / lexical index artifacts the plain `dense` and `bm25`
configs use (identical hashes), so nothing is rebuilt. A hybrid run's index identity hashes both
artifact hashes plus the fusion parameters; its pipeline hash adds `retriever: hybrid` and the
fusion parameters. bm25 and dense hashes are unchanged.

A reranker entry may carry its own `queries: {sample: N}` (e.g. `{d1-2b: {input_modes: [image],
queries: {sample: 60}}}`), overriding the experiment-level sampling for the configs it takes part
in; its seed defaults to the experiment-level one (or 0).

`query_set` names a query set by slug inside every listed dataset (a hand-labeled set made in the
annotation UI, say). Without it a run uses the dataset's first ingested (benchmark) query set.
Naming one changes the run hash, so its runs never collide with the benchmark set's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mmrag.interfaces.types import INPUT_MODES

EXCLUDE_AXES: frozenset[str] = frozenset(
    {
        "dataset", "chunker", "retriever", "embedder", "mode", "dim", "truncated", "reranker",
        "reranker_mode", "bm25_mode",
    }
)  # fmt: skip
_AXIS_ALIASES = {"model": "embedder", "rerank_mode": "reranker_mode"}
RETRIEVERS: frozenset[str] = frozenset({"bm25", "dense", "hybrid"})
DENSE_RETRIEVERS: frozenset[str] = frozenset({"dense", "hybrid"})  # need embedders
DEFAULT_RRF_K = 60  # mirrors `mmrag.index.hybrid.DEFAULT_RRF_K` (kept import-light here)
DEFAULT_FINAL_KS = (1, 5, 10, 20)
NO_RERANKER = "none"


class ExperimentError(ValueError):
    """The experiment file is malformed; the message names the offending key."""


@dataclass(frozen=True)
class ChunkerSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaptionSpec:
    kind: str
    prompt_version: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbedderSpec:
    model: str
    modes: tuple[str, ...] = ("text",)
    dims: tuple[int, ...] = ()  # empty = native only
    native_dim: int | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrieverSpec:
    name: str  # bm25 | dense | hybrid
    modes: tuple[str, ...] = ("text",)  # bm25 / hybrid: lexical index input modes
    params: Mapping[str, Any] = field(default_factory=dict)  # bm25 / hybrid: lexical index params
    # hybrid only: {"k": int, "depth": int | None, "weights": {"dense": float, "bm25": float}}
    fusion: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuerySampling:
    sample: int
    seed: int = 0

    def to_metadata(self) -> dict[str, int]:
        return {"sample": self.sample, "seed": self.seed}


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    input_modes: tuple[str, ...] = ("text",)  # empty for `none`
    params: Mapping[str, Any] = field(default_factory=dict)
    queries: QuerySampling | None = None  # overrides the experiment-level sampling


@dataclass(frozen=True)
class LatencySpec:
    warmup: int = 10
    repetitions: int = 3
    concurrency: int = 1


@dataclass(frozen=True)
class Experiment:
    name: str
    datasets: tuple[str, ...]
    chunkers: tuple[ChunkerSpec, ...]
    embedders: tuple[EmbedderSpec, ...]
    retrievers: tuple[RetrieverSpec, ...]
    rerankers: tuple[RerankerSpec, ...]
    candidate_k: int = 20
    final_k: tuple[int, ...] = DEFAULT_FINAL_KS
    latency: LatencySpec = field(default_factory=LatencySpec)
    captions: CaptionSpec | None = None
    queries: QuerySampling | None = None
    query_set: str | None = None
    exclude: tuple[Mapping[str, tuple[str, ...]], ...] = ()


# --------------------------------------------------------------------------- parsing helpers


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ExperimentError(f"{where}: expected a mapping, got {type(value).__name__}")
    return value  # pyright: ignore[reportUnknownVariableType]


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ExperimentError(f"{where}: expected a non-empty list")
    return value  # pyright: ignore[reportUnknownVariableType]


def _check_keys(m: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(m) - allowed)
    if unknown:
        raise ExperimentError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _int(value: Any, where: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ExperimentError(f"{where}: expected an integer >= {minimum}, got {value!r}")
    return value


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ExperimentError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _modes(value: Any, where: str) -> tuple[str, ...]:
    modes = tuple(_str(m, f"{where}[{i}]") for i, m in enumerate(_list(value, where)))
    bad = sorted(set(modes) - INPUT_MODES)
    if bad:
        raise ExperimentError(
            f"{where}: unknown input mode(s) {bad}; allowed: {sorted(INPUT_MODES)}"
        )
    return modes


def _named(entry: Any, where: str) -> tuple[str, Mapping[str, Any]]:
    """`name` or `{name: {params}}` -> (name, params)."""
    if isinstance(entry, str):
        return _str(entry, where), {}
    m = _mapping(entry, where)
    if len(m) != 1:
        raise ExperimentError(f"{where}: expected a single `name: {{params}}` entry, got {list(m)}")
    ((name, params),) = m.items()
    return _str(name, where), _mapping(params or {}, f"{where}.{name}")


def _parse_chunker(entry: Any, where: str) -> ChunkerSpec:
    name, params = _named(entry, where)
    return ChunkerSpec(name, dict(params))


def _parse_embedder(entry: Any, where: str) -> EmbedderSpec:
    m = _mapping(entry, where)
    _check_keys(m, {"model", "modes", "dims", "native_dim", "params"}, where)
    dims = (
        tuple(
            _int(d, f"{where}.dims[{i}]") for i, d in enumerate(_list(m["dims"], f"{where}.dims"))
        )
        if "dims" in m
        else ()
    )
    native = _int(m["native_dim"], f"{where}.native_dim") if "native_dim" in m else None
    if native is None and dims:
        native = max(dims)
    if native is not None and any(d > native for d in dims):
        raise ExperimentError(f"{where}.dims: {sorted(dims)} exceeds native_dim {native}")
    if len(set(dims)) != len(dims):
        raise ExperimentError(f"{where}.dims: duplicate dimensions")
    return EmbedderSpec(
        model=_str(m.get("model"), f"{where}.model"),
        modes=_modes(m["modes"], f"{where}.modes") if "modes" in m else ("text",),
        dims=dims,
        native_dim=native,
        params=dict(_mapping(m.get("params", {}), f"{where}.params")),
    )


def _parse_weights(value: Any, where: str) -> dict[str, float]:
    m = _mapping(value, where)
    _check_keys(m, {"dense", "bm25"}, where)
    out = {"dense": 1.0, "bm25": 1.0}
    for side, w in m.items():
        if isinstance(w, bool) or not isinstance(w, int | float) or w < 0:
            raise ExperimentError(f"{where}.{side}: expected a number >= 0, got {w!r}")
        out[side] = float(w)
    if not any(out.values()):
        raise ExperimentError(f"{where}: at least one weight must be > 0")
    return out


def _parse_hybrid(params: Mapping[str, Any], where: str) -> RetrieverSpec:
    _check_keys(params, {"k", "depth", "bm25_mode", "bm25_params", "weights"}, where)
    raw_modes = params.get("bm25_mode", "text")
    modes = _modes(
        raw_modes if isinstance(raw_modes, list) else [raw_modes],
        f"{where}.bm25_mode",
    )
    if len(set(modes)) != len(modes):
        raise ExperimentError(f"{where}.bm25_mode: duplicate modes")
    fusion: dict[str, Any] = {
        "k": _int(params.get("k", DEFAULT_RRF_K), f"{where}.k", minimum=0),
        "depth": _int(params["depth"], f"{where}.depth") if "depth" in params else None,
        "weights": _parse_weights(params.get("weights", {}), f"{where}.weights"),
    }
    lexical = dict(_mapping(params.get("bm25_params", {}), f"{where}.bm25_params"))
    return RetrieverSpec("hybrid", modes, lexical, fusion)


def _parse_retriever(entry: Any, where: str) -> RetrieverSpec:
    name, params = _named(entry, where)
    if name not in RETRIEVERS:
        raise ExperimentError(f"{where}: unknown retriever {name!r}; allowed: {sorted(RETRIEVERS)}")
    if name == "hybrid":
        return _parse_hybrid(params, f"{where}.hybrid")
    rest = dict(params)
    modes = _modes(rest.pop("modes"), f"{where}.modes") if "modes" in rest else ("text",)
    if name == "dense" and (rest or "modes" in params):
        raise ExperimentError(f"{where}: `dense` takes no parameters (configure `embedders`)")
    return RetrieverSpec(name, modes, rest)


def _parse_sampling(value: Any, where: str, default_seed: int = 0) -> QuerySampling:
    m = _mapping(value, where)
    _check_keys(m, {"sample", "seed"}, where)
    return QuerySampling(
        sample=_int(m.get("sample"), f"{where}.sample"),
        seed=_int(m["seed"], f"{where}.seed", minimum=0) if "seed" in m else default_seed,
    )


def _parse_reranker(entry: Any, where: str, default_seed: int = 0) -> RerankerSpec:
    name, params = _named(entry, where)
    rest = dict(params)
    if name == NO_RERANKER:
        if rest:
            raise ExperimentError(f"{where}: `none` takes no parameters")
        return RerankerSpec(name, (), {})
    input_modes = ("text",)
    if "input_modes" in rest:
        input_modes = _modes(rest.pop("input_modes"), f"{where}.input_modes")
    queries = (
        _parse_sampling(rest.pop("queries"), f"{where}.queries", default_seed)
        if "queries" in rest
        else None
    )
    return RerankerSpec(name, input_modes, rest, queries)


def _parse_captions(value: Any) -> CaptionSpec:
    m = _mapping(value, "captions")
    _check_keys(m, {"kind", "prompt_version", "params"}, "captions")
    return CaptionSpec(
        kind=_str(m.get("kind"), "captions.kind"),
        prompt_version=_str(m.get("prompt_version"), "captions.prompt_version"),
        params=dict(_mapping(m.get("params", {}), "captions.params")),
    )


def _parse_exclude(rules: Any) -> tuple[Mapping[str, tuple[str, ...]], ...]:
    out: list[Mapping[str, tuple[str, ...]]] = []
    for i, rule in enumerate(rules):
        where = f"exclude[{i}]"
        m = _mapping(rule, where)
        if not m:
            raise ExperimentError(f"{where}: empty rule would exclude everything")
        parsed: dict[str, tuple[str, ...]] = {}
        for axis, value in m.items():
            axis = _AXIS_ALIASES.get(str(axis), str(axis))
            if axis not in EXCLUDE_AXES:
                raise ExperimentError(
                    f"{where}: unknown axis {axis!r}; allowed: {sorted(EXCLUDE_AXES)}"
                )
            values = value if isinstance(value, list) else [value]
            if not values:
                raise ExperimentError(f"{where}.{axis}: empty list")
            parsed[axis] = tuple(
                str(v).lower() if isinstance(v, bool) else str(v)
                for v in values  # pyright: ignore[reportUnknownVariableType]
            )
        out.append(parsed)
    return tuple(out)


def parse_experiment(data: Any) -> Experiment:
    m = _mapping(data, "experiment")
    _check_keys(
        m,
        {
            "name", "datasets", "chunkers", "captions", "embedders", "retrievers", "rerankers",
            "candidate_k", "final_k", "latency", "queries", "query_set", "exclude",
        },
        "experiment",
    )  # fmt: skip
    candidate_k = _int(m.get("candidate_k", 20), "candidate_k")
    if "final_k" in m:
        raw = m["final_k"]
        final_k = tuple(
            _int(k, f"final_k[{i}]")
            for i, k in enumerate(raw if isinstance(raw, list) else [raw])  # pyright: ignore[reportUnknownVariableType]
        )
        if not final_k:
            raise ExperimentError("final_k: expected at least one value")
    else:
        final_k = tuple(k for k in DEFAULT_FINAL_KS if k <= candidate_k)
    if max(final_k) > candidate_k:
        raise ExperimentError(f"final_k {list(final_k)} exceeds candidate_k {candidate_k}")

    lat = _mapping(m.get("latency", {}), "latency")
    _check_keys(lat, {"warmup", "repetitions", "concurrency"}, "latency")
    latency = LatencySpec(
        warmup=_int(lat.get("warmup", 10), "latency.warmup", minimum=0),
        repetitions=_int(lat.get("repetitions", 3), "latency.repetitions"),
        concurrency=_int(lat.get("concurrency", 1), "latency.concurrency"),
    )
    sampling = _parse_sampling(m["queries"], "queries") if "queries" in m else None
    retrievers = tuple(
        _parse_retriever(e, f"retrievers[{i}]")
        for i, e in enumerate(_list(m.get("retrievers", ["dense"]), "retrievers"))
    )
    embedders = tuple(
        _parse_embedder(e, f"embedders[{i}]")
        for i, e in enumerate(m.get("embedders", []))  # pyright: ignore[reportUnknownVariableType]
    )
    for i, r in enumerate(retrievers):
        depth = r.fusion.get("depth")
        if depth is not None and depth < candidate_k:  # the fused list must fill candidate_k
            raise ExperimentError(
                f"retrievers[{i}].hybrid.depth: {depth} is below candidate_k {candidate_k}"
            )
    if any(r.name in DENSE_RETRIEVERS for r in retrievers) and not embedders:
        raise ExperimentError("embedders: required when a `dense` or `hybrid` retriever is used")
    experiment = Experiment(
        name=_str(m.get("name"), "name"),
        datasets=tuple(
            _str(d, f"datasets[{i}]") for i, d in enumerate(_list(m.get("datasets"), "datasets"))
        ),
        chunkers=tuple(
            _parse_chunker(e, f"chunkers[{i}]")
            for i, e in enumerate(_list(m.get("chunkers"), "chunkers"))
        ),
        embedders=embedders,
        retrievers=retrievers,
        rerankers=tuple(
            _parse_reranker(e, f"rerankers[{i}]", sampling.seed if sampling else 0)
            for i, e in enumerate(_list(m.get("rerankers", ["none"]), "rerankers"))
        ),
        candidate_k=candidate_k,
        final_k=final_k,
        latency=latency,
        captions=_parse_captions(m["captions"]) if "captions" in m else None,
        queries=sampling,
        query_set=_str(m["query_set"], "query_set") if "query_set" in m else None,
        exclude=_parse_exclude(m.get("exclude", [])),
    )
    _require_captions_if_needed(experiment)
    return experiment


def _require_captions_if_needed(exp: Experiment) -> None:
    modes: set[str] = set()
    for e in exp.embedders:
        modes.update(e.modes)
    for r in exp.retrievers:
        if r.name in ("bm25", "hybrid"):
            modes.update(r.modes)
    for rr in exp.rerankers:
        modes.update(rr.input_modes)
    if exp.captions is None and modes & {"caption", "text+caption"}:
        raise ExperimentError("captions: required because a `caption` input mode is used")


def load_experiment(path: str | Path) -> Experiment:
    """Read and validate an experiment YAML file."""
    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text())
    except OSError as exc:
        raise ExperimentError(f"cannot read {p}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ExperimentError(f"{p}: invalid YAML: {exc}") from exc
    try:
        return parse_experiment(data)
    except ExperimentError as exc:
        raise ExperimentError(f"{p}: {exc}") from exc
