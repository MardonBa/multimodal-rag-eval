"""Render the Markdown results report (IMPLEMENTATION.md M2 "Results report").

Pure: a `ReportInput` goes in, a Markdown string comes out. Charts are Mermaid `xychart-beta`
blocks, which GitHub renders; every chart is accompanied by the same numbers as a table.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mmrag
from mmrag.export.report.data import (
    STAGES,
    MetricIndex,
    ReportInput,
    Row,
    Skipped,
    TimingIndex,
)

NDCG, RECALL, MRR, BUDGET = "ndcg", "evidence_recall", "mrr", "recall_at_budget"
MODALITY_MODES = (("image", "Native image"), ("text", "OCR text"), ("caption", "Caption"))
PENDING = "pending"
NA = "n/a"


@dataclass(frozen=True)
class ReportOptions:
    policy: str = "page"
    k: int = 10
    budget: int = 4000
    focus_embedder: str = "embeddinggemma-2"
    breakdown_top: int = 5
    tag_prefix: str = "query_type:"


def _f(value: float | None, digits: int = 3) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def _cell(row: Row | None, *, ci: bool = True) -> str:
    if row is None:
        return NA
    if ci and row["ci_low"] is not None and row["ci_high"] is not None:
        return f"{_f(row['value'])} [{_f(row['ci_low'])}, {_f(row['ci_high'])}]"
    return _f(row["value"])


def _escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: str = "") -> str:
    aligns = (align or "l" * len(header)).ljust(len(header), "l")
    sep = ["---:" if a == "r" else "---" for a in aligns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
        *("| " + " | ".join(_escape(c) for c in r) + " |" for r in rows),
    ]
    return "\n".join(lines)


def _final_stage(run: Row) -> str:
    return "rerank" if run["reranker"] else "retrieve"


def _index_label(run: Row) -> str:
    dim = f"/d{run['dim']}" if run["dim"] else ""
    if run["retriever"] == "dense":
        return f"dense {run['embedder']}/{run['mode']}{dim}"
    if run["retriever"] == "hybrid":  # `mode` is the dense side's; the BM25 mode is in the axes
        bm25_mode = _axes(run).get("bm25_mode") or "?"
        return f"hybrid {run['embedder']}/{run['mode']}{dim} + bm25/{bm25_mode}"
    return f"{run['retriever']}/{run['mode']}"


def _axes(run: Row) -> dict[str, Any]:
    try:
        meta = json.loads(run.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        return {}
    axes = meta.get("axes") if isinstance(meta, dict) else None
    return axes if isinstance(axes, dict) else {}  # pyright: ignore[reportUnknownVariableType]


def _pipeline(run: Row) -> str:
    rerank = f" + {run['reranker']}" + (
        f" ({run['reranker_mode']})" if run["reranker_mode"] else ""
    )
    return f"{run['chunker']} | {_index_label(run)}" + (rerank if run["reranker"] else "")


def _by_dataset(runs: Sequence[Row]) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = defaultdict(list)
    for r in runs:
        out[r["dataset_slug"]].append(r)
    return dict(sorted(out.items()))


class _Ctx:
    def __init__(self, data: ReportInput, opts: ReportOptions) -> None:
        self.data, self.opts = data, opts
        self.metrics = MetricIndex(data.metrics, opts.policy)
        self.timings = TimingIndex(data.timings)
        self.runs = sorted(data.runs, key=lambda r: r["run_id"])

    def ndcg(self, run: Row, stage: str | None = None, tag: str | None = None) -> Row | None:
        return self.metrics.get(run["run_id"], stage or _final_stage(run), NDCG, self.opts.k, tag)

    def ndcg_value(self, run: Row) -> float:
        row = self.ndcg(run)
        return row["value"] if row else float("-inf")


# --------------------------------------------------------------------------- sections


def _headline(ctx: _Ctx) -> str:
    k = ctx.opts.k
    lines = [
        f"## Headline: nDCG@{k} per dataset and pipeline",
        "",
        f"Relevance policy `{ctx.opts.policy}`; final stage (reranked when a reranker is part "
        f"of the pipeline). nDCG@{k} with a 95% bootstrap CI over queries. Recall@Budget is "
        f"evidence recall within {ctx.opts.budget} tokens (an image chunk costs a fixed "
        "number of tokens). The main table ranks runs that scored the dataset's full query "
        "set; runs on query samples (latency suites) are listed separately below it.",
    ]
    if not ctx.runs:
        return "\n".join([*lines, "", "_No runs._"])
    header = [
        "Pipeline",
        f"nDCG@{k} [95% CI]",
        f"Evidence Recall@{k}",
        "MRR",
        "Recall@Budget",
        "Queries",
        "Run",
    ]
    for dataset, runs in _by_dataset(ctx.runs).items():
        full, sampled = _split_full(ctx, runs)
        lines += ["", f"### {dataset}", "", _table(header, _headline_rows(ctx, full), "lrrrrrr")]
        if sampled:
            sizes = ", ".join(str(n) for n in sorted({_n(ctx, r) for r in sampled}))
            lines += [
                "",
                f"Runs on query samples ({sizes} "
                "queries), ranked only against each other: a sample's score is not comparable "
                "with the full set's.",
                "",
                _table(
                    header,
                    _headline_rows(
                        ctx, sorted(sampled, key=lambda r: (-_n(ctx, r), -ctx.ndcg_value(r)))
                    ),
                    "lrrrrrr",
                ),
            ]
    return "\n".join(lines)


def _n(ctx: _Ctx, run: Row) -> int:
    return int((json_params(ctx.ndcg(run)) or {}).get("n") or 0)


def _split_full(ctx: _Ctx, runs: Sequence[Row]) -> tuple[list[Row], list[Row]]:
    """(runs on the dataset's largest scored query set, best first; runs on smaller samples)."""
    most = max((_n(ctx, r) for r in runs), default=0)
    full = sorted((r for r in runs if _n(ctx, r) == most), key=ctx.ndcg_value, reverse=True)
    return full, [r for r in runs if _n(ctx, r) != most]


def _headline_rows(ctx: _Ctx, runs: Sequence[Row]) -> list[list[Any]]:
    k, rows = ctx.opts.k, []
    for run in runs:
        stage, rid = _final_stage(run), run["run_id"]
        budget = ctx.metrics.budget(rid, stage, ctx.opts.budget)
        rows.append(
            [
                _pipeline(run),
                _cell(ctx.ndcg(run)),
                _cell(ctx.metrics.get(rid, stage, RECALL, k), ci=False),
                _cell(ctx.metrics.get(rid, stage, MRR), ci=False),
                _cell(ctx.metrics.get(rid, stage, BUDGET, budget), ci=False)
                + (f" (B={budget})" if budget not in (None, ctx.opts.budget) else ""),
                _n_queries(ctx.ndcg(run)),
                run["run_id"],
            ]
        )
    return rows


def _modality(ctx: _Ctx) -> str:
    focus = ctx.opts.focus_embedder
    lines = [
        f"## Native image vs OCR text vs caption ({focus})",
        "",
        "Same dataset, chunker and dimension; first-stage dense retrieval without reranking. "
        f"nDCG@{ctx.opts.k} [95% CI]. Caption cells say `{PENDING}` until caption runs exist.",
    ]
    runs = [r for r in ctx.runs if r["embedder"] == focus and not r["reranker"]]
    if not runs:
        return "\n".join([*lines, "", f"_No runs with embedder `{focus}`._"])
    modes = list(MODALITY_MODES)
    if any(r["mode"] == "text+caption" for r in runs):
        modes.append(("text+caption", "Text + caption"))
    groups: dict[tuple[str, str, int | None], dict[str, Row]] = defaultdict(dict)
    for r in runs:
        groups[(r["dataset_slug"], r["chunker"], r["dim"])][r["mode"]] = r
    rows = []
    for (dataset, chunker, dim), by_mode in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1], -(kv[0][2] or 0))
    ):
        cells = []
        for mode, _ in modes:
            run = by_mode.get(mode)
            cells.append(_cell(ctx.ndcg(run)) if run else (PENDING if "caption" in mode else NA))
        rows.append([dataset, chunker, dim or "native", *cells])
    header = ["Dataset", "Chunker", "Dim", *(label for _, label in modes)]
    return "\n".join([*lines, "", _table(header, rows)])


def _chart(
    title: str,
    y_label: str,
    dims: Sequence[int],
    values: Sequence[float | None],
    y_max: float | None,
) -> str:
    if any(v is None for v in values):
        return ""
    ys = [v for v in values if v is not None]
    top = y_max if y_max is not None else max(ys) * 1.15 or 1.0
    safe = title.replace('"', "'")
    return "\n".join(
        [
            "```mermaid",
            "xychart-beta",
            f'    title "{safe}"',
            f"    x-axis [{', '.join(str(d) for d in dims)}]",
            f'    y-axis "{y_label}" 0 --> {top:.3f}',
            f"    line [{', '.join(f'{v:.4f}' for v in ys)}]",
            "```",
        ]
    )


def _mrl(ctx: _Ctx) -> str:
    focus, k = ctx.opts.focus_embedder, ctx.opts.k
    lines = [
        f"## MRL dimension curve ({focus})",
        "",
        f"Quality (nDCG@{k}) against embedding dimension and search latency p50 (includes the "
        "database round trip; exact search, so it grows with the number of chunks). "
        "Truncated dimensions are separate embedding sets.",
    ]
    runs = [
        r
        for r in ctx.runs
        if r["embedder"] == focus and r["retriever"] == "dense" and not r["reranker"] and r["dim"]
    ]
    if not runs:
        return "\n".join([*lines, "", f"_No dense runs with embedder `{focus}`._"])
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in runs:
        groups[(r["dataset_slug"], r["chunker"], r["mode"])].append(r)
    for (dataset, chunker, mode), members in sorted(groups.items()):
        members = sorted(members, key=lambda r: r["dim"])
        rows = []
        for r in sorted(members, key=lambda r: -r["dim"]):
            search = ctx.timings.stage(r["run_id"], "search")
            rows.append(
                [
                    r["dim"],
                    r["derivation"] or "inferred",
                    _cell(ctx.ndcg(r)),
                    _f(search.p50, 2) if search else NA,
                    r["n_chunks"] if r["n_chunks"] is not None else NA,
                ]
            )
        header = ["Dim", "Derivation", f"nDCG@{k} [95% CI]", "Search p50 (ms)", "Chunks"]
        lines += ["", f"### {dataset} / {chunker} / {mode}", "", _table(header, rows, "rlrrr")]
        if len(members) >= 2:
            dims = [r["dim"] for r in members]
            quality = [(row["value"] if (row := ctx.ndcg(r)) else None) for r in members]
            latency = [
                (s.p50 if (s := ctx.timings.stage(r["run_id"], "search")) else None)
                for r in members
            ]
            for chart in (
                _chart(f"nDCG@{k} vs dimension ({dataset})", f"nDCG@{k}", dims, quality, 1.0),
                _chart(f"Search p50 ms vs dimension ({dataset})", "ms", dims, latency, None),
            ):
                if chart:
                    lines += ["", chart]
    return "\n".join(lines)


def _lift(ctx: _Ctx) -> str:
    k = ctx.opts.k
    lines = [
        "## Reranker lift",
        "",
        f"nDCG@{k} and evidence recall@{k} after reranking minus before, within the same run, with "
        "the paired bootstrap 95% CI and the paired randomization-test p-value "
        "(`lift_*` run metrics).",
    ]
    runs = sorted(
        (r for r in ctx.runs if r["reranker"]),
        key=lambda r: (r["dataset_slug"], r["reranker"], r["reranker_mode"] or "", r["run_id"]),
    )
    if not runs:
        return "\n".join([*lines, "", "_No reranked runs._"])
    rows = []
    for r in runs:
        rid = r["run_id"]
        lift = ctx.metrics.get(rid, "rerank", f"lift_{NDCG}", k)
        recall = ctx.metrics.get(rid, "rerank", f"lift_{RECALL}", k)
        p_value = (json_params(lift) or {}).get("p_value") if lift else None
        rows.append(
            [
                r["dataset_slug"],
                f"{r['reranker']}"
                + (f" ({r['reranker_mode']} input)" if r["reranker_mode"] else ""),
                f"{r['chunker']} | {_index_label(r)}",
                _f(_value(ctx.metrics.get(rid, "retrieve", NDCG, k))),
                _f(_value(ctx.metrics.get(rid, "rerank", NDCG, k))),
                _cell(lift) if lift else NA,
                _f(p_value, 4),
                _f(_value(recall)),
                _n_queries(ctx.metrics.get(rid, "rerank", NDCG, k)),
            ]
        )
    header = [
        "Dataset",
        "Reranker",
        "First stage",
        f"nDCG@{k} before",
        f"nDCG@{k} after",
        "Lift [95% CI]",
        "p",
        f"Recall@{k} lift",
        "Queries",
    ]
    return "\n".join([*lines, "", _table(header, rows, "lllrrrrrr")])


def _value(row: Row | None) -> float | None:
    return None if row is None else row["value"]


def _n_queries(row: Row | None) -> str:
    """Queries a run-level metric was computed over (sampled runs have fewer)."""
    n = (json_params(row) or {}).get("n")
    return NA if n is None else str(n)


def json_params(row: Row | None) -> dict[str, Any] | None:
    import json

    return None if row is None else json.loads(row["params_json"])


def _latency(ctx: _Ctx) -> str:
    lines = [
        "## Latency",
        "",
        "Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions "
        "(warm-up excluded). Model load is the cold start, recorded separately. Local and API "
        "runs are listed separately and never ranked against each other; `search` includes the "
        "database round trip.",
    ]
    if not ctx.runs:
        return "\n".join([*lines, "", "_No runs._"])
    hardware = {h["fingerprint_hash"]: h for h in ctx.data.manifest.get("hardware", [])}
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in ctx.runs:
        groups[(r["execution"], r["hardware_fingerprint"])].append(r)
    for (execution, fingerprint), members in sorted(groups.items()):
        hw = hardware.get(fingerprint, {})
        desc = (
            f"{hw.get('cpu', '?')}, {hw.get('device', '?')}"
            + (f" ({hw['accelerator']})" if hw.get("accelerator") else "")
            + f", {hw.get('ram_gb', '?')} GB"
            if hw
            else "unknown hardware"
        )
        lines += ["", f"### {execution.upper()} on {desc} (`{fingerprint[:12]}`)", ""]
        rows = []
        for r in members:
            cells: list[Any] = [
                r["run_id"],
                f"{r['dataset_slug']} | {_pipeline(r)}",
                r["n_chunks"] or NA,
            ]
            for stage in STAGES:
                lat = ctx.timings.stage(r["run_id"], stage)
                cells.append(f"{lat.p50:.2f} / {lat.p95:.2f}" if lat else "-")
            cold = ctx.timings.cold_start_ms(r["run_id"])
            cells.append(_f(cold, 0) if cold is not None else "-")
            cells.append("yes" if r["run_id"] in ctx.timings.network else "no")
            rows.append(cells)
        header = [
            "Run",
            "Pipeline",
            "Chunks",
            *(f"{s} p50 / p95" for s in STAGES),
            "Model load (ms)",
            "Network",
        ]
        lines.append(_table(header, rows, "llr" + "r" * (len(STAGES) + 1) + "l"))
    return "\n".join(lines)


def _breakdown(ctx: _Ctx) -> str:
    prefix, k = ctx.opts.tag_prefix, ctx.opts.k
    lines = [
        "## Breakdown by query type",
        "",
        f"nDCG@{k} by query tag `{prefix}*` for the top {ctx.opts.breakdown_top} pipelines per "
        "dataset of the headline table (n = queries with the tag). Only runs that scored the "
        "dataset's largest query set are ranked, so query samples don't crowd out full runs.",
    ]
    wrote = False
    for dataset, runs in _by_dataset(ctx.runs).items():
        top = _split_full(ctx, runs)[0][: ctx.opts.breakdown_top]
        tags = sorted(
            {
                t
                for r in top
                for t in ctx.metrics.tags(r["run_id"], _final_stage(r))
                if t.startswith(prefix)
            }
        )
        if not tags:
            lines += ["", f"### {dataset}", "", f"_No `{prefix}*` tags on this dataset's queries._"]
            continue
        wrote = True
        rows = []
        for r in top:
            stage = _final_stage(r)
            cells = []
            for tag in tags:
                row = ctx.metrics.get(r["run_id"], stage, NDCG, k, tag)
                n = (json_params(row) or {}).get("n") if row else None
                cells.append(f"{_f(row['value'])} (n={n})" if row else NA)
            rows.append([_pipeline(r), _cell(ctx.ndcg(r), ci=False), *cells])
        header = ["Pipeline", "All", *(t.removeprefix(prefix) for t in tags)]
        lines += ["", f"### {dataset}", "", _table(header, rows, "l" + "r" * (len(tags) + 1))]
    if not wrote and not ctx.runs:
        lines += ["", "_No runs._"]
    return "\n".join(lines)


def _skipped(ctx: _Ctx) -> str:
    lines = ["## Skipped configs", ""]
    items: list[Skipped] = [*ctx.data.skipped, *ctx.data.unfinished]
    if not ctx.data.plan_given:
        lines.append(
            "Configs skipped at planning time (missing API keys, unsupported input modes) are "
            "not stored with the runs; pass the experiment file (`--plan`) to list them."
        )
        lines.append("")
    if not items:
        lines.append(
            "_None recorded._"
            if ctx.data.plan_given or ctx.data.source == "bundle"
            else "_No unfinished runs._"
        )
        return "\n".join(lines)
    return "\n".join([*lines, _table(["Config", "Reason"], [[i.label, i.reason] for i in items])])


def _provenance(ctx: _Ctx) -> str:
    m = ctx.data.manifest
    cv = m.get("code_version", {})
    run_versions = sorted({r["code_version"] for r in ctx.runs})
    lines = [
        "## Provenance",
        "",
        f"- Generated {ctx.data.generated_at} by mmrag {mmrag.__version__} from the "
        f"{ctx.data.source}; {len(ctx.runs)} run(s); relevance policy `{ctx.opts.policy}`.",
        f"- Code version (exporter): `{cv.get('string', 'unknown')}`; runs were produced with: "
        + (", ".join(f"`{v}`" for v in run_versions) or "n/a")
        + ".",
        f"- Bundle format version {m.get('bundle_version', '?')}, dataset contract version "
        f"{m.get('contract_version', '?')}.",
        "",
        "**Datasets (pinned revisions)**",
        "",
        _table(
            ["Dataset", "Revision", "Source", "Loader", "Query language"],
            [
                [
                    d["slug"],
                    f"`{d['version']}`",
                    d.get("source_uri") or "local",
                    f"{d['loader']} {d['loader_version']}",
                    ", ".join(str(q.get("query_language") or "-") for q in d.get("query_sets", [])),
                ]
                for d in m.get("datasets", [])
            ],
        ),
        "",
        "**Models (pinned revisions)**",
        "",
        _table(
            ["Slug", "Role", "Model", "Revision", "Execution"],
            [
                [
                    x["slug"],
                    x["role"],
                    x["model_id"],
                    f"`{x['revision']}`" if x.get("revision") else "unpinned",
                    x["execution"],
                ]
                for x in m.get("models", [])
            ],
        ),
        "",
        "**Hardware**",
        "",
        _table(
            ["Fingerprint", "OS", "CPU", "RAM (GB)", "Device", "Docker"],
            [
                [
                    f"`{h['fingerprint_hash'][:12]}`",
                    h["os"],
                    h["cpu"],
                    h["ram_gb"],
                    h["device"] + (f" ({h['accelerator']})" if h.get("accelerator") else ""),
                    "yes" if h["in_docker"] else "no",
                ]
                for h in m.get("hardware", [])
            ],
        ),
    ]
    return "\n".join(lines)


SECTIONS: tuple[Callable[[_Ctx], str], ...] = (
    _headline,
    _modality,
    _mrl,
    _lift,
    _latency,
    _breakdown,
    _skipped,
    _provenance,
)


def render_report(data: ReportInput, options: ReportOptions | None = None) -> str:
    ctx = _Ctx(data, options or ReportOptions())
    title = f"# Results report: {data.title}"
    return "\n\n".join([title, *(section(ctx) for section in SECTIONS)]) + "\n"
