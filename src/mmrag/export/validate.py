"""`mmrag bundle validate`: structure, hashes, config consistency, and metric recompute.

Recomputed metrics must match bit for bit, except values that differ only by float rounding
(`rescore.REL_TOL`, e.g. sums reduced in another order on another platform), which are counted
and reported.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from sqlalchemy import Engine

from mmrag.export.gold import Gold, GoldError, gold_from_db, gold_from_source
from mmrag.export.reader import Bundle, BundleError, open_bundle
from mmrag.export.rescore import pages_of, recompute_metrics
from mmrag.export.schema import (
    BUNDLE_VERSION,
    CONFIG_KINDS,
    CONFIGS,
    MANIFEST_HASH_KINDS,
    METRICS,
    PAGES,
    PARQUET_FILES,
    QUERIES,
    RESULTS,
    RUNS,
    SCHEMAS,
    TIMINGS,
)
from mmrag.export.writer import sha256_file

GoldSource = Literal["db", "source"]
_HASH = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class Problem:
    check: str
    message: str

    def __str__(self) -> str:
        return f"[{self.check}] {self.message}"


@dataclass
class ValidationReport:
    problems: list[Problem] = field(default_factory=lambda: [])
    checks: list[str] = field(default_factory=lambda: [])
    n_metrics_checked: int = 0
    n_rounding: int = 0
    max_rounding_diff: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.problems

    def add(self, check: str, message: str) -> None:
        self.problems.append(Problem(check, message))

    def format(self) -> str:
        lines = [
            f"checks: {', '.join(self.checks)}",
            f"metric rows recomputed: {self.n_metrics_checked}",
        ]
        if self.n_metrics_checked:
            lines.append(
                "metric values: all bit-identical"
                if not self.n_rounding
                else f"metric values: {self.n_rounding} equal only up to float rounding"
                f" (max |diff| {self.max_rounding_diff:.1e}), the rest bit-identical"
            )
        if self.ok:
            lines.append("bundle is valid")
        else:
            lines.append(f"bundle is INVALID ({len(self.problems)} problem(s)):")
            lines += [f"  - {p}" for p in self.problems]
        return "\n".join(lines)


def validate_bundle(
    path: str | Path,
    *,
    gold: GoldSource = "db",
    engine: Engine | None = None,
    sources: Mapping[str, str] | None = None,
) -> ValidationReport:
    """Validate a bundle directory or zip. `sources` maps dataset slug -> local path / URI."""
    report = ValidationReport()
    try:
        with open_bundle(path) as bundle:
            _validate(bundle, report, gold, engine, sources or {})
    except BundleError as exc:
        report.add("structure", str(exc))
    return report


def _validate(
    bundle: Bundle,
    report: ValidationReport,
    gold: GoldSource,
    engine: Engine | None,
    sources: Mapping[str, str],
) -> None:
    manifest = bundle.manifest()
    report.checks.append("structure")
    usable = _check_files(bundle, manifest, report)
    if not {CONFIGS, RUNS}.issubset(usable):
        return
    report.checks.append("config hashes")
    _check_configs(bundle, manifest, report, usable)
    if not {RESULTS, RUNS, QUERIES, METRICS}.issubset(usable):
        return
    report.checks.append("results")
    _check_results(bundle, report)
    report.checks.append(f"metric recompute (gold: {gold})")
    _check_metrics(bundle, manifest, report, gold, engine, sources, PAGES in usable)


# --------------------------------------------------------------------------- structure


def _check_files(bundle: Bundle, manifest: Mapping[str, Any], report: ValidationReport) -> set[str]:
    """Version, presence, sha256 and Arrow schema of every file; returns the readable ones."""
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        report.add(
            "structure",
            f"unsupported bundle_version {manifest.get('bundle_version')!r} "
            f"(this code reads {BUNDLE_VERSION})",
        )
    for key in ("contract_version", "code_version", "created_at", "datasets", "models", "hardware"):
        if key not in manifest:
            report.add("structure", f"manifest.json lacks {key!r}")
    hashes = manifest.get("files")
    if not isinstance(hashes, dict):
        report.add("structure", "manifest.json lacks the 'files' sha256 table")
        hashes = {}
    usable: set[str] = set()
    for name in PARQUET_FILES:
        if not bundle.has(name):
            report.add("structure", f"{name} is missing")
            continue
        expected = hashes.get(name)
        actual = sha256_file(bundle.root / name)
        if expected is None:
            report.add("file hash", f"{name} has no sha256 in the manifest")
        elif expected != actual:
            report.add(
                "file hash",
                f"{name} was modified: sha256 {actual[:16]}... != manifest {str(expected)[:16]}...",
            )
        try:
            schema = pq.read_schema(bundle.root / name)
        except Exception as exc:
            report.add("schema", f"{name} is not readable Parquet: {exc}")
            continue
        want = [(f.name, f.type) for f in SCHEMAS[name]]
        got = [(f.name, f.type) for f in schema]
        if want != got:
            report.add("schema", f"{name} does not match the bundle v1 schema: {_diff(want, got)}")
            continue
        usable.add(name)
    for name in hashes:
        if name not in PARQUET_FILES:
            report.add("structure", f"manifest lists unknown file {name!r}")
    return usable


def _diff(want: list[tuple[str, Any]], got: list[tuple[str, Any]]) -> str:
    missing = [n for n, _ in want if n not in dict(got)]
    extra = [n for n, _ in got if n not in dict(want)]
    changed = [n for n, t in got if n in dict(want) and dict(want)[n] != t]
    parts = [
        f"{label}: {names}"
        for label, names in (
            ("missing columns", missing),
            ("unexpected columns", extra),
            ("wrong type", changed),
        )
        if names
    ]
    return "; ".join(parts) or "column order differs"


# --------------------------------------------------------------------------- configs


def _check_configs(
    bundle: Bundle, manifest: Mapping[str, Any], report: ValidationReport, usable: set[str]
) -> None:
    configs = bundle.table(CONFIGS).to_pylist()
    runs = bundle.table(RUNS).to_pylist()
    by_kind: dict[str, set[str]] = defaultdict(set)
    for c in configs:
        if not _HASH.match(c["config_hash"] or ""):
            report.add(
                "config hash", f"{c['kind']} {c['label']!r}: malformed hash {c['config_hash']!r}"
            )
        if c["config_hash"] in by_kind[c["kind"]]:
            report.add("config hash", f"duplicate {c['kind']} hash {c['config_hash'][:12]}")
        by_kind[c["kind"]].add(c["config_hash"])
        if c["kind"] not in CONFIG_KINDS:
            report.add("config hash", f"unknown config kind {c['kind']!r}")
    by_kind["run"] = {r["run_hash"] for r in runs}
    ids = Counter(r["run_id"] for r in runs)
    for run_id, n in ids.items():
        if n > 1:
            report.add("runs", f"run_id {run_id} appears {n} times")

    for r in runs:
        who = f"run {r['run_id']}"
        if not _HASH.match(r["run_hash"] or ""):
            report.add("config hash", f"{who}: malformed run hash {r['run_hash']!r}")
        for column, kind in (
            ("chunk_set_hash", "chunk_set"),
            ("enrichment_hash", "enrichment"),
            ("embedding_set_hash", "embedding_set"),
            ("lexical_index_hash", "lexical_index"),
            ("pipeline_hash", "pipeline_config"),
        ):
            value = r[column]
            if value is not None and value not in by_kind[kind]:
                report.add("config hash", f"{who}: {column} {value[:12]} is not in configs.parquet")
        if r["embedding_set_hash"] is None and r["lexical_index_hash"] is None:
            report.add("runs", f"{who} references neither an embedding set nor a lexical index")
    upstream_keys = {
        "chunk_set": "chunk_set",
        "enrichment": "enrichment",
        "parent": "embedding_set",
    }
    for c in configs:
        if c["parent_hash"] is not None and c["parent_hash"] not in by_kind["embedding_set"]:
            report.add("config hash", f"embedding_set {c['config_hash'][:12]}: parent missing")
        for key, value in json.loads(c["upstream_json"] or "{}").items():
            kind = upstream_keys.get(key)
            if kind and value is not None and value not in by_kind[kind]:
                report.add(
                    "config hash",
                    f"{c['kind']} {c['config_hash'][:12]}: upstream {key} {value[:12]} "
                    "is not in configs.parquet",
                )

    listed = manifest.get("config_hashes", {})
    for kind in MANIFEST_HASH_KINDS:
        in_manifest = {e["hash"] for e in listed.get(kind, [])}
        if in_manifest != by_kind[kind]:
            missing = sorted(by_kind[kind] - in_manifest)
            extra = sorted(in_manifest - by_kind[kind])
            report.add(
                "config hash",
                f"manifest {kind} hashes differ from the tables "
                f"(not in manifest: {[h[:12] for h in missing]}, "
                f"only in manifest: {[h[:12] for h in extra]})",
            )
    model_slugs = {m["slug"] for m in manifest.get("models", [])}
    for r in runs:
        for slug in (r["embedder"], r["reranker"]):
            if slug is not None and slug not in model_slugs:
                report.add(
                    "manifest", f"run {r['run_id']}: model {slug!r} is not in manifest models"
                )
    dataset_keys = {(d["slug"], d["version"]) for d in manifest.get("datasets", [])}
    hardware = {h["fingerprint_hash"] for h in manifest.get("hardware", [])}
    for r in runs:
        if (r["dataset_slug"], r["dataset_version"]) not in dataset_keys:
            report.add(
                "manifest", f"run {r['run_id']}: dataset {r['dataset_slug']} is not in the manifest"
            )
        if r["hardware_fingerprint"] not in hardware:
            report.add(
                "manifest",
                f"run {r['run_id']}: hardware {r['hardware_fingerprint'][:12]} "
                "is not in the manifest",
            )
    if TIMINGS in usable:
        for run_id in sorted(set(bundle.table(TIMINGS).column("run_id").to_pylist()) - set(ids)):
            report.add("runs", f"timings reference unknown run {run_id}")


# --------------------------------------------------------------------------- results


def _check_results(bundle: Bundle, report: ValidationReport) -> None:
    runs = {r["run_id"]: r for r in bundle.table(RUNS).to_pylist()}
    queries: dict[tuple[str, str, str, str], dict[str, tuple[str, ...]]] = defaultdict(dict)
    for q in bundle.table(QUERIES).to_pylist():
        key = (q["dataset_slug"], q["dataset_version"], q["query_set_slug"], q["query_set_version"])
        queries[key][q["external_id"]] = tuple(q["tags"])
    results = bundle.table(RESULTS)
    cols = {
        n: results.column(n).to_pylist()
        for n in ("run_id", "query_external_id", "query_tags", "stage", "rank")
    }
    ranks: dict[tuple[int, str, str], list[int]] = defaultdict(list)
    reported: set[str] = set()

    def once(message: str) -> None:
        if message not in reported and len(reported) < 20:
            reported.add(message)
            report.add("results", message)

    for i in range(results.num_rows):
        run = runs.get(cols["run_id"][i])
        if run is None:
            once(f"results reference unknown run {cols['run_id'][i]}")
            continue
        qset = queries.get(
            (
                run["dataset_slug"],
                run["dataset_version"],
                run["query_set_slug"],
                run["query_set_version"],
            ),
            {},
        )
        qid = cols["query_external_id"][i]
        if qid not in qset:
            once(f"run {run['run_id']}: result for query {qid!r} which is not in queries.parquet")
        elif tuple(cols["query_tags"][i]) != qset[qid]:
            once(f"run {run['run_id']}: query {qid!r} tags in results differ from queries.parquet")
        if cols["stage"][i] not in ("retrieve", "rerank"):
            once(f"run {run['run_id']}: unknown stage {cols['stage'][i]!r}")
        ranks[(run["run_id"], cols["stage"][i], qid)].append(cols["rank"][i])
    for (run_id, stage, qid), values in ranks.items():
        if sorted(values) != list(range(1, len(values) + 1)):
            once(
                f"run {run_id}: {stage} ranks of query {qid!r} are not 1..{len(values)} "
                "without gaps or repeats"
            )
    for rid in runs:
        if not any(k[0] == rid for k in ranks):
            once(f"run {rid} has no results")


# --------------------------------------------------------------------------- metrics


def _check_metrics(
    bundle: Bundle,
    manifest: Mapping[str, Any],
    report: ValidationReport,
    gold: GoldSource,
    engine: Engine | None,
    sources: Mapping[str, str],
    has_pages: bool,
) -> None:
    datasets = {(d["slug"], d["version"]): d for d in manifest.get("datasets", [])}
    pages = bundle.table(PAGES).to_pylist() if has_pages else []

    def gold_for(key: Mapping[str, Any]) -> Gold:
        slug, version = key["dataset_slug"], key["dataset_version"]
        if gold == "db":
            if engine is None:
                raise GoldError("--gold db needs a database connection")
            return gold_from_db(
                engine, slug, version, key["query_set_slug"], key["query_set_version"]
            )
        entry = datasets.get((slug, version))
        if entry is None:
            raise GoldError(f"dataset {slug}@{version} is not in the manifest")
        query_set = next((q for q in entry["query_sets"] if q["slug"] == key["query_set_slug"]), {})
        return gold_from_source(
            entry, query_set, pages_of(pages, slug, version), source=sources.get(slug)
        )

    try:
        outcome = recompute_metrics(bundle, gold_for)
    except GoldError as exc:
        report.add("gold", str(exc))
        return
    report.n_metrics_checked = outcome.n_checked
    report.n_rounding = outcome.n_rounding
    report.max_rounding_diff = outcome.max_rounding_diff
    for problem in outcome.problems:
        report.add("metrics", problem)
    shown = outcome.mismatches[:20]
    for m in shown:
        report.add("metrics", str(m))
    if len(outcome.mismatches) > len(shown):
        report.add(
            "metrics", f"... and {len(outcome.mismatches) - len(shown)} more mismatching values"
        )
    if outcome.n_checked == 0 and not outcome.problems:
        report.add("metrics", "metrics.parquet has no rows, so nothing could be recomputed")
