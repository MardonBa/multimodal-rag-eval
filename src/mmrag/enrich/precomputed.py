"""`precomputed`: serve captions from an exported caption set, and export/import caption sets.

A caption set is a Parquet file (or a Hugging Face dataset-style directory with
`data/train-00000-of-00001.parquet` and a `README.md` card) keyed by `corpus_id`. The set's
metadata (config hash, prompt version, original captioner identity, dataset slug/version) rides
in the Parquet schema metadata and in `caption_set.json`, so an import into a fresh database
reproduces identical caption text and the identical `config_hash` with zero captioner calls.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.db import schema as s
from mmrag.enrich.base import CaptionerBase, CaptionError
from mmrag.interfaces.types import CaptionResult, CaptionTarget

META_KEY = b"mmrag.caption_set"
PARQUET_NAME = "train-00000-of-00001.parquet"
COLUMNS = (
    "corpus_id",
    "caption",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "metadata_json",
)


def _data_file(path: Path) -> Path:
    if path.is_dir():
        files = sorted((path / "data").glob("*.parquet")) or sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet file under {path}")
        return files[0]
    return path


def read_caption_set(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(set metadata, rows) from a Parquet file or HF-style directory."""
    table = pq.read_table(_data_file(Path(path)))
    raw = (table.schema.metadata or {}).get(META_KEY)
    if raw is None:
        raise ValueError(f"{path} is not an mmrag caption set (missing {META_KEY.decode()})")
    return json.loads(raw), table.to_pylist()


class PrecomputedCaptioner(CaptionerBase):
    """Looks captions up by `target_id` (the page's corpus_id); never calls a model.

    Its `fixed_config_hash` is the exported set's, so `caption_pages` with this captioner
    finds the rows an `import_captions` wrote.
    """

    kind = "precomputed"
    provider = "precomputed"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta, rows = read_caption_set(self.path)
        self._rows = {r["corpus_id"]: r for r in rows}
        self.fixed_config_hash: str = self.meta["config_hash"]
        self.model = str(self.meta.get("model") or "precomputed")
        self._revision = self.meta.get("revision")
        self.calls = 0

    @property
    def version(self) -> str:  # type: ignore[override]
        return str(self.meta.get("captioner_version", "1"))

    @property
    def name(self) -> str:
        return str(self.meta.get("captioner_name", "caption:precomputed"))

    @property
    def params(self) -> Mapping[str, Any]:
        return dict(self.meta.get("captioner_params") or {})

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        row = self._rows.get(target.target_id)
        if row is None:
            raise CaptionError(f"no precomputed caption for {target.target_id!r}")
        return CaptionResult(
            text=row["caption"],
            latency_ms=row["latency_ms"] or 0.0,
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cost_usd=row["cost_usd"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )


@dataclass(frozen=True)
class ExportReport:
    path: Path
    config_hash: str
    rows: int


@dataclass(frozen=True)
class ImportReport:
    config_hash: str
    imported: int
    skipped_existing: int
    missing_pages: int


_CARD = """---
license: other
task_categories:
  - image-to-text
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/{parquet}
---

# Caption set

Page captions keyed by `corpus_id`, exported by `mmrag caption export`.

- dataset: `{slug}` (version `{version}`)
- prompt: `{prompt_version}`
- captioner: `{kind}` / `{model}` (revision `{revision}`)
- config_hash: `{config_hash}`

Columns: `corpus_id`, `caption`, `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd`,
`metadata_json`. Import with `mmrag caption import`.
"""


def export_captions(
    engine: Engine,
    dataset_id: int,
    config_hash: str,
    out: str | Path,
    *,
    captioner: CaptionerBase | None = None,
    drop_metadata: Sequence[str] = (),
) -> ExportReport:
    """Write the dataset's captions for `config_hash` as a Parquet caption set.

    `drop_metadata`: per-caption metadata keys left out of the export (e.g. `allowance`, the
    captioning account's usage, before publishing). Caption text and `config_hash` are unaffected.

    `out` ending in `.parquet` writes that single file; otherwise it is a directory with the
    Hugging Face dataset layout (`data/train-*.parquet` + `README.md`) and `caption_set.json`.
    """
    with engine.connect() as conn:
        ds = conn.execute(
            text("SELECT slug, version FROM dataset WHERE id = :d"), {"d": dataset_id}
        ).one()
        rows = conn.execute(
            text(
                "SELECT p.external_id, e.text, e.latency_ms, e.input_tokens, e.output_tokens,"
                " e.cost_usd, e.metadata, e.prompt_version, m.provider, m.model_id, m.revision,"
                " m.slug FROM enrichment e JOIN page p ON p.id = e.target_id"
                " JOIN document d ON d.id = p.document_id"
                " LEFT JOIN model m ON m.id = e.model_id"
                " WHERE e.target_type = 'page' AND e.config_hash = :h AND d.dataset_id = :d"
                " ORDER BY d.id, p.page_no, p.id"
            ),
            {"h": config_hash, "d": dataset_id},
        ).all()
    if not rows:
        raise ValueError(f"no captions with config_hash {config_hash[:12]} in dataset {dataset_id}")
    first = rows[0]
    meta: dict[str, Any] = {
        "format": 1,
        "config_hash": config_hash,
        "prompt_version": first.prompt_version,
        "dataset_slug": ds.slug,
        "dataset_version": ds.version,
        "model": first.model_id,
        "revision": first.revision,
        "provider": first.provider,
        "kind": (first.slug or "").split("/")[0] or "precomputed",
    }
    if captioner is not None:
        meta.update(
            captioner_name=captioner.name,
            captioner_version=captioner.version,
            captioner_params=dict(captioner.params),
            kind=captioner.kind,
            model=captioner.model,
            revision=captioner.revision,
        )
    else:
        meta.update(captioner_name=f"caption:{meta['kind']}", captioner_version="1")
    table = pa.table(
        {
            "corpus_id": [r.external_id for r in rows],
            "caption": [r.text for r in rows],
            "latency_ms": pa.array([r.latency_ms for r in rows], pa.float64()),
            "input_tokens": pa.array([r.input_tokens for r in rows], pa.int64()),
            "output_tokens": pa.array([r.output_tokens for r in rows], pa.int64()),
            "cost_usd": pa.array(
                [float(r.cost_usd) if r.cost_usd is not None else None for r in rows], pa.float64()
            ),
            "metadata_json": [
                json.dumps(
                    {k: v for k, v in (r.metadata or {}).items() if k not in drop_metadata},
                    sort_keys=True,
                )
                for r in rows
            ],
        }
    ).replace_schema_metadata({META_KEY: json.dumps(meta, sort_keys=True).encode()})
    out = Path(out)
    if out.suffix == ".parquet":
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
        target = out
    else:
        (out / "data").mkdir(parents=True, exist_ok=True)
        target = out / "data" / PARQUET_NAME
        pq.write_table(table, target)
        (out / "caption_set.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (out / "README.md").write_text(
            _CARD.format(
                parquet=PARQUET_NAME,
                slug=ds.slug,
                version=ds.version,
                prompt_version=meta["prompt_version"],
                kind=meta["kind"],
                model=meta["model"],
                revision=meta["revision"],
                config_hash=config_hash,
            )
        )
    return ExportReport(out, config_hash, len(rows))


def import_captions(engine: Engine, dataset_id: int, path: str | Path) -> ImportReport:
    """Insert a caption set's rows (matched to pages by `corpus_id`) under its own config hash.

    Idempotent: rows already present for (page, config_hash) are left untouched. No captioner
    is invoked.
    """
    meta, rows = read_caption_set(path)
    config_hash = meta["config_hash"]
    imported = skipped = missing = 0
    with engine.begin() as conn:
        pages = {
            str(r[0]): int(r[1])
            for r in conn.execute(
                text(
                    "SELECT p.external_id, p.id FROM page p JOIN document d"
                    " ON d.id = p.document_id WHERE d.dataset_id = :d"
                ),
                {"d": dataset_id},
            )
        }
        model_id = _import_model(conn, meta)
        for row in rows:
            page_id = pages.get(row["corpus_id"])
            if page_id is None:
                missing += 1
                continue
            result = conn.execute(
                pg_insert(s.enrichment)
                .values(
                    target_type="page",
                    target_id=page_id,
                    kind="caption",
                    model_id=model_id,
                    prompt_version=meta.get("prompt_version"),
                    config_hash=config_hash,
                    text=row["caption"],
                    latency_ms=row["latency_ms"],
                    input_tokens=row["input_tokens"],
                    output_tokens=row["output_tokens"],
                    cost_usd=row["cost_usd"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
                .on_conflict_do_nothing(index_elements=["target_type", "target_id", "config_hash"])
                .returning(s.enrichment.c.id)
            )
            if result.first() is not None:
                imported += 1
            else:
                skipped += 1
    return ImportReport(config_hash, imported, skipped, missing)


def _import_model(conn: Any, meta: Mapping[str, Any]) -> int | None:
    if not meta.get("model"):
        return None
    slug = f"{meta.get('kind') or 'precomputed'}/{meta['model']}" + (
        f"@{meta['revision']}" if meta.get("revision") else ""
    )
    conn.execute(
        pg_insert(s.model)
        .values(
            slug=slug,
            role="captioner",
            provider=meta.get("provider") or "precomputed",
            model_id=meta["model"],
            revision=meta.get("revision"),
            execution="local" if str(meta.get("kind", "")).startswith("local") else "api",
            modalities=["image", "text"],
        )
        .on_conflict_do_nothing(index_elements=["slug"])
    )
    return int(conn.execute(text("SELECT id FROM model WHERE slug = :s"), {"s": slug}).scalar_one())
