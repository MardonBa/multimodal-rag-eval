"""Write a run bundle (directory or zip) from the database."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from sqlalchemy import Engine

from mmrag.export.collect import (
    BundleTables,
    ExportError,
    collect_tables,
    iter_result_tables,
    select_run_ids,
)
from mmrag.export.schema import MANIFEST, PARQUET_FILES, RESULTS, SCHEMAS


@dataclass(frozen=True)
class ExportReport:
    path: Path
    run_ids: tuple[int, ...]
    n_results: int
    n_metrics: int
    warnings: tuple[str, ...]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_bundle_dir(
    engine: Engine, tables: BundleTables, run_ids: Sequence[int], out: Path
) -> int:
    """Write every Parquet file plus the manifest into `out`; returns the result row count."""
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.named().items():
        pq.write_table(table, out / name)
    n_results = 0
    with pq.ParquetWriter(out / RESULTS, SCHEMAS[RESULTS]) as writer:
        for chunk in iter_result_tables(engine, run_ids):
            writer.write_table(chunk)
            n_results += chunk.num_rows
    manifest = dict(tables.manifest)
    manifest["files"] = {name: sha256_file(out / name) for name in PARQUET_FILES}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return n_results


def export_bundle(
    engine: Engine,
    out: Path,
    *,
    run_ids: Sequence[int] | None = None,
    experiment: str | None = None,
    as_zip: bool = False,
) -> ExportReport:
    """Export runs to a bundle directory `out`, or (`as_zip`) to the archive `<out>.zip`."""
    ids = select_run_ids(engine, run_ids=run_ids, experiment=experiment)
    tables = collect_tables(engine, ids)
    warnings = [
        f"run {rid} has no metrics; run `mmrag score run {rid}` so the bundle can be validated"
        for rid in ids
        if rid not in set(tables.metrics.column("run_id").to_pylist())
    ]
    target = Path(f"{out}.zip") if as_zip else out
    if target.exists():
        raise ExportError(f"{target} already exists")
    if as_zip:
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / "bundle"
            n_results = write_bundle_dir(engine, tables, ids, staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
                for name in (MANIFEST, *PARQUET_FILES):
                    zf.write(staging / name, name)
    else:
        try:
            n_results = write_bundle_dir(engine, tables, ids, out)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
    return ExportReport(target, tuple(ids), n_results, tables.metrics.num_rows, tuple(warnings))
