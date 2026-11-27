"""Configs of an experiment file that would be skipped (missing key, unsupported mode)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine

from mmrag.core.blobstore import BlobStore
from mmrag.export.report.data import Skipped
from mmrag.run import Experiment, Resolver, execute, expand, load_experiment


def skipped_from_experiment(
    path: str | Path,
    *,
    engine: Engine | None = None,
    blobs: BlobStore | None = None,
    resolver: Resolver | None = None,
) -> list[Skipped]:
    """Skip reasons from a dry run (database + resolver), or from key checks alone without one."""
    exp: Experiment = load_experiment(path)
    if engine is not None and blobs is not None:
        specs = execute(
            exp, engine=engine, blobs=blobs, dry_run=True, resolver=resolver
        ).plan.skipped
    else:
        specs = [sp for sp in expand(exp) if sp.skip_reason is not None]
    return [Skipped(sp.label, sp.skip_reason or "") for sp in specs]
