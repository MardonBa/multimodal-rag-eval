"""`mmrag runs list|show` against a database that holds a fake run."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine
from typer.testing import CliRunner

from mmrag.cli.main import app
from mmrag.core.blobstore import BlobStore
from mmrag.run import execute, parse_experiment
from mmrag.run.fake_resolver import FakeResolver

pytestmark = pytest.mark.integration

runner = CliRunner()


def test_runs_list_and_show(
    engine: Engine,
    migrated_db_url: str,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exp = parse_experiment(
        {
            "name": "cli",
            "datasets": ["tiny_mm"],
            "chunkers": [{"fake_page": {"cli": True}}],
            "retrievers": [{"bm25": {}}],
            "latency": {"warmup": 0, "repetitions": 1},
        }
    )
    out = execute(
        exp,
        engine=engine,
        blobs=BlobStore(tmp_path_factory.getbasetemp() / "run_blobs"),
        resolver=FakeResolver(),
    ).outcomes[0]
    assert out.status == "complete" and out.run_id is not None
    monkeypatch.setenv("MMRAG_DATABASE_URL", migrated_db_url)
    listed = runner.invoke(app, ["runs", "list"])
    assert listed.exit_code == 0
    assert "fake_page" in listed.output and "complete" in listed.output
    shown = runner.invoke(app, ["runs", "show", str(out.run_id)])
    assert shown.exit_code == 0
    assert "total" in shown.output and "model_load" in shown.output
    missing = runner.invoke(app, ["runs", "show", "999999999"])
    assert missing.exit_code == 1
