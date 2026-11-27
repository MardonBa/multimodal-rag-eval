"""`mmrag embed` / `mmrag index` CLI wiring against the throwaway test DB."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select
from typer.testing import CliRunner

from mmrag.cli.main import app
from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from tests.integration.test_embed_fixtures import TinyMM, make_tiny_mm_chunk_set

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture()
def cli_env(
    monkeypatch: pytest.MonkeyPatch, migrated_db_url: str, engine: Engine, tmp_path: Path
) -> TinyMM:
    monkeypatch.setenv("MMRAG_DATABASE_URL", migrated_db_url)
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path))
    return make_tiny_mm_chunk_set(engine, BlobStore(tmp_path / "blobs"))


def _invoke(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_embed_build_derive_list(cli_env: TinyMM, engine: Engine) -> None:
    out = _invoke(
        "embed", "build", "--chunk-set", str(cli_env.chunk_set_id), "--model", "fake",
        "--mode", "image", "--dim", "16", "--dim", "8",
    )  # fmt: skip
    ids = [int(line.split()[1]) for line in out.splitlines() if line.startswith("embedding_set")]
    assert len(ids) == 3
    with engine.connect() as conn:
        dims = dict(
            conn.execute(
                select(s.embedding_set.c.id, s.embedding_set.c.dim).where(
                    s.embedding_set.c.chunk_set_id == cli_env.chunk_set_id
                )
            ).all()
        )
    assert sorted(dims.values()) == [8, 16, 64]
    derived = _invoke("embed", "derive", "--parent", str(ids[0]), "--dim", "32")
    assert "dim 32" in derived
    listing = _invoke("embed", "list")
    assert "truncated" in listing and "fake_embedder" in listing
    again = _invoke(
        "embed", "build", "--chunk-set", str(cli_env.chunk_set_id), "--model", "fake",
        "--mode", "image",
    )  # fmt: skip
    assert f"embedding_set {ids[0]}" in again
    with engine.connect() as conn:
        n_sets = conn.execute(
            select(func.count())
            .select_from(s.embedding_set)
            .where(s.embedding_set.c.chunk_set_id == cli_env.chunk_set_id)
        ).scalar_one()
    assert n_sets == 4  # native + 16 + 8 + 32; the rebuild reused the native set


def test_embed_errors(cli_env: TinyMM, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = runner.invoke(
        app, ["embed", "build", "--chunk-set", "1", "--model", "nope", "--mode", "text"]
    )
    assert bad.exit_code != 0
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    skipped = runner.invoke(
        app,
        ["embed", "build", "--chunk-set", str(cli_env.chunk_set_id), "--model",
         "openai-te3-small", "--mode", "text"],
    )  # fmt: skip
    assert skipped.exit_code == 3 and "OPENAI_API_KEY" in skipped.output
    caption = runner.invoke(
        app,
        ["embed", "build", "--chunk-set", str(cli_env.chunk_set_id), "--model", "fake",
         "--mode", "caption"],
    )  # fmt: skip
    assert caption.exit_code != 0


def test_index_build_and_list(cli_env: TinyMM, tmp_path: Path) -> None:
    out = _invoke("index", "build", "--chunk-set", str(cli_env.chunk_set_id), "--mode", "text")
    assert out.startswith("lexical_index ")
    assert (tmp_path / "indexes").is_dir()
    listing = _invoke("index", "list")
    assert "bm25s" in listing and "indexes/" in listing
    bad = runner.invoke(app, ["index", "build", "--chunk-set", "1", "--mode", "image"])
    assert bad.exit_code != 0
