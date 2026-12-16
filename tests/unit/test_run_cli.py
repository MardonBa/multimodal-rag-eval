import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mmrag.cli.main import app

runner = CliRunner()


def test_run_help_mentions_dry_run() -> None:
    res = runner.invoke(app, ["run", "--help"])
    # CI forces color, and Rich's escape codes can split the option name.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert res.exit_code == 0 and "--dry-run" in plain


def test_run_rejects_a_bad_experiment_with_a_clear_message(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\ndatasets: [d]\nchunkers: [c]\nretrievers: [bm25]\nbogus: 1\n")
    res = runner.invoke(app, ["run", str(bad), "--dry-run"])
    assert res.exit_code == 2
    assert "unknown key" in res.output and "bogus" in res.output


def test_run_without_a_database_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MMRAG_DATABASE_URL", "postgresql+psycopg://x:y@127.0.0.1:1/none")
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path))
    res = runner.invoke(app, ["run", "experiments/tiny_mm_fakes.yaml", "--dry-run"])
    assert res.exit_code == 1
    assert "cannot reach the database" in res.output


def test_runs_commands_are_registered() -> None:
    res = runner.invoke(app, ["runs", "--help"])
    assert res.exit_code == 0 and "list" in res.output and "show" in res.output
