import pytest
from typer.testing import CliRunner

import mmrag
from mmrag.cli.main import app

runner = CliRunner()


def test_version() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert mmrag.__version__ in res.output


def test_help_lists_commands() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "doctor" in res.output and "db" in res.output


def test_doctor_fails_without_database(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MMRAG_DATABASE_URL", "postgresql+psycopg://x:y@127.0.0.1:1/none")
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path))
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 1
    assert "cannot connect" in res.output
