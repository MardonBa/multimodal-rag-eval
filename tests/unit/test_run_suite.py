from __future__ import annotations

from pathlib import Path

import pytest
import typer

from mmrag.cli.run_cmd import suite_members


def test_plain_experiment_is_not_a_suite(tmp_path: Path) -> None:
    p = tmp_path / "exp.yaml"
    p.write_text("name: x\ndatasets: [tiny_mm]\n")
    assert suite_members(p) is None


def test_suite_members_resolve_relative_to_the_suite_file(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("name: a\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.yaml").write_text("name: b\n")
    suite = tmp_path / "all.yaml"
    suite.write_text("suite: [a.yaml, sub/b.yaml]\n")
    assert suite_members(suite) == [tmp_path / "a.yaml", tmp_path / "sub" / "b.yaml"]


@pytest.mark.parametrize(
    "body",
    ["suite: []\n", "suite: a.yaml\n", "suite: [missing.yaml]\n", "suite: [nested.yaml]\n"],
)
def test_bad_suites_exit_2(tmp_path: Path, body: str) -> None:
    (tmp_path / "nested.yaml").write_text("suite: [x.yaml]\n")
    suite = tmp_path / "all.yaml"
    suite.write_text(body)
    with pytest.raises(typer.Exit) as exc:
        suite_members(suite)
    assert exc.value.exit_code == 2


def test_repo_phase1_suite_members_exist() -> None:
    members = suite_members(Path("experiments/phase1_all.yaml"))
    assert members is not None and len(members) == 6
    assert all(m.is_file() for m in members)
