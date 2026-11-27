"""Code version recorded on every run: git SHA plus a dirty flag (DESIGN.md §10)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import mmrag


@dataclass(frozen=True)
class CodeVersion:
    package_version: str
    git_sha: str | None
    dirty: bool | None

    def __str__(self) -> str:
        if self.git_sha is None:
            return f"{self.package_version}+nogit"
        return f"{self.package_version}+{self.git_sha[:12]}{'.dirty' if self.dirty else ''}"


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def code_version(repo_dir: Path | None = None) -> CodeVersion:
    cwd = repo_dir or Path(__file__).resolve().parent
    sha = _git(["rev-parse", "HEAD"], cwd)
    if not sha:
        return CodeVersion(mmrag.__version__, None, None)
    status = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    return CodeVersion(mmrag.__version__, sha, bool(status))
