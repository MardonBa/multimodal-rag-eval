"""Resolve a dataset source (`hf://org/name[@rev]` or a local directory) to local files.

Only Parquet / TSV data files, the README card and `mapping.yaml` are ever fetched. Dataset
loading scripts (`*.py`) are never downloaded, imported or executed, and `trust_remote_code`
is not used anywhere.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download

from mmrag.datasets.model import DatasetLoadError
from mmrag.fixtures import tiny_mm_path

HF_PREFIX = "hf://"
_REV_RE = re.compile(r"^(?P<repo>[^@]+)(?:@(?P<rev>.+))?$")
DATA_SUFFIXES = (".parquet", ".tsv")
SIDE_FILES = ("README.md", "mapping.yaml")
SKIP_DIRS = ("pdfs",)


@dataclass(frozen=True)
class ResolvedSource:
    root: Path
    version: str  # resolved Hub commit SHA, or a content hash for local directories
    name: str
    source_url: str | None
    repo: str | None = None


def is_hf(source: str) -> bool:
    return source.startswith(HF_PREFIX)


def parse_hf(source: str, revision: str | None = None) -> tuple[str, str | None]:
    m = _REV_RE.match(source.removeprefix(HF_PREFIX).strip("/"))
    if not m or "/" not in m["repo"]:
        raise DatasetLoadError(f"expected hf://<org>/<name>[@revision], got {source!r}")
    return m["repo"], revision or m["rev"]


def wanted_file(path: str) -> bool:
    """True for the files ingest may read; excludes loading scripts and the source PDFs."""
    parts = path.split("/")
    if parts[0] in SKIP_DIRS:
        return False
    return path in SIDE_FILES or path.endswith(DATA_SUFFIXES)


def hub_sha(repo: str, revision: str | None = None) -> str:
    """Resolve a Hub revision to its commit SHA without downloading any data files."""
    sha = HfApi().dataset_info(repo, revision=revision).sha
    if sha is None:
        raise DatasetLoadError(f"could not resolve a commit for {repo!r}")
    return sha


def default_slug(source: str) -> str:
    """Slug used when none is given: the Hub repo name or the directory name."""
    if is_hf(source):
        return parse_hf(source)[0].split("/")[-1]
    path = Path(source).expanduser()
    return "tiny_mm" if source == "tiny_mm" and not path.is_dir() else path.resolve().name


def resolve_hf(repo: str, revision: str | None = None) -> ResolvedSource:
    sha = hub_sha(repo, revision)
    root: Path | None = None
    for filename in sorted(HfApi().list_repo_files(repo, repo_type="dataset", revision=sha)):
        if not wanted_file(filename):
            continue
        path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=sha))
        root = path.parents[len(Path(filename).parts) - 1]
    if root is None:
        raise DatasetLoadError(f"{repo}@{sha} has no Parquet files")
    return ResolvedSource(
        root=root,
        version=sha,
        name=repo.split("/")[-1],
        source_url=f"https://huggingface.co/datasets/{repo}",
        repo=repo,
    )


def content_hash(root: Path, extra: Mapping[str, Any] | None = None) -> str:
    """Hash of the data files (names + bytes) and optional extra config, for local sources."""
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if not wanted_file(rel):
            continue
        h.update(rel.encode())
        with open(path, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
    if extra:
        h.update(repr(sorted(extra.items())).encode())
    return h.hexdigest()[:40]


def resolve_local(path: Path, extra: Mapping[str, Any] | None = None) -> ResolvedSource:
    return ResolvedSource(
        root=path,
        version=content_hash(path, extra),
        name=path.name,
        source_url=None,
    )


def resolve_source(
    source: str, revision: str | None = None, extra: Mapping[str, Any] | None = None
) -> ResolvedSource:
    if is_hf(source):
        repo, rev = parse_hf(source, revision)
        return resolve_hf(repo, rev)
    path = Path(source).expanduser()
    if not path.is_dir() and source == "tiny_mm":
        path = tiny_mm_path()
    if not path.is_dir():
        raise DatasetLoadError(f"source {source!r} is not a directory or an hf:// URL")
    return resolve_local(path.resolve(), extra)


def read_front_matter(readme: Path) -> dict[str, Any]:
    if not readme.is_file():
        return {}
    text = readme.read_text()
    if not text.startswith("---"):
        return {}
    front = yaml.safe_load(text.split("---", 2)[1])
    return front if isinstance(front, dict) else {}


def card_license(front: Mapping[str, Any]) -> str | None:
    value = front.get("license")
    if isinstance(value, list):
        value = value[0] if value else None
    return str(value) if value else None
