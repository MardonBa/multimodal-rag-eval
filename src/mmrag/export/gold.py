"""Gold labels for bundle validation: from the local database or rebuilt from the source revision.

Bundles never contain gold. `gold_from_db` reads the locally ingested dataset. `gold_from_source`
rebuilds it from the dataset's pinned revision with the dataset adapters' own label logic, but
only fetches the queries / qrels (and small metadata) files of that revision, never the corpus
and its page images. Bbox normalization needs the pixel size of each gold page; that comes from
the bundle's `pages.parquet`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, select

from mmrag.datasets.adapters import get_adapter
from mmrag.datasets.adapters.beir import find_tsv, read_tsv
from mmrag.datasets.adapters.vidore_v3 import (
    ALL_LANGUAGES,
    build_labels,
)
from mmrag.datasets.model import DatasetLoadError, Labels
from mmrag.datasets.parquet import iter_rows, table_files
from mmrag.datasets.source import hub_sha, is_hf, parse_hf, wanted_file
from mmrag.db import schema as s
from mmrag.interfaces.types import GoldItem, Locator, QrelRow, QueryRow

HF_URL_PREFIX = "https://huggingface.co/datasets/"
BUILTIN_LOCAL_SOURCES = ("tiny_mm",)


class GoldError(ValueError):
    """Gold labels could not be obtained for a dataset."""


@dataclass(frozen=True)
class Gold:
    items: Mapping[str, Sequence[GoldItem]]  # query external_id -> gold items (qrel order)
    query_ids: frozenset[str]  # every query of the query set the labels belong to


# --------------------------------------------------------------------------- database


def gold_from_db(
    engine: Engine,
    dataset_slug: str,
    dataset_version: str,
    query_set_slug: str,
    query_set_version: str,
) -> Gold:
    with engine.connect() as conn:
        qs_id = conn.execute(
            select(s.query_set.c.id)
            .select_from(s.query_set.join(s.dataset))
            .where(
                s.dataset.c.slug == dataset_slug,
                s.dataset.c.version == dataset_version,
                s.query_set.c.slug == query_set_slug,
                s.query_set.c.version == query_set_version,
            )
        ).scalar_one_or_none()
        if qs_id is None:
            raise GoldError(
                f"dataset {dataset_slug}@{dataset_version} (query set {query_set_slug}) "
                "is not in the local database; ingest it or use --gold source"
            )
        query_ids = frozenset(
            conn.execute(select(s.query.c.external_id).where(s.query.c.query_set_id == qs_id))
            .scalars()
            .all()
        )
        items: dict[str, list[GoldItem]] = defaultdict(list)
        rows = conn.execute(
            select(
                s.gold_evidence,
                s.document.c.external_id.label("document"),
                s.query.c.external_id.label("qext"),
            )
            .select_from(
                s.gold_evidence.join(s.query, s.gold_evidence.c.query_id == s.query.c.id).join(
                    s.document, s.gold_evidence.c.document_id == s.document.c.id
                )
            )
            .where(s.query.c.query_set_id == qs_id)
            .order_by(s.gold_evidence.c.id)
        )
        for r in rows:
            boxes = (
                tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in r.bboxes)
                if r.bboxes
                else None
            )
            locator = Locator(r.document, r.page_no, r.char_start, r.char_end, boxes)
            items[r.qext].append(GoldItem(locator, int(r.grade)))
    return Gold(dict(items), query_ids)


# --------------------------------------------------------------------------- source revision


def _hf_repo(source_uri: str) -> str | None:
    if is_hf(source_uri):
        return parse_hf(source_uri)[0]
    if source_uri.startswith(HF_URL_PREFIX):
        return source_uri.removeprefix(HF_URL_PREFIX).strip("/")
    return None


def _download_label_files(repo: str, revision: str) -> Path:
    """Fetch every data file of `repo@revision` except the corpus tables and the PDFs."""
    from huggingface_hub import HfApi, hf_hub_download

    root: Path | None = None
    for name in sorted(HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)):
        if not wanted_file(name) or Path(name).parts[0].split(".")[0] == "corpus":
            continue
        path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
        root = path.parents[len(Path(name).parts) - 1]
    if root is None:
        raise GoldError(f"{repo}@{revision} has no queries or qrels files")
    return root


def _beir_labels(repo: str, version: str, split: str) -> Labels:
    pinned, _, qrels_rev = version.partition("+")
    root = _download_label_files(repo, pinned)
    qrels_path = find_tsv(root, split)
    if qrels_path is None and qrels_rev:
        qrels_repo = f"{repo}-qrels"
        qrels_root = _download_label_files(qrels_repo, hub_sha(qrels_repo, qrels_rev))
        qrels_path = find_tsv(qrels_root, split)
    if qrels_path is None:
        raise GoldError(f"no qrels file for split {split!r} in {repo}@{version}")
    kept = [(q, c, sc) for q, c, sc in read_tsv(qrels_path) if sc > 0]
    with_qrels = {q for q, _, _ in kept}
    queries = [
        QueryRow(query_id=str(r["_id"]), text=r.get("text"), language="en")
        for r in iter_rows(table_files(root, "queries"))
        if str(r["_id"]) in with_qrels
    ]
    return Labels(queries, [QrelRow(q, c, min(sc, 3)) for q, c, sc in kept])


def _vidore_labels(
    repo: str,
    version: str,
    dataset: Mapping[str, Any],
    query_set: Mapping[str, Any],
    sizes: Mapping[str, tuple[int, int]],
) -> Labels:
    root = _download_label_files(repo, version)
    language = query_set.get("query_language") or dataset.get("corpus_language") or ALL_LANGUAGES
    return build_labels(
        table_files(root, "queries"),
        table_files(root, "qrels"),
        sizes,
        language,
        dataset.get("corpus_language"),
    )


def _labels(
    dataset: Mapping[str, Any],
    query_set: Mapping[str, Any],
    sizes: Mapping[str, tuple[int, int]],
    source: str | None,
) -> Labels:
    slug, version, loader = dataset["slug"], dataset["version"], dataset["loader"]
    uri = source or dataset.get("source_uri") or (slug if slug in BUILTIN_LOCAL_SOURCES else None)
    if uri is None:
        raise GoldError(
            f"dataset {slug} has no source URI (it was ingested from a local path); "
            f"pass --source {slug}=<path>"
        )
    repo = _hf_repo(uri)
    if repo is None:  # local directory (or the bundled fixture): nothing to download
        stream = get_adapter(loader, uri, query_language=query_set.get("query_language")).stream(
            uri, None
        )
        if stream.version != version:
            raise GoldError(
                f"{uri} is at version {stream.version}, but the bundle used {slug}@{version}"
            )
        return stream.labels
    if loader == "vidore_v3":
        return _vidore_labels(repo, version.partition("+")[0], dataset, query_set, sizes)
    if loader == "beir":
        return _beir_labels(repo, version, dataset.get("split") or "test")
    raise GoldError(f"--gold source cannot rebuild {loader!r} datasets from the Hub; use --gold db")


def gold_from_source(
    dataset: Mapping[str, Any],
    query_set: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
    *,
    source: str | None = None,
) -> Gold:
    """Rebuild gold for one manifest dataset entry + query set from its pinned revision.

    `pages` are the bundle's pages.parquet rows of this dataset (corpus_id -> document, page_no,
    size in px).
    """
    sizes = {
        p["corpus_id"]: (int(p["width_px"]), int(p["height_px"]))
        for p in pages
        if p["width_px"] is not None and p["height_px"] is not None
    }
    try:
        labels = _labels(dataset, query_set, sizes, source)
    except DatasetLoadError as exc:
        raise GoldError(f"cannot rebuild gold from {dataset['slug']}: {exc}") from exc
    where = {p["corpus_id"]: (p["document_external_id"], int(p["page_no"])) for p in pages}
    items: dict[str, list[GoldItem]] = defaultdict(list)
    for qr in labels.qrels:
        if qr.score <= 0:
            continue
        if qr.corpus_id not in where:
            raise GoldError(
                f"gold of query {qr.query_id!r} references page {qr.corpus_id!r}, "
                "which is not in the bundle's pages.parquet"
            )
        document, page_no = where[qr.corpus_id]
        boxes = tuple(tuple(float(v) for v in b) for b in qr.bboxes) if qr.bboxes else None
        locator = Locator(document, page_no, qr.char_start, qr.char_end, boxes)  # pyright: ignore[reportArgumentType]
        items[qr.query_id].append(GoldItem(locator, int(qr.score)))
    return Gold(dict(items), frozenset(q.query_id for q in labels.queries))
