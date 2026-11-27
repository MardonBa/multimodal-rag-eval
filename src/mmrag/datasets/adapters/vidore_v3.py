"""ViDoRe V3 adapter (DESIGN §3.2). Verified source facts it encodes:

- `page_number_in_doc` is 0-based -> `page_no = value + 1`.
- qrel `score` is inverted: 1 (critically relevant) -> grade 2, 2 (fully relevant) -> grade 1.
- `bounding_boxes` are `{annotator, x1, y1, x2, y2}` in pixels of that page's image; they are
  normalised by the page's own width/height. Zero-area boxes are dropped; a qrel with no box
  left becomes page-level gold. Boxes from several annotators are kept as a union.
- `queries` contains translations and qrels repeat per translated query: only queries in the
  corpus language are kept (or the `query_language` override; `all` keeps everything).
- `markdown` is the dataset's OCR text and becomes the page's canonical text.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Any

from mmrag.datasets.model import ContractStream, DatasetLoadError, Labels
from mmrag.datasets.parquet import image_bytes, image_size, iter_rows, table_files
from mmrag.datasets.source import (
    card_license,
    hub_sha,
    is_hf,
    parse_hf,
    read_front_matter,
    resolve_source,
)
from mmrag.interfaces.types import BBox, ContractTables, CorpusRow, DatasetCard, QrelRow, QueryRow

GRADE_FROM_SCORE = {1: 2, 2: 1}  # inverted scale
TEXT_EXTRACTOR = "vidore_v3.markdown"
WORK_TYPES = {
    "finance_en": "finance",
    "finance_fr": "finance",
    "industrial": "manuals",
    "pharmaceuticals": "regulatory",
    "computer_science": "education",
    "hr": "policy",
    "energy": "regulatory",
    "physics": "education",
}
LANGUAGE_CODES = {
    "english": "en",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
}
ALL_LANGUAGES = "all"


def language_code(name: str | None) -> str | None:
    if name is None:
        return None
    return LANGUAGE_CODES.get(name.strip().lower(), name.strip().lower())


def _tags(prefix: str, values: Any) -> list[str]:
    if values is None:
        return []
    items = [values] if isinstance(values, str) else list(values)
    return [f"{prefix}:{str(v).strip().lower().replace(' ', '_')}" for v in items if v]


class VidoreV3Adapter:
    name = "vidore_v3"
    version = "1"

    def __init__(self, query_language: str | None = None) -> None:
        self._query_language = query_language

    @property
    def params(self) -> Mapping[str, Any]:
        return {"query_language": self._query_language}

    def load(self, source: str, revision: str | None = None) -> ContractTables:
        return self.stream(source, revision).to_tables()

    def version_hint(self, source: str, revision: str | None = None) -> str | None:
        """The dataset version for Hub sources, computed without downloading data files."""
        if not is_hf(source):
            return None
        repo, rev = parse_hf(source, revision)
        return hub_sha(repo, rev)

    def stream(self, source: str, revision: str | None = None) -> ContractStream:
        resolved = resolve_source(source, revision)
        root = resolved.root
        corpus_files = table_files(root, "corpus")
        query_files = table_files(root, "queries")
        qrel_files = table_files(root, "qrels")
        doc_meta: dict[str, dict[str, Any]] = {}
        doc_languages: Counter[str] = Counter()
        license_ = card_license(read_front_matter(root / "README.md"))
        try:
            meta_files = table_files(root, "documents_metadata")
        except DatasetLoadError:
            meta_files = []
        for r in iter_rows(meta_files):
            doc_id = str(r["doc_id"])
            doc_meta[doc_id] = {
                k: r.get(k)
                for k in ("file_name", "url", "doc_type", "doc_language", "doc_year", "license")
            } | {
                "visual_types": list(r.get("visual_types") or []),
                "source_page_count": r.get("page_number"),
            }
            doc_languages[str(r.get("doc_language") or "")] += 1
        corpus_language = doc_languages.most_common(1)[0][0] if doc_languages else None
        sizes: dict[str, tuple[int, int]] = {}

        def corpus(with_images: bool) -> Iterator[CorpusRow]:
            columns = ["corpus_id", "doc_id", "markdown", "page_number_in_doc"]
            for r in iter_rows(corpus_files, columns + (["image"] if with_images else [])):
                yield CorpusRow(
                    corpus_id=str(r["corpus_id"]),
                    text=r.get("markdown"),
                    image=image_bytes(r.get("image")) if with_images else None,
                    doc_id=str(r["doc_id"]),
                    page_no=int(r["page_number_in_doc"]) + 1,
                )

        def labels() -> Labels:
            if not sizes:
                for r in iter_rows(corpus_files, ["corpus_id", "image"]):
                    data = image_bytes(r["image"])
                    if data:
                        sizes[str(r["corpus_id"])] = image_size(data)
            return build_labels(
                query_files, qrel_files, sizes, self._query_language, corpus_language
            )

        card = DatasetCard(
            contract_version=1,
            license=license_,
            work_type=WORK_TYPES.get(resolved.name.removeprefix("vidore_v3_")),
            modalities=("text", "image"),
            description=f"ViDoRe V3 {resolved.name} (page images + OCR markdown)",
        )
        return ContractStream(
            card=card,
            version=resolved.version,
            default_slug=resolved.name,
            corpus_factory=corpus,
            labels_factory=labels,
            source_url=resolved.source_url,
            name=resolved.name,
            document_metadata=doc_meta,
            text_source="ocr",
            text_extractor=TEXT_EXTRACTOR,
            text_extractor_version=resolved.version,
            metadata={
                "corpus_language": corpus_language,
                "grade_mapping": "source score 1 -> grade 2, score 2 -> grade 1",
                "page_no": "source page_number_in_doc + 1",
            },
        )


def build_labels(
    query_files: Any,
    qrel_files: Any,
    sizes: Mapping[str, tuple[int, int]],
    query_language: str | None,
    corpus_language: str | None,
) -> Labels:
    wanted = query_language if query_language is not None else corpus_language
    keep_all = wanted is None or wanted == ALL_LANGUAGES
    wanted_code = None if keep_all else language_code(wanted)
    stats: dict[str, Any] = {"query_language": ALL_LANGUAGES if keep_all else wanted_code}
    queries: list[QueryRow] = []
    kept_ids: set[str] = set()
    dropped_ids: set[str] = set()
    dropped_by_language: Counter[str] = Counter()
    source_queries = 0
    for r in iter_rows(query_files):
        source_queries += 1
        qid = str(r["query_id"])
        code = language_code(r.get("language"))
        if not keep_all and code != wanted_code:
            dropped_ids.add(qid)
            dropped_by_language[code or "unknown"] += 1
            continue
        kept_ids.add(qid)
        tags = (
            _tags("query_type", r.get("query_types"))
            + _tags("query_format", r.get("query_format"))
            + _tags("content_type", r.get("content_type"))
        )
        queries.append(
            QueryRow(
                query_id=qid,
                text=r.get("query"),
                answer=r.get("answer"),
                tags=tuple(dict.fromkeys(tags)),
                language=code,
            )
        )
    stats |= {
        "queries_source_rows": source_queries,
        "queries_kept": len(queries),
        "queries_dropped_by_language": dict(sorted(dropped_by_language.items())),
    }

    qrels: list[QrelRow] = []
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    warnings: list[str] = []
    counts: Counter[str] = Counter()
    for r in iter_rows(qrel_files):
        counts["qrels_source_rows"] += 1
        qid, cid = str(r["query_id"]), str(r["corpus_id"])
        if qid in dropped_ids:
            counts["qrels_dropped_by_language"] += 1
            continue
        score = int(r["score"])
        if score == 0:
            counts["qrels_score_zero_ignored"] += 1
            continue
        if score not in GRADE_FROM_SCORE:
            raise DatasetLoadError(f"qrel {qid}->{cid}: unexpected score {score}")
        raw_boxes = r.get("bounding_boxes") or []
        size = sizes.get(cid)
        boxes: list[BBox] = []
        annotators: set[int] = set()
        for b in raw_boxes:
            counts["boxes_source"] += 1
            if size is None:
                continue
            x0, x1 = sorted((float(b["x1"]), float(b["x2"])))
            y0, y1 = sorted((float(b["y1"]), float(b["y2"])))
            if x1 == x0 or y1 == y0:
                counts["boxes_zero_area_dropped"] += 1
                continue
            box = (x0 / size[0], y0 / size[1], x1 / size[0], y1 / size[1])
            if box not in boxes:
                boxes.append(box)
            if b.get("annotator") is not None:
                annotators.add(int(b["annotator"]))
        if not raw_boxes:
            counts["qrels_without_boxes_in_source"] += 1
        elif not boxes and size is not None:
            counts["qrels_page_level_after_zero_area_drop"] += 1
        if not boxes:
            counts["qrels_page_level"] += 1
        qrels.append(
            QrelRow(
                query_id=qid,
                corpus_id=cid,
                score=GRADE_FROM_SCORE[score],
                bboxes=tuple(boxes) if boxes else None,
            )
        )
        if annotators:
            meta[(qid, cid)] = {"annotators": sorted(annotators)}
    stats |= dict(counts) | {"qrels_kept": len(qrels)}
    if counts["boxes_zero_area_dropped"]:
        warnings.append(f"dropped {counts['boxes_zero_area_dropped']} zero-area boxes")
    return Labels(queries=queries, qrels=qrels, qrel_meta=meta, stats=stats, warnings=warnings)
