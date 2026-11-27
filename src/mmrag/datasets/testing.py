"""Builders for tiny synthetic datasets in each supported on-disk layout (used by tests)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

PNG_SIZES = {"portrait": (200, 400), "landscape": (400, 200)}


def png(width: int, height: int, shade: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (shade, shade, shade)).save(buf, format="PNG")
    return buf.getvalue()


def _write(path: Path, rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def write_card(root: Path, *, license_: str | None = "CC-BY-4.0", extra: str = "") -> None:
    lic = f'  license: "{license_}"\n' if license_ else ""
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(
        "---\nmmrag:\n  contract_version: 1\n" + lic + '  work_type: "test"\n'
        '  modalities: ["text", "image"]\n' + extra + "---\n\n# synthetic\n"
    )


def write_vidore_repo(root: Path, *, license_: str = "cc-by-4.0") -> Path:
    """Two documents (4 pages, one landscape), English + French queries, repeated qrels."""
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    sizes = [
        (10, "doc_a", 0, PNG_SIZES["portrait"]),
        (11, "doc_a", 1, PNG_SIZES["landscape"]),
        (12, "doc_b", 0, PNG_SIZES["portrait"]),
        (13, "doc_b", 1, PNG_SIZES["portrait"]),
    ]
    corpus = [
        {
            "corpus_id": cid,
            "image": {"bytes": png(*size, shade=cid), "path": None},
            "doc_id": doc,
            "markdown": f"page {cid} text",
            "page_number_in_doc": page0,
        }
        for cid, doc, page0, size in sizes
    ]
    schema = pa.schema(
        [
            ("corpus_id", pa.int64()),
            ("image", image),
            ("doc_id", pa.string()),
            ("markdown", pa.string()),
            ("page_number_in_doc", pa.int64()),
        ]
    )
    _write(root / "corpus" / "test-00000-of-00002.parquet", corpus[:2], schema)
    _write(root / "corpus" / "test-00001-of-00002.parquet", corpus[2:], schema)
    queries = [
        {
            "query_id": qid,
            "query": text,
            "language": lang,
            "query_types": ["numerical"],
            "query_format": "question",
            "content_type": ["Table", "Text"],
            "answer": "ans",
        }
        for qid, text, lang in [
            (0, "english question zero", "english"),
            (1, "english question one", "english"),
            (100, "question francaise zero", "french"),
            (101, "question francaise un", "french"),
        ]
    ]
    _write(root / "queries" / "test-00000-of-00001.parquet", queries)

    def box(a: int, x1: int, y1: int, x2: int, y2: int) -> dict[str, int]:
        return {"annotator": a, "x1": x1, "y1": y1, "x2": x2, "y2": y2}

    qrels = [
        # page 10 is 200x400; two annotators, one box repeated exactly
        {
            "query_id": 0,
            "corpus_id": 10,
            "score": 1,
            "bounding_boxes": [box(1, 20, 40, 100, 200), box(2, 20, 40, 100, 200)],
        },
        # page 11 is 400x200; one zero-area box dropped, one valid box kept
        {
            "query_id": 0,
            "corpus_id": 11,
            "score": 2,
            "bounding_boxes": [box(1, 40, 20, 40, 100), box(1, 40, 20, 200, 100)],
        },
        # only a zero-area box -> page-level fallback
        {"query_id": 1, "corpus_id": 12, "score": 2, "bounding_boxes": [box(1, 5, 5, 5, 5)]},
        # no boxes at all
        {"query_id": 1, "corpus_id": 13, "score": 1, "bounding_boxes": []},
        # translated queries repeat qrels
        {
            "query_id": 100,
            "corpus_id": 10,
            "score": 1,
            "bounding_boxes": [box(1, 20, 40, 100, 200)],
        },
        {"query_id": 101, "corpus_id": 12, "score": 2, "bounding_boxes": []},
    ]
    qschema = pa.schema(
        [
            ("query_id", pa.int64()),
            ("corpus_id", pa.int64()),
            ("score", pa.int64()),
            (
                "bounding_boxes",
                pa.list_(
                    pa.struct([(k, pa.int64()) for k in ("annotator", "x1", "x2", "y1", "y2")])
                ),
            ),
        ]
    )
    _write(root / "qrels" / "test-00000-of-00001.parquet", qrels, qschema)
    docs = [
        {"file_name": f"{d}.pdf", "doc_id": d, "url": "https://example.org", "doc_type": "report",
         "doc_language": "english", "doc_year": 2024, "visual_types": ["table"],
         "page_number": 2, "license": "Public Domain"}
        for d in ("doc_a", "doc_b")
    ]  # fmt: skip
    _write(root / "documents_metadata" / "test-00000-of-00001.parquet", docs)
    (root / "README.md").write_text(f"---\nlicense: {license_}\n---\n# ViDoRe V3 synthetic\n")
    return root


def write_beir_repo(root: Path, *, license_: str = "cc-by-sa-4.0") -> Path:
    """Four docs (one without a title), three queries (one with no test qrels)."""
    corpus = [
        {"_id": "d1", "title": "Alpha", "text": "alpha body"},
        {"_id": "d2", "title": "Beta", "text": "beta body"},
        {"_id": "d3", "title": "", "text": "untitled body"},
        {"_id": "d4", "title": "Delta", "text": "delta body"},
    ]
    _write(root / "corpus" / "corpus-00000-of-00001.parquet", corpus)
    queries = [
        {"_id": "1", "title": "", "text": "about alpha"},
        {"_id": "2", "title": "", "text": "about beta"},
        {"_id": "3", "title": "", "text": "no test qrels"},
    ]
    _write(root / "queries" / "queries-00000-of-00001.parquet", queries)
    (root / "qrels").mkdir(exist_ok=True)
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\td1\t1\n1\td3\t0\n2\td2\t1\n2\td3\t1\n"
    )
    (root / "README.md").write_text(f"---\nlicense:\n- {license_}\n---\n# BEIR synthetic\n")
    return root


def write_byo_repo(root: Path) -> Path:
    """A contract dataset whose columns need `--map` (id, content, qid, doc, rel)."""
    pages = [
        {
            "id": f"p{i}",
            "content": f"content of page {i}",
            "image": {"bytes": png(100, 120, i), "path": None},
        }
        for i in range(3)
    ]
    _write(root / "corpus.parquet", pages)
    _write(
        root / "queries.parquet",
        [{"qid": "q1", "question": "what is page one"}, {"qid": "q2", "question": "page two?"}],
    )
    _write(
        root / "qrels.parquet",
        [{"qid": "q1", "doc": "p1", "rel": 2}, {"qid": "q2", "doc": "p2", "rel": 1}],
    )
    write_card(root)
    return root


BYO_MAP = {
    "corpus.corpus_id": "id",
    "corpus.text": "content",
    "queries.query_id": "qid",
    "queries.text": "question",
    "qrels.query_id": "qid",
    "qrels.corpus_id": "doc",
    "qrels.score": "rel",
}
