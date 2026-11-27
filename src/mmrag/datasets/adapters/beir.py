"""BEIR / MTEB adapter (used for SciFact): `corpus` (_id, title, text), `queries` (_id, text)
and qrels as `<split>.tsv` (query-id, corpus-id, score), in the repo, a local dir, or the
sibling `<repo>-qrels` Hub repo.

One document per corpus row, one page. Canonical text is `title + "\\n\\n" + text` when a title
exists. Only queries with qrels in the chosen split are kept (SciFact test: 300 queries).
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from mmrag.datasets.model import (
    ContractStream,
    Labels,
    MissingColumnError,
    MissingTableError,
)
from mmrag.datasets.parquet import column_names, iter_rows, table_files
from mmrag.datasets.source import (
    card_license,
    hub_sha,
    is_hf,
    parse_hf,
    read_front_matter,
    resolve_hf,
    resolve_source,
)
from mmrag.interfaces.types import ContractTables, CorpusRow, DatasetCard, QrelRow, QueryRow

CANONICAL_TEXT_CONVENTION = 'title + "\\n\\n" + text when a title exists, else text'
WORK_TYPES = {"scifact": "scientific"}


def canonical_text(title: str | None, text: str | None) -> str | None:
    text = text or ""
    return f"{title}\n\n{text}" if title else (text or None)


def find_tsv(root: Path, split: str) -> Path | None:
    for rel in (f"qrels/{split}.tsv", f"{split}.tsv"):
        if (root / rel).is_file():
            return root / rel
    return None


def read_tsv(path: Path) -> list[tuple[str, str, int]]:
    with open(path, newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None or [h.strip() for h in header[:3]] != ["query-id", "corpus-id", "score"]:
            raise MissingColumnError(f"{path.name}: expected header query-id, corpus-id, score")
        return [(r[0], r[1], int(r[2])) for r in reader if r]


class BeirAdapter:
    name = "beir"
    version = "1"

    def __init__(self, split: str = "test") -> None:
        self._split = split

    @property
    def params(self) -> Mapping[str, Any]:
        return {"split": self._split}

    def load(self, source: str, revision: str | None = None) -> ContractTables:
        return self.stream(source, revision).to_tables()

    def version_hint(self, source: str, revision: str | None = None) -> str | None:
        """The dataset version for Hub sources, computed without downloading data files."""
        if not is_hf(source):
            return None
        repo, rev = parse_hf(source, revision)
        sha = hub_sha(repo, rev)
        files = set(HfApi().list_repo_files(repo, repo_type="dataset", revision=sha))
        if {f"qrels/{self._split}.tsv", f"{self._split}.tsv"} & files:
            return sha
        return f"{sha}+{hub_sha(f'{repo}-qrels')[:12]}"

    def stream(self, source: str, revision: str | None = None) -> ContractStream:
        resolved = resolve_source(source, revision)
        root, version = resolved.root, resolved.version
        qrels_path = find_tsv(root, self._split)
        if qrels_path is None and is_hf(source):
            repo, _ = parse_hf(source, revision)
            qrels_src = resolve_hf(f"{repo}-qrels")
            qrels_path = find_tsv(qrels_src.root, self._split)
            version = f"{version}+{qrels_src.version[:12]}"
        if qrels_path is None:
            raise MissingTableError(f"no qrels file for split {self._split!r} for {source!r}")
        corpus_files = table_files(root, "corpus")
        query_files = table_files(root, "queries")
        for files, needed in ((corpus_files, {"_id", "text"}), (query_files, {"_id", "text"})):
            missing = needed - set(column_names(files))
            if missing:
                raise MissingColumnError(f"BEIR table is missing columns {sorted(missing)}")
        has_title = "title" in column_names(corpus_files)
        qrels_file = qrels_path

        def corpus(with_images: bool) -> Iterator[CorpusRow]:
            for r in iter_rows(corpus_files):
                title = (r.get("title") or "").strip() if has_title else ""
                yield CorpusRow(
                    corpus_id=str(r["_id"]),
                    text=canonical_text(title or None, r.get("text")),
                    title=title or None,
                )

        def labels() -> Labels:
            raw = read_tsv(qrels_file)
            stats: dict[str, Any] = {"qrels_source_rows": len(raw)}
            kept = [(q, c, s) for q, c, s in raw if s > 0]
            stats["qrels_score_zero_ignored"] = len(raw) - len(kept)
            with_qrels = {q for q, _, _ in kept}
            queries = [
                QueryRow(query_id=str(r["_id"]), text=r.get("text"), language="en")
                for r in iter_rows(query_files)
                if str(r["_id"]) in with_qrels
            ]
            stats["queries_source_rows"] = sum(1 for _ in iter_rows(query_files, ["_id"]))
            stats["queries_kept"] = len(queries)
            stats["queries_dropped_no_qrels"] = stats["queries_source_rows"] - len(queries)
            qrels = [QrelRow(query_id=q, corpus_id=c, score=min(s, 3)) for q, c, s in kept]
            stats["qrels_kept"] = len(qrels)
            return Labels(queries=queries, qrels=qrels, stats=stats)

        front = read_front_matter(root / "README.md")
        card = DatasetCard(
            contract_version=1,
            license=card_license(front),
            work_type=WORK_TYPES.get(resolved.name, "general_text"),
            modalities=("text",),
            description=f"BEIR dataset {resolved.name}, split {self._split}",
        )
        return ContractStream(
            card=card,
            version=version,
            default_slug=resolved.name,
            corpus_factory=corpus,
            labels_factory=labels,
            source_url=resolved.source_url,
            name=resolved.name,
            text_source="native",
            text_extractor="beir",
            metadata={
                "canonical_text_convention": CANONICAL_TEXT_CONVENTION,
                "split": self._split,
            },
        )
