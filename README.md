# mmrag: multimodal RAG eval

[![ci](https://github.com/MardonBa/multimodal-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/MardonBa/multimodal-rag-eval/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A local, reproducible benchmark for **retrieval quality and latency** in multimodal RAG over
document pages. Each pipeline is a chunker, a first-stage retriever (dense, BM25, or hybrid), and an
optional reranker. Every pipeline is scored on the same queries with bootstrap confidence
intervals. A web UI lets you inspect each query's retrieved pages next to the gold evidence.

It answers a practical question: **to search PDFs full of tables and charts, should you embed page
images directly, or turn pages into text first (OCR, VLM captions), and is a reranker worth its
latency?**

![Run view: a ViDoRe finance query with gold evidence highlighted on the pages and the reranked results below](docs/img/run-view.png)

## Findings

191 scored runs over three [ViDoRe v3](https://huggingface.co/collections/vidore) corpora (finance,
industrial, pharmaceuticals; 10,499 pages) and BEIR SciFact. EmbeddingGemma 2 at 768 dimensions,
nDCG@10 on the full query sets, paired bootstrap for the differences. Full tables:
[`reports/phase1.md`](reports/phase1.md), [`reports/phase2-hybrid.md`](reports/phase2-hybrid.md).

| nDCG@10 | finance | industrial | pharma |
|---|---:|---:|---:|
| Dense, page image | .445 | .371 | .529 |
| Dense, OCR text | .527 | .387 | .554 |
| Dense, VLM caption | .543 | .403 | .596 |
| BM25, OCR text | .467 | .428 | .543 |
| **Hybrid (RRF), caption + BM25** | **.558** | **.464** | **.613** |
| Hybrid, image + BM25, + bge-reranker-v2-m3 | .560 | .477 | .610 |
| Dense, OCR text, + Liquid d1-2B reranker | **.614** | not run | not run |

1. **Turning pages into text beats embedding the image.** With the same model, VLM captions beat
   native image embeddings by 0.07 to 0.10 nDCG@10 on finance and pharma. Captions also beat OCR
   text on all three corpora.
2. **Hybrid retrieval is the cheapest large gain.** Fusing BM25 with dense retrieval (reciprocal rank
   fusion) improved on the dense side in all 9 pairings, by up to +0.07 for image embeddings,
   because BM25 catches the exact numbers and names that image embeddings miss.
3. **A cross-encoder adds little on top of hybrid.** Hybrid on captions (about 50 ms per query on
   an M3) matches the bge-reranker-v2-m3 pipelines on finance and pharma, which take 0.75 to 1.6 s
   per query on an A10 GPU. Industrial is the exception, at +0.015 for the reranker.
4. **An LLM reranker is the one thing that beats hybrid, at a price.** Liquid d1-2B on dense text
   scored 0.614 on finance, 0.056 above hybrid on captions, at about 0.8 s per query on an L40S
   (69 s on the M3). It was run on finance only and not yet on top of hybrid.
5. **Rerankers can hurt.** On SciFact, where dense retrieval is already strong, both rerankers
   lowered nDCG@10 (0.845 to 0.777 with bge-reranker-v2-m3, 0.789 with d1-2B).
6. **Matryoshka truncation is cheap down to 512 dimensions.** 768 to 512 dimensions costs at most
   0.018 nDCG@10 on the ViDoRe corpora; 128 dimensions costs 0.09 to 0.14.

**Checked against published scores.** Three text retrievers from the ViDoRe V3 paper
([arXiv 2601.08620](https://arxiv.org/abs/2601.08620), Table 9) were run through the harness over
the dataset's page Markdown. All nine published numbers fall inside our 95% intervals, and the
model order on every corpus matches. Ours sit 0.02 to 0.03 below the paper in every cell, for all
three models, which points to a shared input difference: the paper indexes its own NeMo extraction
of the pages, not the Markdown shipped with the dataset.
[`reports/vidore-anchor.md`](reports/vidore-anchor.md)

| nDCG@10, ours / paper | finance | industrial | pharma |
|---|---:|---:|---:|
| Qwen3-Embedding-0.6B | .494 / .515 | .401 / .424 | .546 / .574 |
| BGE-M3 | .417 / .439 | .363 / .390 | .521 / .547 |
| BM25 | .467 / .499 | .428 / .456 | .543 / .569 |

The VLM captions for all 10,499 pages are published as a dataset:
[`bmardon/vidore-v3-page-captions`](https://huggingface.co/datasets/bmardon/vidore-v3-page-captions).

## How it works

```mermaid
flowchart LR
  DS["Datasets<br/>ViDoRe v3, BEIR,<br/>hand-labeled sets"] --> CH["Chunkers<br/>page image,<br/>fixed tokens"]
  CH --> EN["Enrichment<br/>OCR text,<br/>VLM captions"]
  EN --> IX["Indexes<br/>pgvector dense,<br/>BM25"]
  IX --> RT["First stage<br/>dense, BM25,<br/>hybrid RRF"]
  RT --> RR["Rerankers<br/>bge-reranker-v2-m3,<br/>Liquid d1-2B"]
  RR --> SC["Scoring<br/>nDCG, recall, MRR,<br/>bootstrap CIs, latency"]
  SC --> PG[("Postgres")]
  PG --> UI["FastAPI + React UI,<br/>Markdown reports"]
```

- **Reproducible by construction.** Every artifact (chunk set, embedding set, index, run) is keyed
  by a hash of its config and pinned model and dataset revisions. Re-running an experiment skips
  everything that is already built. Runs are resumable, and determinism is tested.
- **Statistics, not leaderboards.** Each metric has a 95% bootstrap interval over queries.
  Comparisons use paired bootstrap on per-query deltas, so a gap that is just resampling noise is
  reported as such.
- **Latency is measured per stage** (embed, search, rerank) with warm-up excluded and the hardware
  fingerprinted, and runs on different hardware are never ranked against each other.
- **Runs anywhere.** Locally on Apple Silicon (MPS), or the GPU-heavy runs are sent to
  [Modal](https://modal.com) and pulled back into the local database.
- **Stack:** Python 3.12, PyTorch / Transformers, PostgreSQL 16 + pgvector, SQLAlchemy + Alembic,
  FastAPI, React + TypeScript + Observable Plot, Typer CLI. About 22k lines of Python and 650 tests;
  every model slot has a contract test kit and a deterministic fake, so tests never download models.

Design and decisions: [`docs/DESIGN.md`](docs/DESIGN.md). Milestones and results log:
[`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md).

| | |
|---|---|
| ![Compare view: paired per-query nDCG@10 differences between two runs](docs/img/compare.png) | ![Dashboard: nDCG@10 with confidence intervals for every pipeline](docs/img/dashboard.png) |
| **Compare** two runs query by query, with a bootstrap interval on the difference. | **Dashboard**: every pipeline per dataset, with confidence intervals. |

## Quickstart

Requirements: Docker, [`uv`](https://docs.astral.sh/uv/), Python 3.12 (uv can install it).

```bash
git clone https://github.com/MardonBa/multimodal-rag-eval.git && cd multimodal-rag-eval
docker compose up -d --wait   # Postgres 16 + pgvector on localhost:54329
uv sync                       # create .venv and install mmrag
uv run mmrag db migrate       # create the schema
uv run mmrag doctor           # check DB, migrations, blob store, device, optional keys
```

Then a first scored run on the bundled `tiny_mm` fixture (30 pages, 12 queries; downloads
EmbeddingGemma 2 and bge-reranker-v2-m3 on first use). From a clean clone this took 8.7 minutes on
an M3 MacBook with the models already cached:

```bash
uv run mmrag dataset ingest tiny_mm --slug tiny_mm
uv run mmrag run experiments/quickstart.yaml --dry-run   # what will run / is cached
uv run mmrag run experiments/quickstart.yaml             # resumable
uv run mmrag report --experiment quickstart --out reports/quickstart.md
```

Real benchmarks: `uv run mmrag dataset ingest hf://vidore/vidore_v3_finance_en --slug vidore_v3_finance_en`
(also `vidore_v3_industrial`, `vidore_v3_pharmaceuticals`, and `hf://BeIR/scifact --slug scifact`),
then `uv run mmrag run experiments/phase1_all.yaml` (the whole Phase 1 matrix; about two days on
an M3, resumable). To skip captioning, import the published caption set
([`bmardon/vidore-v3-page-captions`](https://huggingface.co/datasets/bmardon/vidore-v3-page-captions)):
download it and run `uv run mmrag caption import --path <dir>/<slug> --dataset <slug>`. Export and check results with
`uv run mmrag export --experiment <name> --out <dir>` and `uv run mmrag bundle validate <dir>`.
Hybrid retrieval (RRF of dense + BM25) is `retrievers: [{hybrid: {k: 60, bm25_mode: text}}]`; it pairs
every dense embedder config with BM25 on the same chunk set and reuses both indexes
(`experiments/phase2-hybrid.yaml`; schema in `src/mmrag/run/experiment.py`).

`cp .env.example .env` to set optional API keys (OpenAI, Anthropic, Gemini, TypeSafe/Jev) for the
API-backed embedders, captioners, and rerankers. Anything that needs a missing key is skipped with a
message. The results above use local models only (the captions came from a CLI captioner).

> **macOS:** Docker has no GPU access, so local models run on the host (MPS). Only Postgres runs
> in Docker.

## Web UI

```bash
uv run mmrag serve            # http://localhost:8765
```

Browse runs and the results dashboard: per-dataset nDCG@10 with confidence intervals, each run's worst queries first, and every query's retrieved and reranked pages with gold boxes drawn on them. The built UI ships in the package (`src/mmrag/api/static/`), so Node isn't needed to use it. The API is documented at `/docs`; its contract is `web/openapi.json`.

**Annotate** (`/annotate`) builds hand-labeled query sets: create a set on an ingested dataset, add queries, find evidence pages with the text search, then drag boxes on the page, select a text span, or mark the whole page, and grade each page 1–3 (relevant, highly relevant, critical). `⌘S` saves. **Export dataset** (or `uv run mmrag annotate export <set-id> --out DIR`) writes a contract-v1 dataset and validates it; `uv run mmrag annotate list` shows each set's progress. To score a set, add `query_set: <set-slug>` to an experiment file that names its dataset; `mmrag run` then evaluates those queries instead of the benchmark ones, and the dashboard charts them separately.

**Playground** (`/playground`) runs your own query through the pipeline of any completed run: pick a dataset and a pipeline (chunker, retriever, embedder/mode/dim, reranker), type a question or pick a dataset query, and see the top pages or chunks with per-stage timings (embed, search, rerank, plus model load on the first query). When the text matches a dataset query exactly, its gold boxes and relevance marks are shown too. The playground uses the indexes those runs already built and writes nothing to the database. The first query on a pipeline loads its models, which can take a while; the server keeps one embedder and one reranker warm.

**Compare** (`/compare`) puts two runs on the same queries side by side: the difference in nDCG@10 with a 95% bootstrap interval (so you can tell a real gap from noise), how many queries each run wins, every query's difference on one sorted chart, and the queries where they differ most. Tick two runs in **Runs**, or use the link on a run's page.

After upgrading, run `uv run mmrag db migrate` once. Migration `0003` adds an index that keeps the runs list fast.

To work on the frontend (needs Node 20+):

```bash
cd web && npm install
npm run dev                   # Vite on :5173, proxies /api to `mmrag serve` on :8765
npm run build                 # writes src/mmrag/api/static/
```

After changing the API, run `uv run mmrag api-schema` and `npm run gen:api` so the checked-in schema and the TypeScript types match (a unit test fails otherwise).

## Development

```bash
uv run pytest                        # unit + integration (integration skips if Postgres is down)
uv run pytest -m "not integration"   # unit only
uv run ruff format src tests && uv run ruff check src tests
uv run pyright
```

| Test tier | Marker | Needs |
|---|---|---|
| unit | *(none)* | nothing |
| integration | `integration` | `docker compose up -d` (each session uses a throwaway database) |
| model | `model` | downloads/runs real models (manual or nightly) |
| api | `api` | API keys (skipped without them) |

### Layout

```
src/mmrag/
  core/          config hashing, blob store, hardware fingerprint, settings, model registry
  db/            SQLAlchemy schema + Alembic migrations
  interfaces/    frozen Protocols, typed records, contract test kits, fakes
  fixtures/      tiny_mm fixture dataset (+ defect variants) and a local contract reader
  cli/           `mmrag` commands
  datasets/ chunking/ embed/ index/ enrich/ rerank/ score/ run/ export/   (M1 workstreams)
```

### Adding a component (M1)

1. Implement the Protocol from `mmrag.interfaces.protocols`.
2. Prove conformance by subclassing its contract kit:

   ```python
   from mmrag.interfaces.contracts import ChunkerContract

   class TestFixedTokensChunker(ChunkerContract):
       def make(self):
           return FixedTokensChunker(size=512, overlap=64)
   ```
3. Use `mmrag.interfaces.fakes` for every other slot, and the bundled `tiny_mm` fixture
   (`mmrag.fixtures.load_tiny_mm()`) for data. Tests never need downloads.

### Schema changes

Edit `src/mmrag/db/schema.py`, then autogenerate and review a migration:

```bash
uv run python -c "from alembic import command; from mmrag.db.engine import alembic_config; \
from mmrag.core.settings import load_settings; \
command.revision(alembic_config(load_settings().database_url), message='describe change', autogenerate=True)"
```

`tests/integration/test_migrations.py` fails if `schema.py` and the migrations drift apart.

### Regenerating the fixture

```bash
uv run python -m mmrag.fixtures.generate_tiny_mm
```

Text, queries, and qrels are deterministic (a test checks this). Rendered pixels can vary across
Pillow versions, so commit the regenerated files.

## License

Code: [MIT](LICENSE). The `tiny_mm` fixture is synthetic and released as CC0. The ViDoRe and BEIR datasets and the models keep their own licenses; the published caption set is CC BY 4.0.
