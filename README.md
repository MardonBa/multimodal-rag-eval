# mmrag: multimodal RAG eval

A local, reproducible benchmark for **retrieval quality** and **latency** of multimodal RAG
pipelines. It compares natively multimodal embedders (e.g. EmbeddingGemma 2) with text-proxy
approaches (OCR / VLM captions + text embedders), plus chunkers, embedding dimensions, and
rerankers (Jev, Liquid d1-2B, cross-encoders).

- **Design:** [`docs/DESIGN.md`](docs/DESIGN.md) covers architecture, data model, metrics, and the decisions log.
- **Plan:** [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) covers milestones, workstreams, and exit criteria.

> **Status:** M0 and M1 are complete and integrated (M2). The Phase 1 matrix is running; see `docs/IMPLEMENTATION.md` §5.

## Quickstart

Requirements: Docker, [`uv`](https://docs.astral.sh/uv/), Python 3.12 (uv can install it).

```bash
git clone <repo-url> && cd multimodal-rag-eval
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

`cp .env.example .env` to set optional API keys (OpenAI, Anthropic, Gemini, TypeSafe/Jev).
Anything that needs a missing key is skipped with a message.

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

Not yet chosen. The `tiny_mm` fixture is synthetic and released as CC0.
