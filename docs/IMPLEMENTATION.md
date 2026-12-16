# Multimodal RAG Eval — Implementation Plan

> **Status:** Draft v0.1 · **Last updated:** 2026-11-19
> Companion to [`DESIGN.md`](./DESIGN.md), which defines *what* to build. This document defines **the build order, the parallel workstreams, and when each piece is done**.
> If implementation has to depart from the design, update `DESIGN.md` (including its Decisions log) in the same change.

---

## 1. How this plan is organized

- **Milestones (M0–M5)** run in sequence. Each one ends with a set of **exit criteria** that must all pass before the next milestone starts. They map onto the roadmap phases in `DESIGN.md` §11:

  | Design phase | Milestones |
  |---|---|
  | Phase 1: Retrieval MVP | **M0** Foundations → **M1** Components (parallel) → **M2** Integration & first results |
  | Phase 2: Breadth + UI | **M3** |
  | Phase 3: Graph + e2e | **M4** |
  | Phase 4: Extensions | **M5** |

- **Workstreams (WS-x)** inside a milestone can be **built in parallel** (by separate people, or by agents in separate git worktrees). Each workstream owns specific directories and depends only on what M0 has frozen.
- **Success requirements** are testable statements. "Done" means each one is either checked by an automated test or produced as a recorded artifact (a report, a bundle, a benchmark number).

### What makes parallel work possible
M0 sets up four things, and they're what let M1's workstreams proceed without blocking each other:
1. **Frozen interfaces:** Python `Protocol`s for every slot (§3.2).
2. **Contract test kit:** one shared test suite per interface that every implementation, fake or real, must pass.
3. **Fakes:** deterministic stand-ins for each slot (`FakeEmbedder`, `FakeReranker`, `FakeCaptioner`, …), so any workstream can run the whole pipeline before the real models exist.
4. **`tiny_mm` fixture dataset:** a small multimodal dataset checked into the repo that meets the contract. Tests never need to download anything.

```mermaid
flowchart LR
  M0[M0 Foundations] --> A[WS-A Datasets]
  M0 --> B[WS-B Chunking]
  M0 --> C[WS-C Embeddings & indexes]
  M0 --> D[WS-D Captioning]
  M0 --> E[WS-E Reranking]
  M0 --> F[WS-F Scoring]
  M0 --> G[WS-G Runner & latency]
  A & B & C & D & E & F & G --> M2[M2 Integration & first results]
  D -. "start Phase 1 captioning early (long wall-clock)" .-> M2
  M2 --> M3[M3 Breadth + UI]
  M3 --> M4[M4 Graph + e2e]
  M4 --> M5[M5 Extensions]
```

### Critical path
`M0 → WS-A (real ingest) + WS-C (EmbeddingGemma 2) → M2`.

**Captioning has the longest wall-clock time.** About 10.5k pages at 15–30 s per call with 4 workers takes on the order of a day, and plan quotas may stretch it further. So **WS-D's Muse captioner is the first M1 deliverable to finish**. Captioning the Phase 1 corpora then runs in the background while the other workstreams continue. Caption-based pipelines are the only part of M2 that waits on it.

---

## 2. Engineering conventions (apply to every milestone)

| Area | Convention |
|---|---|
| Language / packaging | Python 3.12, `uv`, single package `mmrag` under `src/` |
| Quality gates | `ruff` (lint + format), `pyright` (strict on `core/`, `score/`), `pytest` |
| DB access | SQLAlchemy Core + Alembic migrations, `psycopg` 3, `pgvector` |
| Test tiers | `unit` (no I/O) · `integration` (Postgres via compose) · `model` (downloads/runs real models; manual or nightly) · `api` (needs keys; skipped when a key is missing) |
| CI (GitHub Actions) | Lint, typecheck, unit + integration on every PR (Linux, Postgres service). `model` tier nightly. `api` tier manual |
| Secrets | `.env` (gitignored), `.env.example` checked in. Components that need a missing key **skip with a clear message**; they don't crash |
| Reproducibility | Every model pinned (Hugging Face revision SHA / API snapshot / CLI version), and every config hashed (`DESIGN.md` §10) |
| Definition of done (all work) | Tests for new behavior · types pass · CLI help text · `DESIGN.md` updated if behavior differs |

### Repository layout and workstream ownership
```
docker-compose.yml            M0
src/mmrag/
  core/        config hashing, registry, blob store, hardware, settings     M0
  db/          models + Alembic migrations                                  M0 (schema changes after M0 need review)
  interfaces/  Protocols + contract test kit + fakes                        M0 (frozen)
  datasets/    contract, validator, HF/Parquet loader, adapters/            WS-A
  chunking/                                                                 WS-B
  embed/       embedders, MRL derivation                                    WS-C
  index/       dense exact search, BM25                                     WS-C
  enrich/      captioners (api, local, cli, precomputed), prompts/          WS-D
  rerank/                                                                   WS-E
  score/       relevance policies, metrics, statistics                      WS-F
  run/         experiment config, matrix expansion, runner, timing          WS-G
  export/      run bundles                                                  M2
  cli/         Typer app; each workstream adds its own subcommand module
  api/         FastAPI                                                      M3
web/           React + TS + Vite                                            M3
src/mmrag/fixtures/tiny_mm/  (+ tiny_mm_defects/, generator, local reader)     M0
```

---

## 3. M0: Foundations *(sequential; blocks everything)*

### 3.1 Scope
- Repo skeleton, `uv` project, CI pipeline, `docker-compose.yml` (Postgres 16 + pgvector).
- Alembic migration creating **every table in `DESIGN.md` §6** (Phase 3 graph tables can wait).
- `core/`: `config_hash()`, model registry, content-addressed blob store (`./data/blobs/`), hardware fingerprint, settings loader (`.env`).
- `interfaces/`: Protocols (§3.2), **contract test kit**, **fakes**.
- `src/mmrag/fixtures/tiny_mm/` *(moved from `tests/` so the contract kits and the quickstart can use it from the installed package)*: about 30 page images (mix of tables, charts, and text pages; generated or permissively licensed), about 12 queries, qrels with grades, bboxes, and one char span. Also a variant with deliberate defects for validator tests.
- `cli/`: `mmrag --version`, `mmrag db migrate`, `mmrag doctor` (checks Docker, DB, device, keys).

### 3.2 Frozen interfaces
| Protocol | Core method(s) | Contract-kit guarantees |
|---|---|---|
| `DatasetAdapter` | `load(source, revision) → ContractTables` | Output passes the contract validator |
| `Chunker` | `chunk(document, pages, params) → list[Chunk + spans]` | Deterministic; every chunk has ≥1 valid span; char spans round-trip to canonical text |
| `Captioner` | `caption(target, prompt) → Enrichment` (+ batch) | Deterministic config hash; usage/latency recorded; idempotent through the cache |
| `Embedder` | `embed_corpus(items, mode) / embed_query(q, mode) → vectors` | Declared `dim`; unit-norm if `normalized`; declares supported modes |
| `Retriever` | `search(query, index, k) → ranked list` | Returns ≤k unique chunk IDs, scores non-increasing |
| `Reranker` | `rerank(query, candidates, input_mode) → ranked list` | Output is a **permutation** of the input (no drops or duplicates) |
| `RelevancePolicy` | `covers(chunk_spans, gold) → bool` | Pure function, versioned |

### 3.3 Success requirements

> **Status (2026-11-19): complete.** Evidence is listed under each item. The only open item is the first run on GitHub Actions, which needs the repo pushed.

- [x] **Clean-clone setup:** on a fresh macOS (Apple Silicon) machine and in Linux CI, `git clone` → `docker compose up -d` → `uv sync` → `mmrag db migrate` → `mmrag doctor` all green, in **≤ 10 minutes** excluding downloads.
  - *Evidence:* a fresh copy in a separate Compose project took **15 s** on an M3 Mac (warm image and uv cache). The same steps passed in a Linux (`aarch64`, Debian) container.
- [x] Migrations **apply and roll back cleanly**. An integration test asserts every §6 table and its key constraints exist.
  - *Evidence:* `tests/integration/test_migrations.py` covers all 22 tables, every CHECK constraint, bad-row rejection, downgrade to base and re-upgrade, and **no drift between `schema.py` and the migrations**.
- [x] `config_hash` is **stable across processes, key order, and OS** (golden-hash test checked into the repo).
  - *Evidence:* `tests/unit/test_hashing.py`: golden hash `3516ada8…`, 3 `PYTHONHASHSEED` subprocesses. Passes on macOS and Linux.
- [x] Blob store: identical bytes → identical path. Writes are atomic (no partial files after a simulated crash).
  - *Evidence:* `tests/unit/test_blobstore.py` (the crash is simulated by failing `os.replace`).
- [x] **Every fake passes its contract test kit.** The kit is importable by the M1 workstreams.
  - *Evidence:* `tests/unit/test_fakes_contracts.py` covers 7 kits from `mmrag.interfaces.contracts`.
- [x] `tiny_mm` passes the dataset contract (validated by a stub validator that WS-A later replaces with the full one).
  - *Evidence:* 30 pages, 12 queries, 13 qrels (page, region, and span gold). The stub catches 4 of the 6 defect variants. `undecodable_image` is left to WS-A's validator, and `missing_column` fails at load time.
- [x] **A full pipeline runs end to end on fakes:** a test ingests `tiny_mm`, chunks it, embeds it, searches, and reranks with fakes, then writes `run_result`/`run_timing` rows. Scoring can be a stub until WS-F lands.
  - *Evidence:* `tests/integration/test_pipeline_fakes.py`. Vectors round-trip through pgvector, and the SQL `<=>` top-1 matches the fake retriever's.
- [~] CI green: lint, typecheck, unit, integration.
  - *Evidence:* `.github/workflows/ci.yml`. Every step passes locally on macOS (ruff, pyright 0 errors, 81 passed / 1 expected skip). Linux container: ruff and tests pass; pyright couldn't start there because the slim image lacks `libatomic`, which `ubuntu-latest` has. **First GitHub Actions run pending** (no remote yet).

---

## 4. M1: Components *(seven parallel workstreams)*

> **Status (2026-11-20): built.** All seven workstreams were implemented in parallel by separate agents against the M0 interfaces. Evidence is listed under each item; `[~]` items are partial or measured under heavy machine load, and blocked items need API keys.

Each workstream depends only on M0 and develops against fakes and `tiny_mm`. Real-data checks (ViDoRe, SciFact) are in the `model`/`api` test tiers.

### WS-A: Datasets (contract, validator, adapters, ingest)
**Scope:** contract schema v1 (`DESIGN.md` §3.2), `mmrag dataset validate`, Hugging Face/Parquet loader, column mapping, adapters `beir` and `vidore_v3`, `mmrag dataset ingest`, query-language filter.

**Success requirements**
- [x] **Validator** passes `tiny_mm`, the 3 Phase 1 ViDoRe V3 corpora, and SciFact. It fails with a **specific error code** for each seeded defect: duplicate IDs, dangling qrels, out-of-range bbox, undecodable image, missing license, missing required column. It emits the warnings defined in §3.2 (small corpus, few distractors, text-only).
  - *Evidence:* `tests/unit/test_datasets_validator.py`: one code per defect (`duplicate_corpus_id`, `dangling_qrel_corpus`, `bbox_out_of_range`, `undecodable_image`, `missing_license`, `missing_column`) plus warnings. Hub validation of all 4 real datasets with full image decoding exits 0.
- [x] **Never executes remote code:** a fixture repo containing a dataset loading script is loaded from Parquet only. A test asserts the script never runs.
  - *Evidence:* `test_loading_script_is_never_executed` (sentinel file never created); Hub downloads fetch only README/`mapping.yaml`/`*.parquet`/`*.tsv`.
- [x] **ViDoRe V3 adapter, checked against the recorded facts** (`DESIGN.md` §3.2):
  - Page counts: finance_en **2,942**, industrial **5,244**, pharmaceuticals **2,313**.
  - Corpus-language query filter: finance_en yields **309** queries, and the other corpora's counts are recorded.
  - `page_no` is 1-based (source is 0-based).
  - Grades are inverted (source 1 → 2, source 2 → 1).
  - Every stored bbox is within [0,1], normalized by **its own page's** size.
  - Zero-area boxes are dropped, and a qrel with no remaining boxes becomes page-level gold. The ingest report shows the counts.
  - *Evidence:* Real DB: pages 2,942 / 5,244 / 2,313; English queries 309 / 283 / 364 (matches the paper's Table 6); qrels 1,461 / 1,614 / 1,732; zero-area boxes dropped 1 / 8 / 3; page-level fallbacks 0 / 1 / 1. Synthetic-repo tests cover 1-based pages, grade inversion, per-page normalization.
- [x] **BEIR adapter:** SciFact ingests **5,183** documents and **300** test queries.
  - *Evidence:* 5,183 docs, 300 test queries, 339 qrels (page-1 gold). Version = `<corpus sha>+<qrels sha[:12]>`.
- [x] **Ingest is idempotent:** a second run adds 0 rows. The dataset version records the resolved Hugging Face commit SHA.
  - *Evidence:* Second ingest of each real dataset reports `rows_added: 0` and never re-reads the source.
- [x] **Bring your own dataset works:** a Parquet directory that needs `--map` column mapping validates and ingests (fixture test).
  - *Evidence:* `test_bring_your_own_dataset_with_map`.

### WS-B: Chunking
**Scope:** `page_image` and `fixed_tokens` (`o200k_base`, params `size`, `overlap`; chunks never cross page boundaries in Phase 1), `chunk_set` stats, `mmrag chunk`.

**Success requirements**
- [x] `page_image`: exactly one chunk per page, with one page-level span; image blob hash equals the page's.
  - *Evidence:* `test_page_image_modalities_and_spans`, `test_page_image_build`. Page chunks carry the image and the page text (full-range char span).
- [x] `fixed_tokens`: a **property test** checks that for every chunk, `canonical_text[char_start:char_end]` equals the chunk text, token counts are ≤ `size`, and consecutive chunks overlap by `overlap` tokens (±1 at boundaries).
  - *Evidence:* Hypothesis test (300 examples incl. emoji/CJK/combining marks); DB round trip `test_fixed_tokens_build_spans_round_trip`.
- [x] Deterministic: same input + params → identical chunks and `config_hash`. Rebuilding an existing chunk set is a no-op.
  - *Evidence:* `test_idempotent_and_distinct_params`, `test_failed_build_recovers`; builds serialize on an advisory lock.
- [x] Both chunkers pass the `Chunker` contract kit.
  - *Evidence:* `TestPageImageContract`, `TestFixedTokensContract`.
- [x] Chunking all of Phase 1 (10,499 pages + SciFact) takes **≤ 5 minutes** on the reference machine.
  - *Evidence:* Synthetic Phase-1-sized DB: `page_image` 23 s, `fixed_tokens` 61 s. **Real data (2026-11-27, `chunk_set.stats.build_seconds` on the M3):** `page_image` 50.6 s (finance_en 23.3, industrial 13.0, pharmaceuticals 2.7, SciFact 11.6) + `fixed_tokens` 11.7 s (5.4, 3.0, 1.2, 2.1) = **62 s** in total.

### WS-C: Embeddings & indexes
**Scope:**
- EmbeddingGemma 2 (local; `text`, `image`, `caption`, `text+caption`)
- OpenAI text-embedding-3 (`dimensions` param)
- `embedding_set` builds (batched, resumable)
- MRL derivation (512/256/128)
- pgvector exact search
- `bm25s` lexical index
- `mmrag embed`, `mmrag index`

**Success requirements**
- [x] **Exact search is correct:** pgvector top-k equals NumPy brute force (same IDs and order) on `tiny_mm` and on a 10k random-vector stress test.
  - *Evidence:* `test_tiny_mm_matches_brute_force`, `test_stress_10k_random_vectors_exact` (with deliberate ties). No ANN index exists.
- [x] **MRL derivation makes no model calls** (asserted by a call counter). Child vectors are the parent's first *d* dimensions, re-normalized (unit norm within 1e-5).
  - *Evidence:* SQL `l2_normalize(subvector(...))`; 0 model calls recorded; unit norm within 1e-5.
- [x] **Builds resume:** killing the process partway, then re-running, gives a complete set with no duplicate rows and no re-embedded items.
  - *Evidence:* `test_kill_and_resume_has_no_duplicates_or_reembedding`.
- [x] Build stats (n, batch size, total time, per-item p50/p95, tokens, cost) and the hardware ID are recorded on every `embedding_set`.
  - *Evidence:* Recorded on every set (n, batch size, total/p50/p95, tokens, cost, truncations, device, dtype, hardware).
- [x] **EmbeddingGemma 2** runs on MPS and CPU, pinned revision. On `tiny_mm`, `image` mode Recall@5 is at least 3× random.
  - *Evidence:* `model` tests pass on MPS and CPU (MPS vs CPU cosine ≥ 0.99). fp32 default on MPS (bf16 no faster). Image budget via `processor_kwargs={"max_soft_tokens": N}`.
- [x] **OpenAI** embedder: retries with backoff, records cost, and skips cleanly with no key.
  - *Evidence:* Mocked HTTP: backoff with jitter, no retry on 4xx, cost per 1M tokens, `dimensions` → `api_dimensions`. Missing key → clean skip. **Real run blocked: no `OPENAI_API_KEY`.**
- [x] **Reproduction anchor:** BM25 on SciFact gives nDCG@10 within **±0.03 of the published BEIR baseline (0.665)**, or the run notes contain a documented explanation. *(BEIR's 0.665 is Anserini with separate title/body fields; `bm25s` with lucene k1 = 1.5, b = 0.75 and stemming reports 0.686–0.687 over title+abstract, which is also LiteLLM's Jev first stage.)*
  - *Evidence:* **0.6863** on 300 queries (Δ 0.021 vs 0.665; matches bm25s 0.687 and LiteLLM's 0.686).
- [x] **Reproduction anchor (ViDoRe text):** BM25 over the page `markdown` text vs. the ViDoRe V3 paper's BM25S numbers on English queries (arXiv 2601.08620, Table 9): finance_en 49.9, pharmaceuticals 56.9, industrial 45.6. Recorded, with the difference explained.
  - *Evidence:* Ours vs paper: finance_en 0.467 vs 0.499, pharmaceuticals 0.543 vs 0.569, industrial 0.428 vs 0.456 — consistently ~0.03 low. Stemming/stopword/k1/b variants don't close it; most likely the paper's page text or tokenization differs. Recorded as an explained difference.
- [x] **Reproduction anchor:** if MTEB/ViDoRe publishes a V3 score for EmbeddingGemma 2 or another embedder we run, our page-level nDCG@10 is within **±0.02**, or the difference is explained. *(As of 2026-11-19 no published ViDoRe V3 score exists for EmbeddingGemma 2 or OpenAI text-embedding-3; the only ViDoRe V3 anchor for Phase 1 models is BM25 above.)*
  - *Evidence:* Not applicable: no published ViDoRe V3 score exists for the Phase 1 embedders.
  - *Follow-up (2026-12-16):* to check the dense path against published numbers anyway, two embedders from the paper's Table 9 were added (`embed/st_text.py`: Qwen3-Embedding-0.6B with its query instruction, BGE-M3; both pinned) and run over the page `markdown` (`experiments/vidore-anchor.yaml`, runs 223–228, `reports/vidore-anchor.md`). Ours vs paper (finance_en / industrial / pharmaceuticals): Qwen3-0.6B 0.494 / 0.401 / 0.546 vs 0.515 / 0.424 / 0.574; BGE-M3 0.417 / 0.363 / 0.521 vs 0.439 / 0.390 / 0.547. Every paper value is inside our 95% CI, and the model order matches on all three corpora (Qwen3 > BGE-M3; BM25 above Qwen3 only on industrial, as in the paper). The gap is −0.021 to −0.028, outside ±0.02 in five of six cells, but it matches BM25's −0.026 to −0.032. A shift of the same size across a lexical and two dense models points to the input text, not the retrievers or the metric: the paper's text retrievers read its own NeMo Retriever (nv-ingest) extraction, while we use the `markdown` column shipped with the dataset. Recorded as an explained difference.

### WS-D: Captioning *(finish the Muse path first; see Critical path)*
**Scope:** `api` (Anthropic, OpenAI, Gemini, OpenAI-compatible), `local` (Transformers VLM / local server), `cli` (Muse template from `DESIGN.md` §3.3 plus `claude -p`, `gemini`, `codex exec` templates), `precomputed` (import/export caption sets), prompt templates `brief_v1` / `dense_v1`, quota-aware pausing, `mmrag caption`.

**Success requirements**
- [x] **Muse captioner ships first.**
  - Runs from an empty temp directory with the exact §3.3 flags (asserted by a test of the built command line).
  - Parses `run.terminal.completed` → caption and `run.usage` → tokens and allowance.
  - Handles a non-zero exit or missing event as a retryable failure.
  - *Evidence:* Exact §3.3 flags, fresh empty cwd, event parsing and bounded retries (`tests/unit/test_enrich_muse.py`). CLI version recorded as the revision.
- [x] **Resumable and idempotent:** killing a 50-page job partway through, then re-running, finishes with exactly 50 captions and **no page captioned twice** (checked against the enrichment cache).
  - *Evidence:* In-process kill test and a real SIGKILL test: 50 pages → exactly 50 captions, none twice.
- [x] **Quota-aware:** with a simulated `used_percent ≥ 90`, workers pause until `resets_at_ms` and then resume (tested with a fake clock).
  - *Evidence:* Fake clock + fake captioner; works at concurrency 1 and 4; threshold configurable.
- [x] **Concurrency:** `concurrency=4` gives at least 3× the throughput of `concurrency=1` on a 20-page Muse sample.
  - *Evidence:* 20 finance_en pages: 682 s at c=1 vs 202 s at c=4 → **3.37×**.
- [x] **Fidelity gate (`dense_v1`):** on 20 sampled finance_en pages with tables, **≥ 90% of the numbers in the page's `markdown` table cells appear in the caption**. Measured and recorded per captioner model.
  - *Evidence:* **98.7%** (1,403/1,422 numbers); a second disjoint sample gave 99.7%.
- [x] **Precomputed round trip:** export a caption set to Parquet / a Hugging Face dataset, then import it into a fresh DB. Identical caption text and identical `config_hash`, with zero captioner calls.
  - *Evidence:* Directory and single-Parquet export; import into a fresh DB gives identical text and hash with zero captioner calls.
- [~] Every captioner kind passes the `Captioner` contract kit. API kinds skip cleanly without keys.
  - *Evidence:* All CLI and API kinds pass with fakes/mocks; real claude/gemini/codex runs not made (gemini/codex not installed). `local:transformers` smoke-tested on SmolVLM-256M (`model`).
- [x] **Phase 1 captioning has started** (all 10,499 pages queued under Muse `dense_v1`) by the end of WS-D, even if it hasn't finished yet.
  - *Evidence:* Running in the background (`data/scratch/enrich/run_phase1.sh`, retries until complete). ~250–330 pages/h; Muse weekly allowance ~4% after ~650 pages.

### WS-E: Reranking
**Scope:** `decision` kind (Jev via API; Liquid d1-2B via Transformers with `system_one_batch`, plus the llama.cpp `/v1/systemone` alternative), `cross_encoder` kind (`BAAI/bge-reranker-v2-m3`), relevance question templates `relevance_v1` (yes/no) and `relevance_graded_v1`, `input_mode` handling (text / caption / image / text+image).

**Success requirements**
- [x] Every reranker passes the contract kit. In particular, **the output is a permutation of the input**, ties are broken by retrieval rank, and scores are recorded.
  - *Evidence:* `tests/unit/test_rerank_contracts.py` covers none, fake, d1 (text/image/text+image/graded), bge, Jev and llama.cpp (mocked).
- [x] **d1-2B:**
  - All 20 candidates are scored in **one packed batch** (asserted).
  - Yes/no scores are in [0,1].
  - Text and image input modes both work.
  - Model revision pinned; `trust_remote_code` is used only with that pin.
  - p50/p95 rerank latency for 20 candidates (text and image) on MPS is measured and recorded.
  - *Evidence:* One packed batch (spy test), scores in [0,1], text/image/text+image work on MPS, pin enforced. **Latency (2026-11-27), per query for 20 candidates:** on MPS, text p50 60.6 s / p95 79.1 s on ViDoRe pages (3 `phase1-core` runs, measured while the matrix ran). The clean measurement moved to the Modal L40S with the latency suites (DESIGN.md decisions log, 2026-11-27): text p50 0.49 s / p95 0.87 s (`phase1-latency-d1`, 15 runs); image p50 2.43 s / p95 11.40 s (`phase1-rerank-image`, 6 runs, timed as part of the quality runs, not a latency suite).
- [x] **Jev:** concurrency is recorded, `includes_network = true`, it skips cleanly without a key, and retries/errors are counted.
  - *Evidence:* Mocked HTTP: concurrency 8, `includes_network`, retry/error counters, clean skip without a key.
- [~] *(blocked)* **Reproduction anchor:** SciFact, BM25 top-20 → Jev, nDCG@10 within **±0.03 of LiteLLM's reported 0.768** (first stage `bm25s` lucene k1 = 1.5, b = 0.75, stemmed; BM25 alone 0.686), or the difference is explained. *Needs `TYPESAFE_API_KEY`.*
  - *Evidence:* Needs `TYPESAFE_API_KEY` (not available). Deferred with the other key-blocked Phase 1 configs (DESIGN.md decisions log, 2026-11-27).
- [x] **Sanity:** on SciFact BM25 top-20, each of d1-2B and bge-reranker-v2-m3 **improves nDCG@10 over no reranking**, or the run notes document why not.
  - *Evidence:* All 300 queries (`reports/phase1.md`, reranker lift): d1-2B 0.686 → 0.745 (+0.059 [0.032, 0.087], p = 0.001), bge 0.686 → 0.733 (+0.047 [0.027, 0.068], p = 0.001). Both rerankers *lower* nDCG@10 on SciFact over the stronger EmbeddingGemma 2 text d768 first stage (d1 −0.056, bge −0.069), which the criterion doesn't cover but the report shows.
- [x] Warm-up covers every (reranker, input_mode, candidate count) shape before timed runs (asserted by the runner).
  - *Evidence:* `warmup()` returns a coverage report; the runner asserts it (`test_warmup_must_cover_the_reranker_shape`).

### WS-F: Scoring *(pure functions; fully independent)*
**Scope:** relevance policies `page`, `region` (coverage of the union of gold boxes, τ = 0.5), `span`; evidence-level crediting; Evidence Recall@k, nDCG@k, MRR, Hit@k, Recall@Budget (`o200k_base`, 1,000 tokens/image); reranker lift; bootstrap CIs; paired tests; per-tag breakdowns; `mmrag score` (rescore without re-running).

**Success requirements**
- [x] **Hand-computed golden cases** for every metric and policy. Each edge case has a test:
  - multiple chunks covering the same gold item (credited once)
  - gold with no boxes (falls back to page)
  - union coverage across overlapping annotator boxes
  - empty result lists
  - queries with no gold (excluded and counted)
  - budget boundary exactly hit
  - *Evidence:* `tests/unit/test_score_policies.py`, `test_score_metrics.py` (every listed edge case).
- [x] **Cross-check:** when chunks are whole pages and the policy is `page`, nDCG@k, MRR, and Recall@k **exactly match `ranx`** on SciFact-shaped and ViDoRe-shaped fixtures.
  - *Evidence:* `test_score_ranx.py`: exact to 1e-12 for nDCG@{1,5,10,20}, Recall@k, MRR on both fixture shapes.
- [x] Bootstrap CIs are deterministic for a given seed. A paired test on two identical runs gives p ≈ 1, and on an obviously better run gives p < 0.01.
  - *Evidence:* Sign-flip randomization test: identical runs p = 1.0; clearly better run p < 0.01.
- [x] **Rescoring** an existing run under a different policy or policy version writes new `run_metric` rows and **makes no retrieval or model calls**.
  - *Evidence:* Monkeypatched model entry points + AST import check; re-scoring the same params replaces its rows.
- [x] Scoring 1,000 queries × 20 results × 3 policies takes **≤ 10 s**.
  - *Evidence:* ~1.8 s standalone with 1,000 bootstrap resamples (fails only when the machine is overloaded).

### WS-G: Runner, experiment config, and latency harness
**Scope:**
- Experiment YAML: a matrix over datasets, chunkers, embedders, input modes, dimensions, retrievers, and rerankers, with `exclude` rules
- Matrix expansion into configs that are each hashed
- Run executor (resumable; skips configs already completed)
- Per-stage timing, warm-up, repetitions, hardware fingerprint
- `mmrag run`, `mmrag runs list`

Example (illustrative only; the final schema is defined in this workstream):
```yaml
name: phase1-core
datasets: [vidore_v3_finance_en, vidore_v3_industrial, vidore_v3_pharmaceuticals, scifact]
chunkers: [{page_image: {}}, {fixed_tokens: {size: 512, overlap: 64}}]
embedders:
  - {model: embeddinggemma-2, modes: [image, text, caption], dims: [768, 512, 256, 128]}
  - {model: openai-te3-large, modes: [text, caption], dims: [3072, 1024, 256]}
retrievers: [bm25, dense]
rerankers: [none, {jev: {}}, {d1-2b: {input_modes: [text, image]}}, {bge-reranker-v2-m3: {}}]
candidate_k: 20
final_k: [1, 5, 10, 20]
latency: {warmup: 10, repetitions: 3, concurrency: 1}
exclude:
  - {chunker: fixed_tokens, mode: image}
  - {dataset: scifact, mode: [image, caption]}
```

**Success requirements**
- [x] Matrix expansion is deterministic. `mmrag run --dry-run` prints how many configs there are and which ones are cached vs. need building, before doing any work.
  - *Evidence:* Determinism/exclude unit tests; `test_dry_run_reports_cache_status_and_does_no_work`.
- [x] **Resumable:** interrupting a run, then re-running, completes only the missing (config, query) pairs. Final results are identical to an uninterrupted run (fakes) or equal under the determinism rules in M2 (real models).
  - *Evidence:* `test_interrupted_run_resumes_and_matches_uninterrupted` (failure after 5 of 12 queries).
- [x] Warm-up queries are excluded from timings. Each stage (`embed_query`, `search`, `rerank`, `total`) is recorded per repetition. Model-load time is recorded separately as cold start.
  - *Evidence:* Matrix test checks queries × repetitions rows per stage, warm-up excluded, one `model_load` row.
- [x] **Timer overhead** is under 0.1 ms per stage (measured with a no-op stage).
  - *Evidence:* No-op stage test asserts < 0.1 ms.
- [~] A full fake-pipeline run of `tiny_mm` across a 2×2×2 matrix finishes in **≤ 30 s in CI**.
  - *Evidence:* 17–30 s measured under load average 200+; the 30 s assertion only applies on a healthy DB. To re-check in CI.

---

## 5. M2: Integration & first results *(Phase 1 complete)*

**Scope:** wire the real components together, run the Phase 1 matrix, `mmrag export` / `mmrag bundle validate` (run bundles from `DESIGN.md` §13), a generated Markdown results report, README quickstart.

**Success requirements**
- [x] **One command** (`mmrag run experiments/phase1_all.yaml`) runs the full Phase 1 matrix on the reference Mac. The dry run reports the config count, and every config completes or is reported as skipped with a reason (e.g., a missing key).
  - *Evidence:* The matrix is split across six experiment files (d1-2B runs on query samples, decided 2026-11-22; DESIGN.md decisions log). `experiments/phase1_all.yaml` is a suite that runs them in order, each in its own process (`mmrag run` suite support, unit-tested). Suite dry-run: 226 configs, 161 runnable, 65 skipped with reasons (missing `OPENAI_API_KEY` / `TYPESAFE_API_KEY`). Ran from 2026-11-22 on the M3 (`data/scratch/phase1_queue.sh`, same members); the rest of the quality runs moved to a Modal L40S on 2026-11-26 (`modal_app.py`, after a CUDA-vs-MPS embedding parity check: cosine 1.000000) and both latency suites to the same GPU on 2026-11-27 (`scripts/modal_latency.sh`); DESIGN.md decisions log. **Done 2026-11-27:** suite dry-run shows every runnable config complete (93 + 5 + 6 + 12 + 30 + 15 = 161 runs) and the 65 skipped configs listed with their reasons in `reports/phase1.md`.
- [~] **All reproduction anchors from M1 still hold** on the integrated pipeline: SciFact BM25, SciFact Jev, and any published ViDoRe V3 scores.
  - *Evidence:* Through `mmrag run` with the `phase1.yaml` settings (same run hashes as the core matrix; runs 43, 49, 50, 51), nDCG@10 is identical to the M1 standalone numbers: SciFact BM25 **0.6863** [0.641, 0.727] (anchor 0.665 ±0.03 ✓); ViDoRe BM25 finance_en 0.467, industrial 0.428, pharmaceuticals 0.543 (the explained ~0.03 gap to the paper is unchanged). No published ViDoRe V3 score exists for the Phase 1 embedders; Qwen3-Embedding-0.6B and BGE-M3 were added as dense anchors (2026-12-16) and show the same 0.02–0.03 gap as BM25 (see the M1 anchor above). *(blocked)* SciFact Jev needs `TYPESAFE_API_KEY`: deferred until the key is available, without holding up Phase 2 (DESIGN.md decisions log, 2026-11-27).
- [x] **Determinism:**
  - Rescoring is bit-identical.
  - Re-running a local-model config gives Jaccard@10 ≥ 0.99 on the top 10 per query and metric differences ≤ 0.002, since MPS/GPU kernels aren't fully deterministic.
  - API-model reruns are recorded, not asserted.
  - *Evidence:* On `tiny_mm` with real models: rescoring all 19 runs is bit-identical; a fresh re-run of EmbeddingGemma 2 image 768 + d1-2B text (`mmrag runs compare`) gives Jaccard@10 = 1.0 and metric diff 0.0 (`data/scratch/integration/determinism.json`). **Phase 1 (2026-11-22):** fresh re-runs of the three finance_en first-stage configs (EmbeddingGemma 2 image 768, text 768, BM25 text; runs 46-48 vs 27, 34, 43; `data/scratch/integration/phase1_determinism.yaml`) give Jaccard@10 = 1.0 on all 309 queries and max metric diff 0.000000 (`data/scratch/integration/phase1_compare_*.json`). Rescoring the 20 finished `phase1-core` runs from their bundle is bit-identical on the Mac (391,728 metric values). **Reranked (2026-11-27):** a fresh re-run of run 28 (finance_en, EmbeddingGemma 2 image d768 → bge-reranker-v2-m3 text) on the same M3 (run 192; `data/scratch/integration/phase1_determinism_rerank.yaml`) gives Jaccard@10 = 1.0 on all 309 queries at the rerank stage and max metric diff 0.000000 over 96 metrics (`data/scratch/integration/phase1_compare_28_192.json`). Rescoring the final six bundles is exact on the Mac and in a clean Linux container (see Bundle portability).
- [x] **Bundle portability:**
  - Export a bundle, then `bundle validate` on a second machine (or a clean container).
  - Metrics recompute **exactly** from the bundle's results plus gold labels downloaded from the pinned dataset revisions.
  - *Evidence:* `tiny_mm` bundle validated in a clean Linux aarch64 container (`uv sync --no-group local`, no DB) with `--gold source`: 27,888 metric rows recomputed exactly. **Partial Phase 1 bundle (2026-11-22, 20 finished `phase1-core` runs, 391,728 metric rows):** valid on the Mac (`--gold db`, all values bit-identical) and in a clean Linux aarch64 container (`--gold source`). On Linux, 68 values (bootstrap CI bounds) differ by at most 4.4e-16, from float sums reduced in a different order, and the rest are bit-identical. The validator now counts these last-place differences (`rescore.REL_TOL` = 1e-13) instead of failing on them; a 1e-12 change still fails (tested). **Final Phase 1 bundles (2026-11-27):** all six (`data/bundles/phase1-*`, 161 runs, 2,136,480 metric rows) are valid on the Mac (`--gold db`) and in a clean Linux aarch64 container (`uv sync --frozen --no-group local`, no DB, `--gold source`; `data/logs/bundle_validate_linux.log`). On Linux, 1,870 `phase1-core` values differ by at most 4.4e-16 (float rounding, within `REL_TOL`); every other value is bit-identical.
- [x] **Results report** (generated Markdown) includes:
  - nDCG@10 with 95% CIs per (dataset × pipeline)
  - native-image vs. OCR text vs. caption comparison for EmbeddingGemma 2
  - MRL dimension curve (quality vs. dimension vs. search latency)
  - reranker lift for Jev, d1-2B (text vs. image input), and bge
  - latency table (p50/p95 per stage, labeled local/API and by hardware)
  - breakdown by ViDoRe query type
  - *Evidence:* Generator done and exercised (`reports/tiny_mm.md`, `reports/quickstart.md`). **`reports/phase1.md` (2026-11-27)** covers all 161 Phase 1 runs (`mmrag report --runs … --plan experiments/phase1.yaml`) with every section above. The headline and lift tables show each run's query count, since the d1-2B and latency runs use query samples. The headline ranks only runs that scored the dataset's full query set and lists sampled runs in a second table under it (2026-12-15), and the query-type breakdown does the same. Latency is grouped by hardware: the latency suites are the L40S group `6b32bbfc6661`, and the quality runs' timings (M3 and another L40S host) are listed apart. Jev lift is absent: its configs are listed as skipped (no `TYPESAFE_API_KEY`), the same block as the Jev anchor above. Per-suite latency reports: `reports/phase1-latency.md`, `reports/phase1-latency-d1.md`.
- [x] **Published reference captions:** the Muse `dense_v1` caption set for all 10,499 Phase 1 pages is published as a `precomputed` Hugging Face dataset and re-imports with matching hashes.
  - *Evidence:* Published 2026-11-22 as the public dataset [`bmardon/vidore-v3-page-captions`](https://huggingface.co/datasets/bmardon/vidore-v3-page-captions) (CC BY 4.0, commit `c34c017`): 2,942 + 5,244 + 2,313 = 10,499 captions, one config per corpus, prompt and schema included, with the Muse CLI drift disclosed in the card. Exported with `mmrag caption export --drop-metadata allowance`, which leaves out the captioning account's usage data. Downloaded back from the Hub into a clean directory: the `precomputed` hash is `cf47b435c5…` for all three corpora, all 10,499 captions are identical to the DB, and `mmrag caption import` reports 0 pages missing. The fresh-DB import path is covered by `test_precomputed_round_trip_into_fresh_db`.
- [x] **Quickstart:** a newcomer following the README goes from clean clone to a scored `tiny_mm` run in **≤ 15 minutes**, and to a single ViDoRe corpus result (OCR text + image modes, no captioning) within a documented time on the reference machine.
  - *Evidence:* Clean copy with its own Postgres → migrate → doctor → ingest `tiny_mm` → `mmrag run experiments/quickstart.yaml` (6 real-model runs) → report in **521 s** on the M3 (models cached; Phase 1 running concurrently). README updated.

---

## 6. M3: Breadth + UI *(Phase 2; parallel workstreams)*

| Workstream | Scope | Success requirements |
|---|---|---|
| **WS-H API** | FastAPI on host (same process as local models), OpenAPI schema, serves built frontend | OpenAPI schema is frozen first, so WS-I can start on a mock server. Playground query p50 overhead over the raw pipeline is < 50 ms. All endpoints have integration tests |
| **WS-I Frontend** | React + TS + Vite, Observable Plot: **playground**, **results dashboard**, **annotation** | Works against the mock API before WS-H finishes. Playground shows retrieved pages/chunks with gold-box overlays and per-stage timings. Dashboard renders the M2 report's charts from bundles. Built assets ship in the Python package (`uv sync` users never need Node) |
| **WS-J Annotation** | Draw bboxes / select spans → `gold_evidence`; add queries + reference answers; export as a contract-conforming dataset | An annotated set round-trips: export → `dataset validate` passes → re-ingest gives identical gold. Inter-annotator boxes stored as unions |
| **WS-K Chunkers** | `recursive`, `semantic`, `layout_element` (layout parsing → `element`, using the ViDoRe PDFs) | All pass the chunker contract kit. Char spans round-trip. `layout_element` crops' bboxes lie within their page. A results row for each on the Phase 1 corpora |
| **WS-L Retrieval breadth** | `hybrid` (RRF), `late_interaction` (ColPali/ColQwen, LFM2.5-ColBERT; `embedding_multi` + MaxSim), additional embedders | MaxSim matches a reference implementation on fixtures. Hybrid's RRF output matches a hand-computed case. ColPali-family score on ViDoRe within ±0.02 of its published number, or explained |
| **WS-M Datasets** | More ViDoRe V3 corpora, SlideVQA / MMDocIR adapters (after verifying their labels) | Each passes the validator. Label granularity documented. Added to the report |

**Milestone exit:** the UI can browse any M2/M3 run, and one hand-annotated query set (≥ 50 queries) exists and has been scored.

### 6.1 Build order *(planned 2026-11-27)*

M3 has two halves that don't depend on each other: the **UI track** (WS-H API → WS-I frontend + WS-J annotation) and the **breadth track** (WS-K chunkers, WS-L retrieval, WS-M datasets). Breadth work only produces more runs, and the UI shows any run, so the two tracks run side by side.

```mermaid
flowchart LR
  S0[Step 0: git + CI] --> S1[Step 1: API contract frozen<br/>openapi.json + mock]
  S1 --> H[WS-H API implementation]
  S1 --> I[WS-I frontend on the mock]
  S1 --> J[WS-J annotation backend + UI]
  S0 --> K[WS-K chunkers]
  S0 --> L[WS-L hybrid + late interaction]
  S0 --> M[WS-M datasets]
  H & I --> P[Playground + dashboard on the real API]
  J --> A[Hand-annotate ≥ 50 queries]
  A & P & K & L & M --> X[M3 exit]
```

| Step | What | Why first / depends on |
|---|---|---|
| **0. Repo** | `git init`, first commit, push to a GitHub remote; first GitHub Actions run (closes the M0 "CI green" item) | Parallel workstreams run in separate git worktrees (§1), which needs a repository. The project isn't one yet |
| **1. API contract** | Pydantic models for every resource (§6.2), FastAPI routes that return fixtures, `web/openapi.json` checked in, generated TypeScript types, a mock server | §6's WS-H criterion: the schema is frozen first so WS-I and WS-J can start on the mock. A test fails if the generated schema drifts from `openapi.json` |
| **2a. WS-H** | Real handlers on the DB, blob store and report data layer; playground pipeline session | Step 1 |
| **2b. WS-I** | App shell, run browser, results dashboard, then playground | Step 1 (mock); real API when 2a lands |
| **2c. WS-J** | Hand-labeled query sets, region/span gold, dataset export | Step 1 |
| **2d. WS-K / WS-L / WS-M** | Breadth (table above) | Step 0 only. Results land in runs the UI already shows |
| **3. Annotation set** | ≥ 50 hand-labeled queries with region gold, then scored with the Phase 1 pipelines | WS-J. **A person has to do the labeling**: at ~2–4 min a query, about 2–3 hours |

> **Status (2026-11-27):** Step 0 done (local git only; GitHub and CI deferred by the user). The read-only half of the UI track is up: `mmrag serve` serves `/api/meta`, `/api/experiments`, `/api/runs`, `/api/runs/{id}`, `/api/runs/{id}/queries[/{query_id}]`, `/api/blobs/{sha256}` (with `?w=` thumbnails) and `/api/report.md`, plus a dashboard, run browser and per-query results view with gold-box overlays (`web/`). With one builder, the read routes were implemented directly against the DB instead of a mock first; `web/openapi.json` is still the frozen contract (a unit test fails on drift), and Prism mocking remains the plan for when the UI and API are built in parallel. **Annotation (WS-J), 2026-11-27:** `/annotate` creates `hand_labeled` query sets inside an ingested dataset (sharing its pages), adds/edits/deletes queries, finds pages by full-text search (stored `page.text_tsv` + GIN index, migration 0002; ~30 ms on finance_en), and labels evidence as boxes drawn on the page, a selected char span, or the whole page, graded 1–3, one `gold_evidence` row per (query, page) with boxes as a union. Benchmark sets are read-only. Export (`mmrag annotate export`, or the UI button) writes a contract-v1 dataset; the round trip export → `dataset validate` → re-ingest gives identical gold (`tests/integration/test_annotation.py`). Inter-annotator unions: a second annotator's boxes on the same page are merged into that row, but the row keeps one `annotator` value (the last saver). **Scoring a hand-labeled set:** an experiment's optional `query_set: <slug>` runs every config against that set instead of the dataset's benchmark set; it's part of the run hash only when set (existing hashes unchanged), recorded in run metadata and axes, and the dashboard charts each (dataset, query set) separately. A missing set fails the plan with exit 2. Not started: dataset browsing, run compare, structured report JSON, bundles, playground.

> **Playground (WS-H/WS-I), 2026-12-01:** `/playground` is up. A playground pipeline is the config of a completed run, so every index it needs already exists and the playground never builds one: `GET /api/playground/pipelines?dataset=` lists the distinct pipelines of completed runs (runs that differ only in query set or latency protocol are merged; the latest run represents them, `run_ids` lists all), with nDCG@10, whether models are warm, and `supported: false` plus a reason for retrievers the session can't build yet (anything but `bm25`/`dense`, or a missing API key). `POST /api/playground/query` takes `{pipeline: <run id>, query | query_id, k, candidate_k?}` and returns the run-query shape (results per stage with spans, page images and relevance; gold) plus `first_stage_rank` on reranked results, `timings_ms` (embed_query, search, rerank, total), `model_load_ms` and what this call loaded. Gold and relevance appear when the text matches a dataset query exactly (or with `query_id`). `GET /api/playground/queries?dataset=&q=` searches dataset queries for the picker. This replaces the planned `/api/playground/options`: picking from completed runs avoids offering combinations that have no index. The session (`mmrag/playground/session.py`, not `run/session.py`, so it stays out of the executor) goes through the `Resolver`, keeps one embedder and one reranker loaded plus up to 4 retrievers, serializes queries with a lock, and writes no rows. `create_app(resolver=...)` lets the tests use `FakeResolver`. Overhead benchmark (§6.3, 50 queries on tiny_mm, fakes): ~2 ms p50. Limits: the embedder is rebuilt from the run's model slug plus the `dtype` recorded in the embedding set's build stats; other embedder params aren't stored on the run and use their defaults.

> **UI polish + Compare (2026-12-01):** One visual system across every view: IBM Plex Sans/Condensed, self-hosted through `@fontsource` so the wheel works offline; a cool-grey "light table" with paper surfaces; cyanotype blue as the only interactive color; and gold evidence drawn as a highlighter swipe (`.page svg .gold`). Light and dark palettes are tuned separately. A pipeline always renders as its stages, chunker › first stage › reranker (`components/Pipeline.tsx`), so hybrid runs read as `hybrid embeddinggemma-2 image d768 + bm25`. Run metrics sit in one ruled strip. Thumbnails reserve a 3:4 box until they load (`aspect-ratio: auto 3 / 4`), so the grid doesn't jump. Every view fits at 375 px without horizontal scrolling. **`/compare?a=&b=`** pairs two runs on the same query set: per-query nDCG@10 deltas, the mean with a seeded 4,000-resample bootstrap 95% interval, wins/ties/losses, a sorted delta chart and the 25 largest differences. It is computed client-side from `/api/runs/{id}/queries`; the planned `/api/runs/compare` route with Jaccard@k is still open. The runs table picks two runs for it. **Speed:** `/api/runs` took 3–16 s at 222 runs, because the run-level metric rows had no index matching the filter. Migration `0003` adds a partial index `ix_run_metric_aggregate (run_id, metric) WHERE query_id IS NULL`, which brings it to 0.25 s. The SPA shell is served with `Cache-Control: no-cache` and the hashed assets as `immutable`, so a rebuilt UI shows up on the next load.

> **WS-L hybrid (2026-12-01):** `retrievers: [{hybrid: {k: 60, depth: N, bm25_mode: text, weights: {dense: 1, bm25: 1}}}]` runs Reciprocal Rank Fusion (`mmrag.index.hybrid`: score = Σ w / (k + rank), each side retrieves `depth`, default `candidate_k`; ties broken by chunk id). Pairing rule: every dense (embedder, mode, dim) config of the `embedders` axis × each `bm25_mode`, on the same chunk set; exclude rules see `retriever: hybrid`, the dense side's `mode`/`dim`/`truncated`, and `bm25_mode`. Both sides hash exactly as the plain `dense`/`bm25` configs do, so the embedding set and lexical index are reused, never rebuilt; the run's index identity hashes both plus the fusion params, which also go into the pipeline hash. bm25/dense run hashes are unchanged (pinned in `tests/unit/test_run_hybrid.py`; `phase1.yaml --dry-run` still shows its 93 runs complete). The `run` row records both `embedding_set_id` and `lexical_index_id`; `search` timing covers both lookups plus fusion (no sub-stages: `run_timing.stage` is constrained, so no migration). The success criterion is met: `tests/unit/test_index_hybrid.py` checks a hand-computed RRF case, and the fake end-to-end run checks every query's hybrid list equals the RRF of the stored dense and BM25 lists. `experiments/phase2-hybrid.yaml` (embeddinggemma-2 image/text/caption d768 + BM25 text on page_image, plain and depth-100 RRF, with/without bge-reranker-v2-m3) plans 30 runs with all 16 artifacts cached.

> **Phase 2 hybrid results (2026-12-01, runs 193–222; 18 no-reranker configs on the M-series Mac, the 12 bge configs on a Modal A10).** nDCG@10, page policy, full benchmark query sets, page_image, embeddinggemma-2 d768, candidate_k 20; baselines are the `phase1-core` runs (not the latency-suite reruns, which use another protocol). Paired bootstrap of per-query deltas, 10k resamples, 95% CI.
>
> | dataset | dense img / txt / cap | BM25 | **hybrid** img / txt / cap | dense+bge img / txt | BM25+bge | **hybrid+bge** img / txt |
> |---|---|---|---|---|---|---|
> | finance_en | .445 / .527 / .543 | .467 | .502 / .556 / .558 | .517 / .548 | .537 | .560 / .561 |
> | industrial | .371 / .387 / .403 | .428 | .443 / .454 / .464 | .443 / .453 | .470 | .477 / .479 |
> | pharma | .529 / .554 / .596 | .543 | .581 / .598 / .613 | .593 / .601 | .591 | .610 / .609 |
>
> - Without a reranker, hybrid beats its dense side in every pairing and BM25 in most (14 of 18 comparisons significant). The image pairing gains most (+0.05 to +0.07), since BM25 covers exactly what image embeddings miss. Caption-dense is already close to hybrid on finance and pharma (+0.016, +0.017, not significant).
> - With bge-reranker-v2-m3, hybrid still wins, but by less: +0.017 to +0.043 over dense+bge for the image pairing (all significant), +0.008 to +0.026 for text (significant on finance and industrial), and +0.006 to +0.023 over BM25+bge (significant on finance and pharma, not on industrial).
> - Hybrid-caption **without** a reranker (.558 / .464 / .613) matches or beats every reranked pipeline except industrial (hybrid+bge .479). bge costs ~79 min per full run on MPS, so hybrid-caption is the cost-effective default here.
> - `depth: 100` (fusing deeper lists) never helps: within ±0.013 without the reranker and 0 to −0.007 with it. Keep `depth` = `candidate_k`.

### 6.2 API contract (Step 1)

All routes under `/api`, JSON unless noted. The frontend is served from `/` by the same process (§4 runtime layout). Read-only routes come first, since the dashboard and run browser need nothing else.

| Area | Route | Returns / does | Built on |
|---|---|---|---|
| Meta | `GET /api/meta` | Package and contract versions, hardware fingerprint, device (mps/cuda/cpu), which API keys are present (names only) | `core/hardware`, `core/settings` |
| Datasets | `GET /api/datasets` · `GET /api/datasets/{slug}` | Datasets, versions, page/document counts, query sets, chunk sets, embedding sets, lexical indexes | `datasets/store`, schema |
| | `GET /api/datasets/{slug}/queries?query_set=&tag=&q=&offset=&limit=` | Queries with tags and gold Locators | `query`, `gold_evidence` |
| | `GET /api/datasets/{slug}/pages/{document}/{page_no}` | Page size, canonical text, image blob hash, layout elements | `page`, `element` |
| Blobs | `GET /api/blobs/{sha256}` (image bytes, immutable cache headers) | Page images and crops | `core/blobstore` |
| Runs | `GET /api/runs?experiment=&dataset=&status=&offset=&limit=` · `GET /api/runs/{id}` | Run list and detail (config, protocol, hardware, per-stage p50/p95) | `run/inspect` |
| | `GET /api/runs/{id}/queries/{query_id}` | Retrieve and rerank lists with scores, each chunk's Locators, the query's gold, which results are relevant under the policy, per-stage timings | `run_result`, `chunk_span`, `score/policies` |
| | `GET /api/runs/compare?a=&b=` | Jaccard@k and metric drift | `mmrag runs compare` logic |
| Report | `GET /api/report?experiment=` / `?runs=` / `?bundle=` | Structured report sections (headline, modality, MRL, lift, latency, breakdown, skipped) as JSON, the same numbers as the Markdown report | `export/report`: split `render.py` into data builders + Markdown rendering, so both outputs share one computation |
| Bundles | `GET /api/bundles` | Bundles found under `data/bundles/` (or a configured path), for the dashboard to load without a DB | `export/reader` |
| Playground | `GET /api/playground/options?dataset=` | Valid choices: chunk sets, embedding sets (mode/dim), lexical indexes, rerankers and input modes, with which ones need keys | registry, schema |
| | `POST /api/playground/query` | Body: dataset, query text (or `query_id` for gold overlays), first stage, reranker, `candidate_k`, `k`. Returns the same shape as a run query, plus model-load time on first use | New `run/session.py`: a public wrapper over the executor's `prepare`/`_load_components`/`_once`, keeping warm models in memory |
| Annotation | `POST /api/annotation/query-sets` · `POST …/{id}/queries` · `PATCH /api/annotation/queries/{id}` | Create a `hand_labeled` query set, add queries (text, tags, optional reference answer) | `query_set`, `query` |
| | `PUT /api/annotation/queries/{id}/evidence` | Replace a query's gold: one row per (query, page) with a union of boxes and/or a char span, a grade, the annotator | `gold_evidence` (Locator, §5) |
| | `GET /api/annotation/query-sets/{id}/export` | A contract-conforming dataset (Parquet/zip) that `mmrag dataset validate` accepts | `datasets/parquet`, `datasets/validate` |

**Contract rules**
- The Locator (`DESIGN.md` §5) is one shared schema type, used by chunks, gold and annotation input. Boxes are normalized `[x0, y0, x1, y1]` on 0–1.
- List routes are paginated (`offset`, `limit`, `total`). Errors use one envelope: `{error: {code, message, detail}}`.
- The playground never writes `run`, `run_result` or `run_timing` rows. Playground queries are ad hoc, not benchmark runs.
- Long operations (model load on the first playground query) answer normally but report `model_load_ms`. No background job system in M3.
- `openapi.json` is generated from the FastAPI app and checked in. A unit test regenerates it and fails on any difference. A schema change means updating the file in the same change.

### 6.3 Technical defaults

| Topic | Default | Rationale |
|---|---|---|
| Server deps | `fastapi`, `uvicorn[standard]` in the main dependencies; `mmrag serve [--host --port --reload]` | Small, and the API is part of the product. Local models stay in the `local` group: without them the playground offers only BM25 and API models |
| Frontend | `web/`: React + TypeScript + Vite, Observable Plot, TanStack Query, React Router. Types generated from `openapi.json` with `openapi-typescript` | As in `DESIGN.md` §4. Generated types make a contract drift a compile error |
| Mock | Prism serving `openapi.json` examples (`npm run mock`); examples come from `tiny_mm` responses captured by a script | WS-I can work before WS-H has a DB-backed handler |
| Shipping the UI | `npm run build` writes into `src/mmrag/api/static/`, included in the wheel; `mmrag serve` serves it | `uv sync` users never need Node (§6 WS-I) |
| Images | Served from the blob store by hash with `Cache-Control: immutable`; overlays drawn in SVG over the image from normalized boxes | Content addressing makes caching safe; normalized boxes don't depend on display size |
| Tests | API: integration tests with FastAPI's `TestClient` on the `tiny_mm` DB (new `api` test module; the existing `api` *tier* name means "needs keys", so these are `integration`). Frontend: Vitest for components, one Playwright smoke test per view against the mock in CI | Covers WS-H's "all endpoints have integration tests" |
| Playground overhead | Benchmark test: p50 of `POST /api/playground/query` minus p50 of the same `session` call in-process, 50 queries on `tiny_mm` with fakes, must be < 50 ms | WS-H criterion, measured the same way every time |
| Auth | None; binds to `127.0.0.1` by default | Local single-user tool. `--host 0.0.0.0` prints a warning |

### 6.4 Decisions needed before Step 3
1. **Annotation corpus and annotator.** Proposal: 50 queries on `vidore_v3_finance_en` (it has the strongest Phase 1 results to compare against), labeled with region boxes by the project owner. The milestone exit needs ≥ 50.
2. **Breadth priority.** Proposal: WS-L hybrid (RRF) first (cheap, no new models), then ColPali/ColQwen (needs model downloads and a long `embedding_multi` build, so the GPU route from Phase 1 applies), then WS-K chunkers, then WS-M datasets.

---

## 7. M4: Graph RAG + end-to-end eval *(Phase 3)*

| Workstream | Scope | Success requirements |
|---|---|---|
| **WS-N Graph RAG** | `graph_build` (LLM entity/relation extraction over text/captions), `graph` retriever (e.g., a LightRAG-style local/global search), multi-hop dataset (MuSiQue or HotpotQA) through the `beir`-style adapter | Graph build is resumable and its cost is recorded. On the multi-hop set, graph retrieval is reported against dense/hybrid with CIs. Build cost (time, tokens) appears next to quality in the report |
| **WS-O E2E eval** | Generator slot, answer scoring against hand-built `reference_answer` (exact/numeric match + LLM judge with a pinned rubric) | The judge agrees with a human-labeled sample (≥ 100 answers) at ≥ 85%. E2E results are linked to the retrieval run they used |

---

## 8. M5: Extensions *(Phase 4)*
Audio/video (time-based locators), quantization (`halfvec`, binary), cross-lingual ViDoRe runs, a community leaderboard built from submitted bundles. Success criteria will be defined when this milestone is planned.

**Video track (scoped 2026-11-19, deferred here by user decision).** Goal: measure how well EmbeddingGemma 2 finds the *segment* of a video that answers a query. Its model card reports only an MMEB-V2 video average (50.67 Hit@1) and makes no segment-level claim.
- **Data:** MMEB-V2 moment retrieval (`TIGER-Lab/MMEB-V2`: QVHighlights, Charades-STA, MomentSeeker; pre-extracted frames, Apache-2.0) as the anchor against Google's number, then QVHighlights for real in-corpus segment search (clips via `yt-dlp`, not redistributable; check the annotation license first).
- **Chunking:** fixed time windows with overlap (10/20/30 s as a chunking axis). Each window fits EmbeddingGemma 2's budget (~58 frames at 1 fps, 140 tokens/frame).
- **Pipelines:** native clip embedding · per-frame image embedding with max-pool per window · ASR transcript + text embedder · frame captions + text embedder · d1-2B rerank of the top-20 windows.
- **Scoring:** a `temporal` relevance policy (window credited when temporal IoU/coverage with the gold `t_start_ms`/`t_end_ms` ≥ 0.5), plus boundary error; latency per window per mode.
- **Schema:** add a `video` chunk modality; `t_start_ms`/`t_end_ms` already exist on every locator.

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Muse quota or throughput makes Phase 1 captioning slow | Delays caption-based results | Start captioning early (WS-D first). Quota-aware pausing. OCR-text and image results don't depend on captions. Other captioner kinds available as a fallback |
| d1-2B `trust_remote_code` / llama.cpp compatibility | Reranker unavailable or unsafe | Pin and review the revision. Two runtimes. Contract kit catches regressions |
| MPS nondeterminism | Flaky reproduction checks | Tolerance-based determinism rules (M2). Exact checks only for rescoring and bundles |
| Hugging Face dataset viewer API outages (seen 2026-11-19) | Flaky loaders and tests | Adapters read Hub Parquet files directly. Fixtures for all tests. Cache downloads by revision |
| Interface changes after M0 | Parallel workstreams diverge | Interfaces frozen at M0. Any change needs a contract-kit update and a note in the Decisions log |
| Scope creep into Phase 2 during Phase 1 | Phase 1 never finishes | M2 exit criteria are the only gate. Phase 2 items go in the backlog |
