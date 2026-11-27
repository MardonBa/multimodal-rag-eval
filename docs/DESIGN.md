# Multimodal RAG Eval — Design

> **Status:** Draft v0.1 · **Last updated:** 2026-11-19
> This document is the source of truth for architecture, data model, and evaluation methodology.
> Change this doc first, then the code. Record notable changes in the [Decisions log](#12-decisions-log).

---

## 1. Purpose & scope

A **public, locally runnable benchmarking tool** that measures **retrieval quality** and **latency** of multimodal RAG pipelines, with emphasis on natively multimodal embedders (EmbeddingGemma 2) versus text-proxy approaches (caption/OCR + text embedder).

| | |
|---|---|
| **In scope now** | Retrieval quality vs. ground truth, per-stage query latency, ingestion time and cost, embedding-dimension sweeps, reranking |
| **Later** | End-to-end answer evaluation against hand-built ground truth, graph RAG, audio/video |
| **Non-goals** | Production RAG serving, ANN index tuning, hosted leaderboard (initially) |

## 2. Principles

1. **Every experiment is a combination of swappable parts.** Each part's configuration is hashed, and the same hash reuses the cached output instead of rebuilding it.
2. **Ground truth doesn't depend on how documents are chunked.** Gold evidence is identified by *source location*, never by chunk ID, so any chunker can be scored against the same labels.
3. **Use exact (brute-force) search.** The benchmark measures embedders and pipelines, not approximate-nearest-neighbor (ANN) approximation error.
4. **Time every stage separately and record where it ran:** which hardware, and whether locally or through an API.
5. **Clone and run.** `git clone` → `docker compose up` → CLI. API-backed models are optional and enabled with keys.
6. **Results can be shared.** Runs export to Parquet with full configuration and environment metadata.
7. **Results can be rescored.** Metrics are computed from stored rankings, so changing a relevance policy or metric never needs a re-run.

## 3. Experiment space

One experiment = one choice per slot.

| Slot | Phase 1 options | Later |
|---|---|---|
| **Dataset / query set** | ViDoRe V3 (3 English public corpora), SciFact (text control). See §3.1 | More ViDoRe V3 corpora, slides, long docs, multi-hop, hand-labeled |
| **Chunker** | `page_image`, `fixed_tokens` | `recursive`, `semantic`, `layout_element` |
| **Input mode** (what gets embedded) | `image`, `text` (native/OCR), `caption`, `text+caption` | interleaved text+image |
| **Embedder** | EmbeddingGemma 2 (local), OpenAI text-embedding-3 (API) | Cohere/Voyage/Jina multimodal, ColPali/ColQwen (multi-vector) |
| **Dimension** | Native + Matryoshka (MRL) truncations | Quantization (halfvec, binary) |
| **Retriever** | `bm25`, `dense` | `hybrid` (RRF), `late_interaction`, `graph` |
| **Reranker** | `none`, **Jev** (TypeSafe AI, API), **Liquid d1-2B** (open, local, text+image), `bge-reranker-v2-m3` baseline. All top-20 → top-k | VLM pointwise, LLM listwise |
| **Generator** | — (retrieval only) | Fixed LLM for e2e eval |

**Reranker kinds.** The reranker slot is defined by *how* candidates are scored, so new models plug in without schema changes:

| Kind | Scores | Input | Examples |
|---|---|---|---|
| `decision` | Pointwise relevance probability (0–1) | text, or text+image if the model is multimodal | Jev (API), Liquid `LiquidAI/d1-2B` (local, text+image) |
| `cross_encoder` | Pointwise score | text | **`BAAI/bge-reranker-v2-m3`** (default baseline: multilingual for the French corpora later, Apache-2.0, runs on MPS) |
| `vlm_pointwise` | P("yes") from a VLM prompted *"Is this page relevant to the query?"* | text + image | Any open VLM (e.g., LFM2.5-VL, Qwen-VL) |
| `late_interaction` | MaxSim over the candidates only | text or image | LFM2.5-ColBERT, ColPali/ColQwen |

`reranker_params`: `candidate_k` (default 20), `input_mode` (`text` / `caption` / `image` / `text+image`), `concurrency`, `prompt_version` (for decision/VLM kinds).

**Notes on Jev**
- **Hosted API**, requires a key. Reachable directly, via OpenRouter, or via LiteLLM (preview as of 2026-11).
- Scores each (query, passage) pair **independently**. Candidates are scored in parallel, so `concurrency` must be recorded because it drives latency.
- Only text input is documented, so **image chunks are reranked through their caption/OCR text**.
- **Interface (researched 2026-11-19):** Jev is a decision model with the same typed-question interface as d1 (`state` + `questions`; a `noul` question returns P(yes) in [0,1] plus `confidence`), not a documents-list reranker. Reranking = one `noul` relevance question per candidate, the same `relevance_v1` template used for d1. Routes: TypeSafe native (`TYPESAFE_API_KEY`, optional `TYPESAFE_ENDPOINT`; models `jev-1.14.0` / `jev-latest`; raw HTTP path unverified) and OpenRouter `POST /api/v1/systemone` (`typesafe/jev-1.13`, verified). OpenRouter also accepts image `assets`, so an image input mode may be possible later.
- **Reference anchor:** LiteLLM's Jev benchmark (docs.litellm.ai/blog/jevrank, preview, Oct 2026): SciFact, 300 test queries, first stage `bm25s` 0.3.13 (lucene, k1 = 1.5, b = 0.75, stemmed, title+abstract; BM25 nDCG@10 = 0.686), 20 candidates → Jev 1.13.0 nDCG@10 = **0.768**.
- **Comparison this enables:** reranking the same page with text only (`caption` input) vs. with the image itself (`image` input) on a multimodal open decision model or VLM.

**Liquid d1-2B as a reranker** (decision model: one forward pass, no generated tokens; 1.92B params, built on LFM3-VL-2B, text + image + video input; verified against the model cards 2026-11-19)

*Approach: pointwise yes/no, batched.* Each of the top-20 candidates gets the same yes/no relevance question. All 20 go to d1 in **one packed batch**. Score = P(yes); sort and keep the top-k. Ties are broken by retrieval rank.

*Why not one multiple-choice question over all 20 candidates?* That would put every candidate in a single input: 20 page images in one context. It would also add position bias and return one probability distribution where candidates compete for probability mass, rather than a calibrated score per document. Pointwise scoring is parallel, independent of candidate count, and calibrated, and it matches how Jev scores, so the two rerankers can be compared directly.

**d1 interface** (from the model card): `system_one(state, questions, media=None)` / `system_one_batch(...)` for many requests in one call (the Transformers API calls the image argument `media`; the llama.cpp endpoint calls it `images`). Questions are typed: `noul` (yes/no → `noul` = P(yes)), `choice`, or `score` (2–10 ordered levels → expected `score` + `probabilities`).

**Relevance question `relevance_v1`** (versioned like caption prompts):
```json
{"relevant": {
  "type": "noul",
  "instructions": "Does this document contain information that answers or directly helps answer the query?",
  "criteria": {
    "true":  "The document contains facts, data, tables, or figures needed to answer the query.",
    "false": "The document is off-topic, or only mentions related terms without helping answer the query."
  }}}
```
| `input_mode` | `state` | `media` / `images` |
|---|---|---|
| `text` / `caption` | `{"query": q, "document": chunk_text}` | — |
| `image` | `{"query": q}` | `[page_image]` |
| `text+image` | `{"query": q, "document": chunk_text}` | `[page_image]` |

**Graded variant `relevance_graded_v1`** (experiment axis): a `score` question with 4 levels (*irrelevant* / *related but doesn't answer* / *partially answers* / *fully answers*). Score = the expected level. It mirrors ViDoRe's graded qrels; binary vs. graded is a cheap comparison.

**Runtime**
- **Default: Transformers in-process** (`AutoModel.from_pretrained("LiquidAI/d1-2B", trust_remote_code=True, dtype=bfloat16, revision=<pinned SHA>)`) on MPS/CUDA/CPU, using `system_one_batch`. `trust_remote_code` runs the repo's code, so the revision is **always pinned** to a reviewed commit. Liquid reports 18.6 ms for one question and 109 decisions/s batched on an M5 Pro (MPS, bf16, after `model.compile()`), so 20 text candidates should take roughly 0.2 s. Images will be slower; to be measured.
- **Alternative: llama.cpp** `llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 -b 8192 -ub 8192` → `POST /v1/systemone` (`state`, `questions`, `images` as base64 data URIs; supports `noul`, `choice`, `score`). `-b`/`-ub` must hold a state plus its media: an image may use at most half of `-ub`, so 8192 gives the full 4,096-token image budget. This is a separate `model` registry entry (different quantization and numerics), and the llama.cpp build must be pinned.
- **Warm-up matters:** the first call with a new input shape pays a compile/kernel-selection cost, so the latency protocol's warm-up must cover the shapes used (20 candidates in each input mode).
- `reranker_params` records `batch_mode` (`packed` for d1 vs. `concurrent` for Jev), because local batching and parallel network calls have very different latency profiles.

**Scope:** d1-2B only; d1-3B, d1-omni-600M and d1-Omni-2B are out of scope. Liquid's card has d1-2B ahead of d1-3B on average (70.2 vs. 65.4 on the public suite) despite being smaller. **License:** model tag `lfm1.0` (LFM Open License); recorded in the registry.

### 3.1 Dataset selection *(Phase 1 confirmed 2026-11-19: ViDoRe V3 + SciFact)*

**Selection criteria**
1. **Shaped for retrieval:** a corpus, queries, and relevance labels across the whole corpus. Single-image VQA sets (DocVQA, ChartQA, InfographicVQA) hand the model the right page, so turning them into retrieval tasks means pooling pages and risks unlabeled relevant pages (false negatives).
2. **Evidence granularity:** page-level labels support only the `page` relevance policy. Bounding boxes also support `region`.
3. **Visual dependence:** if the answers can be read from OCR text, native multimodal embedding has nothing to win. Prefer sets with tables, charts, and diagrams, and tag queries by modality.
4. **Realistic corpus size:** large enough to contain hard distractors. Never subsample a corpus, because fewer distractors inflate scores; subsample queries or whole corpora instead.
5. **License** that allows download-and-evaluate.
6. **Contamination risk:** public benchmarks can leak into model training data. Hand-labeled and held-out sets help counter this.

**Candidates**
| Kind of work | Dataset | Labels | Status |
|---|---|---|---|
| Finance reports (tables, financials) | ViDoRe V3: U.S. annual reports | Graded pages + bbox + answers + query types | **Phase 1** |
| Technical manuals (diagrams, procedures) | ViDoRe V3: USAF technical orders | same | **Phase 1** |
| Regulatory / pharma | ViDoRe V3: FDA reports | same | **Phase 1** |
| Text-only control | BEIR: SciFact | Doc-level qrels | **Phase 1** (also the set used in LiteLLM's Jev benchmark) |
| Education / textbooks | ViDoRe V3: CS textbooks | same as ViDoRe | Phase 2 |
| HR / policy | ViDoRe V3: EU HR reports | same as ViDoRe | Phase 2 |
| Multilingual (FR) | ViDoRe V3: FR finance, energy, physics | same as ViDoRe | Phase 2+ (cross-lingual axis) |
| Slide decks | SlideVQA | Verify | Phase 2 |
| Long documents, layout-level | MMDocIR / MMLongBench-Doc | Verify | Phase 2 |
| Multi-hop (for graph RAG) | MuSiQue / HotpotQA | Supporting passages | Phase 3 |
| Hand-labeled | Own corpus via annotation UI | Region/span + answers | Phase 2–3 |
| **Bring your own** | Any Hugging Face dataset or local Parquet that meets the contract (§3.2) | Per contract | **Phase 1** |

### 3.2 Dataset contract (bring your own dataset)

Every dataset enters the system through **one canonical contract**. Built-in datasets are just instances of it: ViDoRe V3 and SciFact load through format adapters (below), exactly like user datasets. The contract is versioned (`contract_version: 1`).

**Sources:** `hf://<org>/<name>[@revision]` or a local directory of Parquet files. The revision resolves to a Hugging Face commit SHA, which becomes `dataset.version`.

**Security:** only Parquet/Arrow data files are read. Dataset loading scripts are never executed (no `trust_remote_code`).

#### Required tables (Hugging Face configs or Parquet files)

**`corpus`**: one row per retrievable unit (a page or a text passage)
| Column | Type | Req | Notes |
|---|---|---|---|
| `corpus_id` | string | ✓ | Unique |
| `text` | string | ◐ | At least one of `text` / `image` |
| `image` | HF `Image` | ◐ | Page render |
| `doc_id` | string | | Groups pages into documents. Defaults to `corpus_id` |
| `page_no` | int | | 1-based. Required if `doc_id` groups multiple rows |
| `title` | string | | |
| `metadata` | struct/JSON | | Passed through |

**`queries`**
| Column | Type | Req | Notes |
|---|---|---|---|
| `query_id` | string | ✓ | Unique |
| `text` | string | ◐ | At least one of `text` / `image` |
| `image` | HF `Image` | ◐ | Image queries |
| `answer` | string | | Reference answer (for later e2e eval) |
| `tags` | list[string] | | e.g., `table`, `chart`, `multi_hop` → `query.tags` |
| `language` | string | | BCP-47 |

**`qrels`**: one row per (query, evidence)
| Column | Type | Req | Notes |
|---|---|---|---|
| `query_id`, `corpus_id` | string | ✓ | Must resolve to existing rows |
| `score` | int | ✓ | Relevance grade ≥ 1. Rows with 0 are ignored |
| `bboxes` | list[list[float] (4)] | | Evidence regions on the page, `[x0,y0,x1,y1]` normalized 0–1 → `region` granularity. Multiple boxes are treated as a **union** (e.g., several annotators, or evidence split across a page) |
| `char_start`, `char_end` | int | | Offsets into `corpus.text` → `span` granularity |

#### Dataset-level metadata (dataset card YAML, `mmrag:` key)
`contract_version`, `work_type`, `license` (required), `modalities`, `description`, optional `bbox_format` (`xyxy_norm` default, `xyxy_px`, `xywh_px` → normalized on load).

#### Adapters and column mapping
- **Format adapters** convert well-known formats without re-uploading: `beir` (MTEB/BEIR `corpus`/`queries`/`qrels`, used for SciFact) and `vidore_v3`.

**`vidore_v3` adapter** (Hugging Face IDs: `vidore/vidore_v3_{finance_en, industrial, pharmaceuticals, computer_science, hr, energy, physics, finance_fr}`. Phase 1 uses the first three.)
| Source | → Contract | Notes |
|---|---|---|
| `corpus.corpus_id` (int), `image`, `doc_id`, `page_number_in_doc` | `corpus_id` (cast to str), `image`, `doc_id`, `page_no` | **`page_number_in_doc` is 0-based** (verified) → `page_no = page_number_in_doc + 1` |
| `corpus.markdown` | `text` | OCR text provided by the dataset → `page.canonical_text`. **The default text proxy, no captioning needed** |
| `queries.query`, `answer`, `query_types`, `language` | `text`, `answer`, `tags`, `language` | `query_format` and `content_type` are also added to `tags` |
| `qrels.score` | `score` | **Inverted scale:** 1 = critically relevant > 2 = fully relevant. Map **1 → grade 2, 2 → grade 1** |
| `qrels.bounding_boxes` | `bboxes` | **Verified on all 8 corpora (every qrel row, 2026-11-19).** Format: list of `{annotator, x1, y1, x2, y2}`, **pixel xyxy** in page-image coordinates. 0 out-of-bounds, 0 negative. Normalize by **each page's own** width/height: page sizes vary within corpora (industrial 7 sizes, pharmaceuticals 7 including landscape slides, finance_fr 109). Overlapping boxes from different annotators → kept as a union; `annotator` goes in `gold_evidence.note` metadata |
| *(degenerate boxes)* | dropped | 84 box rows (≈14 unique boxes, repeated across translated queries) have **zero width or height**: accidental clicks, none swapped. Drop them. A qrel left with no valid boxes becomes page-level gold |
| *(qrels without boxes)* | page-level gold | 30 qrel rows (industrial 6, pharmaceuticals 6, HR 18) → `region` policy falls back to the page |
| *(tiny boxes)* | kept | ~620 boxes cover <0.1% of the page (e.g., a single figure or number). Legitimate; the coverage-based region policy handles them correctly |
| `documents_metadata.license` | `document.metadata.license` | Annotations are CC BY 4.0; documents keep their publishers' licenses |

**Query languages:** the `queries` config includes translations into 6 languages (e.g., `finance_en` has 1.85k rows vs. 309 originals), and **qrels are repeated for each translated query ID** (finance_en: 8,766 qrel rows). **Default: keep only queries in the corpus language** (and their qrels). Cross-lingual retrieval is an opt-in filter (`--query-lang`).

**Source PDFs:** every ViDoRe V3 repo also ships the original PDFs (`pdfs/`). Phase 1 uses the provided page images + `markdown`. The PDFs enable later options: native PDF text extraction as an alternative `text_source`, re-rendering at other resolutions, and layout parsing for `layout_element` chunking.

**Corpus sizes (pages):** finance_en 2,942 · industrial 5,244 · pharmaceuticals 2,313 → **Phase 1 total 10,499**. Others: computer_science 1,360 · hr 1,110 · energy 2,225 · physics 1,674 · finance_fr 2,384.
- **Column mapping** handles datasets that nearly fit: `--map corpus_id=_id --map text=content`, or a `mapping.yaml` next to the dataset.

#### Validation: `mmrag dataset validate <source>`
Run before any ingest. **Fails** on: missing required columns, duplicate IDs, dangling qrels, out-of-range bboxes, images that can't be decoded, missing license. **Warns** on: queries with no qrels, corpus < 500 units (too few distractors), a high share of the corpus appearing in qrels (few true distractors), and text-only corpora (native-image comparisons won't apply). Prints a summary card: counts, modalities, label granularity, tag distribution.

#### Mapping to the internal schema
`corpus` row → `document` (by `doc_id`) + `page`. `corpus.text` → `page.canonical_text`. `queries` → `query`. `qrels` → `gold_evidence`: the locator is the page, plus `bboxes` / char span if present. `grade = score` unless the adapter remaps it (ViDoRe V3 inverts it).

### 3.3 Captioning providers

**Why captions exist.** Several parts of the pipeline only read text: OpenAI embeddings, BM25, Jev, `bge-reranker-v2-m3`, and EmbeddingGemma 2 in text mode. To include an image page in those pipelines, it needs a **text stand-in**. There are two kinds:
1. **OCR text** (what is literally written on the page). ViDoRe V3 ships this as `markdown`, so **Phase 1 doesn't depend on captioning**.
2. **VLM captions** (a model's description of the page, including chart trends, diagram structure, and figure content that OCR misses).

So captioning is **optional**. It's needed for (a) image-only datasets with no text, and (b) the experiment *"does a VLM description close the gap between OCR text and native image embedding?"*, which is the core of the native-vs-proxy comparison. `input_mode` values: `text` (OCR/native), `caption`, `text+caption`, `image`.

**Default captioner: Muse**, via the `cli` adapter with the `dense` prompt. Reference captions are **generated once and published as a `precomputed` caption set** (a Hugging Face dataset keyed by `corpus_id` and dataset revision). Reproducing published results then uses those frozen captions, which removes the subscription CLI's model-drift problem.

Captions (and other enrichments) are produced by a **pluggable captioner**. Every caption is cached in `enrichment`, keyed by `(target, captioner config_hash)`, so runs are resumable and each page is captioned once per configuration.

| Kind | Examples | Notes |
|---|---|---|
| `api` | Anthropic, OpenAI, Gemini, any OpenAI-compatible endpoint | Usage and cost recorded. Concurrency and rate-limit settings |
| `local` | In-process transformers VLM (e.g., LFM2.5-VL, Qwen-VL), or a local OpenAI-compatible server (Ollama, LM Studio, vLLM) | Free. Throughput recorded |
| `cli` | Headless subscription CLIs: `claude -p`, `gemini`, `codex exec`, others via a **command template** | Uses an existing plan instead of API billing. See caveats below |
| `precomputed` | Import a caption column from a Hugging Face dataset or Parquet file | Lets captions be **shared as artifacts**: others can reuse the exact captions instead of paying to recreate them |

**Muse template (default; tested 2026-11-19 with Muse Code 1.4.24, `muse-spark-1.3`):**
```
cd {empty_temp_dir} && muse exec --preset empty --model muse-spark-1.3 --reasoning-effort low \
  --image {image_path} --prompt-file {prompt_path} \
  --output-schema {schema_path} --json \
  --disable-shell --disable-write --disable-web-tools \
  --no-foreign-personal-context --no-session-log
```
- **No tools:** `--preset empty` + `--disable-*`. Run from an **empty temp directory**, because the workspace root defaults to the current directory and project files shouldn't be in scope.
- `--no-foreign-personal-context`: keeps the user's personal rules and skills out of captions, which would make them unreproducible.
- **Parsing (verified):** stdout is JSONL envelopes. The caption is in the event with `payload_type == "run.terminal.completed"`: `payload.text` is a JSON string `{"caption": ...}` (shaped by `--output-schema`). Usage is in `payload_type == "run.usage"`: `payload.models[].{input_tokens, output_tokens, reasoning_tokens}` plus `payload.allowance.{window, weekly}.used_percent` / `resets_at_ms`. Stderr contains informational `muse:` lines; ignore them.
- `--reasoning-effort`: `none` is rejected by the Meta provider. `minimal` was no faster or cheaper than `low` in testing, so the **default is `low`**.
- **Models available:** `muse-spark-1.3` (default, tested), `muse-spark-1.2`, `muse-ember-1.0`, `muse-wonder-1.0`, `muse-wonder-full-1.0`. Always set explicitly; recorded in the config hash.

**Measured cost profile** (1 finance page, 1700×2200 JPEG, `dense_v1` prompt):
| Setting | Wall time | Input tok | Output tok | Fidelity |
|---|---|---|---|---|
| full-res, `low` | 15 s | 23.8k | 1.3k | Both tables transcribed exactly, footnotes, body summary |
| full-res, `minimal` | 29 s | 23.8k | 0.8k | Same |
| 850×1100, `minimal` | 32 s | 21.0k | 0.9k | Lost a footnote marker (`2022(b)`) |

- **About 21k of the input tokens are fixed per-call overhead** (agent system context, not cached across processes). The image itself is only about 3k. Downscaling saves little and loses detail, so **send full-resolution images**.
- **Throughput:** 15–30 s per call. Phase 1 (≈10.5k pages) needs **parallel workers** (`concurrency`, default 4) to finish in hours rather than days.
- **Quota awareness:** after each call, the captioner reads `allowance.window/weekly.used_percent` from `run.usage`. It **pauses until `resets_at_ms`** when usage passes a threshold (default 90%), then resumes from the enrichment cache. Four test calls didn't move the weekly meter off 4%.
- **Optional `pages_per_call`** (repeatable `--image`, schema `{"captions": [...]}`) spreads the fixed overhead over several pages. The default is 1, because packing pages risks mixing up which caption belongs to which page.

**CLI captioner contract (general):** a command template, e.g. `claude -p "{prompt}" --output-format json` with the image path passed in. Tools are restricted to read-only, there's a per-call timeout, and an output parser (raw text or a JSON field) extracts the caption. The CLI version and model flag are recorded in the config hash.

**CLI caveats** (recorded, not blocked):
- **Model versions drift:** a subscription CLI may silently change models. Record the CLI version and requested model, and treat CLI captions as less reproducible than pinned API/local ones.
- **Rate limits:** plan quotas make large batches slow. Captioning resumes from the enrichment cache.
- **Terms of service:** check each plan's terms for automated batch use. Users take responsibility for their own plan.

**Caption prompts are versioned** templates in the repo, e.g. `brief`, `dense` (describe every table as Markdown and every chart's axes and values). **Caption style is an experiment axis**: how much the text-proxy pipeline improves with denser captions is a key part of the native-vs-proxy comparison.
ViDoRe V3 (2026) has 10 enterprise corpora (8 public, 2 private), about 26k pages, and 3,099 human-verified queries. Each query comes with graded relevant pages, bounding boxes, reference answers, and query-type labels (open-ended, compare-contrast, enumerative, numerical, boolean, extractive, multi-hop). It's integrated into MTEB. Its query types map directly onto `query.tags`, and its reference answers fill `query.reference_answer` for later end-to-end evaluation.

## 4. System architecture

```mermaid
flowchart LR
  subgraph Ingest
    L[Dataset loader] --> P[Pages + canonical text]
    P --> E[Layout elements]
    P --> N[Enrichment: captions / OCR]
  end
  subgraph Build
    P & E & N --> C[Chunker → chunk_set]
    C --> EM[Embedder → embedding_set]
    EM --> T[MRL truncation → derived embedding_sets]
    C --> BM[BM25 → lexical_index]
  end
  subgraph Evaluate
    Q[query_set] --> R[Retriever]
    EM & T & BM --> R
    R --> RR[Reranker]
    RR --> RES[(run_result + run_timing)]
    RES --> S[Scorer → run_metric]
  end
  S --> UI[UI: playground + dashboard]
  S --> X[Parquet export]
```

### Runtime layout

| Component | Where it runs | Notes |
|---|---|---|
| **Postgres + pgvector** | Docker (`docker compose`) | Single store for metadata, vectors, ground truth, runs |
| **Blob store** | Host directory, mounted (`./data/blobs/`) | Content-addressed (`sha256`) page images, crops, source files |
| **Python package + CLI** | Host (managed with `uv`) | Ingestion, building, running, scoring |
| **Local model inference** | Host, in-process (sentence-transformers / transformers) | Uses MPS / CUDA / CPU |
| **API models** | Remote | Opt-in via `.env` keys |
| **API server** | Host (FastAPI) | Same process as local models, so playground queries can use MPS/CUDA. Serves the built frontend |
| **UI** | Browser (React + TypeScript + Vite, charts via Observable Plot) | Prebuilt static assets shipped with the package, so users don't need Node. Views: playground, results dashboard, annotation |

> ⚠️ **Docker on macOS has no GPU access.** Local models must run on the host to use Apple Silicon (MPS); otherwise latency numbers measure CPU inference. An optional Linux/CUDA compose profile can run workers in-container.

**BM25** is computed in-app with `bm25s` (k1 = 1.2, b = 0.75, lowercase, language-specific stopwords + Snowball stemming), not with Postgres full-text search, because `ts_rank` is not BM25. The index artifact is stored on disk and referenced by `lexical_index.artifact_uri`. *(Rejected alternative: ParadeDB `pg_search`. It adds AGPL licensing and a heavier image for no benchmarking benefit.)*

**Dataset distribution:** loaders download from the original source (e.g., Hugging Face) at ingest time. The repo does not redistribute datasets, which respects their licenses.

## 5. Core concept: the Locator

A **Locator** identifies a region of source content. Both **chunks** (via `chunk_span`) and **gold evidence** use the same fields, and relevance is computed from how the two overlap.

| Field | Type | Meaning |
|---|---|---|
| `document_id` | FK | Required |
| `page_no` | int, nullable | 1-based. Null = whole document |
| `char_start`, `char_end` | int, nullable | Offsets into that page's **canonical text** |
| `bboxes` | float[4][], nullable | One or more `[x0, y0, x1, y1]` boxes normalized to 0–1 page coordinates, treated as a **union**. Chunks usually have one; gold evidence may have several |
| `t_start_ms`, `t_end_ms` | int, nullable | Reserved for audio/video |

**Granularity** comes from which fields are set: `document` → `page` → `region` (bboxes) / `span` (chars).

**Rules**
- Each page has exactly one **canonical text**, fixed at ingest time. Every chunker works on canonical text, so character offsets mean the same thing across chunkers.
- Text that wasn't produced from the page (e.g., VLM captions) is **not** canonical text. It's stored as an enrichment and inherits the locator of what it describes.
- A chunk may cover several pages or regions, which means multiple `chunk_span` rows.

## 6. Data model

All tables live in Postgres. `id` columns are UUIDs or bigint identities. `*_hash` columns are SHA-256 hashes.

```mermaid
erDiagram
  dataset ||--o{ document : contains
  document ||--o{ page : has
  page ||--o{ element : "parsed into"
  dataset ||--o{ chunk_set : "chunked by"
  chunk_set ||--o{ chunk : contains
  chunk ||--o{ chunk_span : "located by"
  chunk_set ||--o{ embedding_set : "embedded as"
  model ||--o{ embedding_set : embeds
  embedding_set ||--o{ embedding_set : "truncated to"
  embedding_set ||--o{ embedding : contains
  chunk_set ||--o{ lexical_index : "indexed as"
  dataset ||--o{ query_set : has
  query_set ||--o{ query : contains
  query ||--o{ gold_evidence : "answered by"
  run }o--|| query_set : evaluates
  run }o--|| pipeline_config : uses
  run }o--o| embedding_set : "dense side"
  run }o--o| lexical_index : "lexical side"
  run }o--|| hardware : "ran on"
  run ||--o{ run_result : produces
  run ||--o{ run_timing : produces
  run ||--o{ run_metric : "scored as"
```

### 6.1 Corpus

**`dataset`**
| Column | Notes |
|---|---|
| `slug`, `name`, `version` | `version` pins the upstream revision |
| `work_type` | e.g., `finance`, `scientific`, `slides`, `manuals`, `general_text` |
| `modalities` | `text[]`, e.g., `{text,image}` |
| `source_url`, `license` | |
| `loader`, `loader_version` | Plugin that maps the source into this schema |

**`document`**: `dataset_id`, `external_id`, `title`, `mime_type`, `source_blob_hash`, `page_count`, `metadata jsonb`

**`page`**: `document_id`, `page_no`, `image_blob_hash`, `width_px`, `height_px`, `dpi`, `canonical_text`, `text_source` (`native` | `ocr`), `text_extractor` + version. Unique on `(document_id, page_no)`.

**`element`** *(phase 2; layout parsing)*: `page_id`, `parse_config_hash`, `type` (`text` | `title` | `table` | `figure` | `caption` | `list`), `bbox`, `char_start`, `char_end`, `reading_order`, `text`, `crop_blob_hash`

**`enrichment`** *(cached derived text)*
| Column | Notes |
|---|---|
| `target_type`, `target_id` | `page` / `element` / `chunk` |
| `kind` | `caption` / `ocr` / `summary` |
| `model_id`, `prompt_version`, `config_hash` | Cache key = `(target, config_hash)` |
| `text` | |
| `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd` | Counted toward ingestion cost for text-proxy pipelines |

### 6.2 Chunks

**`chunk_set`**: `dataset_id`, `chunker`, `chunker_version`, `params jsonb`, `config_hash`, `stats jsonb` (n_chunks, token-count distribution)

**`chunk`**
| Column | Notes |
|---|---|
| `chunk_set_id`, `document_id`, `ordinal` | |
| `modality` | `text` / `image` / `mixed` |
| `text` | Nullable for pure image chunks |
| `image_blob_hash` | Nullable for pure text chunks |
| `token_count` | Text tokens under a fixed reference tokenizer. Image chunks use the image-cost convention (§7.4) |
| `metadata jsonb` | |

**`chunk_span`**: `chunk_id` + Locator fields (§5). One or more per chunk.

### 6.3 Models & indexes

**`model`** *(registry for every model role)*
| Column | Notes |
|---|---|
| `slug`, `role` | `embedder` / `reranker` / `captioner` / `generator` / `judge` |
| `provider`, `model_id`, `revision` | Pin the Hugging Face commit SHA, or the API model snapshot name |
| `execution` | `local` / `api` |
| `modalities` | `text[]` |
| `capabilities jsonb` | `native_dim`, `supported_dims`, `mrl: bool`, `max_input_tokens`, `multi_vector: bool` |
| `license` | |

**`embedding_set`** *(a dense index)*
| Column | Notes |
|---|---|
| `chunk_set_id`, `model_id` | |
| `input_mode` | `image` / `text` / `caption` / `text+caption` |
| `enrichment_config_hash` | Nullable; which captions/OCR were used |
| `dim`, `normalized` | |
| `kind` | `single` / `multi` (late interaction) |
| `parent_id`, `derivation` | `inferred` / `truncated` / `api_dimensions` (§9) |
| `config_hash` | Over the chunk_set hash, model revision, input mode, enrichment hash, dim, and derivation |
| `build_stats jsonb` | n_items, batch_size, total_ms, per-item p50/p95, tokens, cost_usd |
| `hardware_id`, `status` | |

**`embedding`**: `(embedding_set_id, chunk_id)` PK, `vector` (pgvector column with no fixed dimension, so all dims share one table; exact search needs no index)

**`embedding_multi`** *(phase 2)*: `(embedding_set_id, chunk_id, idx)` PK, `vector`. MaxSim scoring runs in the app.

**`lexical_index`**: `chunk_set_id`, `method` (`bm25s`), `params jsonb` (k1, b, tokenizer), `input_mode`, `artifact_uri`, `config_hash`, `build_stats`

**Graph tables** *(phase 3, sketch)*: `graph_build` (chunk_set, extractor model, prompt version, stats), `entity`, `relation`, `entity_mention (entity_id, chunk_id)`

### 6.4 Ground truth

**`query_set`**: `dataset_id`, `slug`, `source` (`benchmark` / `hand_labeled` / `synthetic`), `version`, `annotation_guidelines_uri`, `license`

**`query`**
| Column | Notes |
|---|---|
| `query_set_id`, `external_id` | |
| `text` | |
| `image_blob_hash` | Nullable; supports image queries |
| `reference_answer` | Nullable; reserved for e2e eval |
| `tags` | `text[]`, e.g., `visual`, `table`, `chart`, `lexical`, `multi_hop`. Used for result breakdowns |
| `metadata jsonb` | |

**`gold_evidence`**: `query_id` + Locator fields (§5), `grade` (1–3, higher is more relevant), `annotator`, `note`. **One row per (query, page) qrel**, not per box, so multiple annotator boxes don't count the same evidence twice in recall. Granularity comes from which Locator fields are set. Benchmark labels are usually page-level; hand labels can be regions or spans.

### 6.5 Runs & results

**`hardware`**: `fingerprint_hash`, `os`, `cpu`, `ram_gb`, `accelerator`, `device` (`mps` / `cuda` / `cpu`), `in_docker`

**`pipeline_config`**
| Column | Notes |
|---|---|
| `retriever` | `bm25` / `dense` / `hybrid` / `late_interaction` / `graph` |
| `retriever_params jsonb` | `first_k`, fusion (`rrf`, `k=60`) or weights |
| `reranker_model_id` | Nullable |
| `reranker_params jsonb` | `candidate_k` (default 20), `input_mode` |
| `final_k` | |
| `config_hash` | |

**`run`**: `query_set_id`, `pipeline_config_id`, `embedding_set_id` (nullable), `lexical_index_id` (nullable), `hardware_id`, `code_version` (git SHA + dirty flag), `warmup_n`, `repetitions`, `concurrency`, `started_at`, `finished_at`, `status`, `notes`

**`run_result`**: `(run_id, query_id, stage, rank)` PK, `chunk_id`, `score`. `stage` is `retrieve` or `rerank`. **Both stages are stored**, so reranker lift is measured within the same run.

**`run_timing`**: `run_id`, `query_id`, `repetition`, `stage` (`embed_query` / `search` / `rerank` / `total`), `ms`, `includes_network bool`, `retries`

**`run_metric`** *(cache that can be recomputed)*: `run_id`, `query_id` (null = aggregate), `stage`, `relevance_policy`, `policy_version`, `metric`, `k`, `value`, `ci_low`, `ci_high`

## 7. Relevance & metrics

### 7.1 Relevance policies

A chunk **covers** a gold evidence item *g* when any of its spans matches *g* under the active policy:

| Policy | Match rule |
|---|---|
| `page` *(default)* | Same document and page |
| `region` | Same page and `area(∪chunk.bboxes ∩ ∪g.bboxes) / area(∪g.bboxes) ≥ τ` (default τ = 0.5). Measures coverage of the union of gold boxes, not IoU, so bigger chunks aren't penalized for being bigger |
| `span` | Same page and `overlap_chars / len(g) ≥ τ` |

If gold evidence is coarser than the policy (e.g., page-level gold under `region`), fall back to the gold item's granularity. Policies are versioned code, and each `run_metric` row records the policy and version.

### 7.2 Evidence-level crediting

Several chunks can cover the same gold item. Counting each of them as a hit would inflate scores for chunkers that produce redundant chunks. Instead, **each gold item is credited once, at the rank of the first chunk that covers it.**

### 7.3 Metrics

| Metric | Definition |
|---|---|
| **Evidence Recall@k** | Fraction of gold items covered within the top-k chunks |
| **nDCG@k** | Gain at rank *i* = sum of grades of gold items *first* covered at *i*. Ideal ranking = grades sorted descending |
| **MRR** | 1 / rank of the first chunk covering any gold item |
| **Hit@k** | Whether any gold item is covered in the top-k |
| **Recall@Budget** | Recall over ranked chunks taken until their cumulative `token_count` would exceed budget *B*. Normalizes away chunk size |
| **Reranker lift** | metric(`rerank`) − metric(`retrieve`), on the same run |

Default k ∈ {1, 5, 10, 20}. Default budgets B ∈ {2k, 4k, 8k} tokens. **Headline metric: nDCG@10** (matches MTEB/ViDoRe reporting, so numbers are comparable with published leaderboards).

**Reference tokenizer:** `tiktoken` `o200k_base` for every `token_count`. It's fast, deterministic, and needs no model download. It's a neutral yardstick, not the tokenizer of any embedder under test.

### 7.4 Image cost convention

For Recall@Budget, an image chunk costs a fixed, configurable number of tokens. **Default: 1,000 tokens per page image**, roughly the cost of a typical VLM reading a page at standard resolution. Recorded with each metric as `image_token_cost`. This lets text and image chunks compete on one budget; at the defaults, B = 2k/4k/8k corresponds to 2/4/8 pages.

### 7.5 Statistics

- 95% confidence intervals by bootstrapping over queries (1,000 resamples)
- When comparing two runs on the same query set: paired bootstrap or a randomization test
- Breakdowns by `query.tags` and `dataset.work_type`

## 8. Latency protocol

- **Query-time stages:** `embed_query` → `search` → `rerank` → `total`, timed with a monotonic clock
- **Warm-up:** `warmup_n` queries discarded. Model load time is recorded separately as a cold start
- **Repetitions:** `repetitions` per query, at concurrency 1 by default. Query embedding batch size is 1
- **Report** p50, p95, and mean for each stage
- **API calls:** `includes_network = true`. Retries are counted, and failed calls are excluded from timings
- **Search latency** includes the DB round trip and grows linearly with corpus size under exact search, so report corpus size alongside it
- **Ingestion is reported separately:** per-item embedding latency and throughput at a recorded batch size, plus enrichment (captioning) time and cost
- **Results always show** `execution` (local/API) and `hardware`. Local and API latencies are never ranked on the same chart without that label

## 9. Embedding-dimension experiments

- **MRL models** (e.g., EmbeddingGemma): run inference once at the native dimension. Derive smaller dimensions by **truncating to the first *d* dimensions and re-normalizing** → a child `embedding_set` (`derivation = truncated`, `parent_id` set). No re-inference.
- **Truncated sets are stored as separate sets** rather than truncated at query time, so search latency reflects the real dimension.
- **OpenAI** `dimensions` parameter → `derivation = api_dimensions`. Before relying on local truncation for it, check empirically whether it's equivalent.
- **Non-MRL models:** native dimension only. Naive truncation can optionally be included as a labeled **negative control**.
- **Default sweep:** native → 512 → 256 → 128 (limited to `capabilities.supported_dims`).
- **Future:** quantization axis (`halfvec`, binary) using pgvector types.

## 10. Reproducibility & identity

- `config_hash = sha256(canonical JSON of {component, version, params, upstream hashes})`. If the hash already exists, the step is skipped.
- Hash chain: `dataset.version` → `chunk_set` → `enrichment` → `embedding_set` → `run`
- Hugging Face models are pinned to a revision SHA, and API models to a snapshot name
- Every run records git SHA, dirty flag, hardware fingerprint, and package versions
- Parquet export bundles runs, results, timings, metrics, and every referenced config

## 11. Phases

Build order, parallel workstreams, and exit criteria for each phase are in [`IMPLEMENTATION.md`](./IMPLEMENTATION.md).

| Phase | Scope |
|---|---|
| **1: Retrieval MVP** | ViDoRe V3 (finance EN, industrial, pharma) + SciFact · chunkers: `page_image`, `fixed_tokens` · EmbeddingGemma 2 (`image`, `text`, `caption`), OpenAI text-embedding-3 (`text`, `caption`), BM25 · MRL dimension sweep · Jev, Liquid d1-2B (text + image input), and `bge-reranker-v2-m3` reranking (top-20 → k) · **dataset contract + validator + `beir`/`vidore_v3` adapters** · captioners (`api`, `local`, `cli`, `precomputed`) · retrieval metrics + latency · CLI + Parquet export |
| **2: Breadth + UI** | `layout_element` / `recursive` / `semantic` chunkers · hybrid retrieval · ColPali baseline · more embedders · **annotation UI** for hand-labeled gold (draw bbox / select span) · playground + results dashboard |
| **3: Graph + e2e** | Graph RAG (text/caption-based) on a multi-hop set · e2e answer eval using hand-built `reference_answer` |
| **4: Extensions** | Audio/video (time-based locators), quantization, shareable leaderboard format |

## 12. Decisions log

| Date | Decision | Rationale |
|---|---|---|
| 2026-11-19 | Focus on retrieval quality; e2e deferred | Main research interest; e2e needs hand-built ground truth |
| 2026-11-19 | Ground truth identified by Locator, not chunk ID | Lets any chunker be scored against the same labels |
| 2026-11-19 | Postgres + pgvector in Docker as the single store | Clone-and-run; one service; supports vectors of any dimension |
| 2026-11-19 | Local model inference on host, not in Docker | Docker on macOS has no GPU access |
| 2026-11-19 | Exact search, no ANN | Isolates embedder quality from index approximation |
| 2026-11-19 | BM25 in-app (`bm25s`) | Postgres `ts_rank` is not BM25 |
| 2026-11-19 | Each gold item credited once | Prevents score inflation from redundant chunks |
| 2026-11-19 | Store retrieve and rerank rankings | Reranker lift measured within one run |
| 2026-11-19 | MRL dims as derived, stored embedding sets | No re-inference; search latency reflects real dimension |
| 2026-11-19 | Loaders download datasets; no redistribution | Respects dataset licenses |
| 2026-11-19 | Jev (TypeSafe AI) as the primary reranker, plus a local cross-encoder baseline | Jev is the reranker of interest. The baseline keeps runs keyless and puts Jev's numbers in context |
| 2026-11-19 | Rerankers grouped into kinds (`decision`, `cross_encoder`, `vlm_pointwise`, `late_interaction`) | Lets open-weight and multimodal decision models plug in, and enables text-vs-image reranking comparisons |
| 2026-11-19 | Phase 1 datasets: ViDoRe V3 (finance EN, industrial, pharma) + SciFact | Confirmed |
| 2026-11-19 | One canonical dataset contract. Built-ins load through the same adapters as user datasets | Bring-your-own-dataset from Hugging Face or Parquet with no special cases; validation catches bad data before ingest |
| 2026-11-19 | Never execute Hugging Face dataset scripts | Public tool loading arbitrary datasets |
| 2026-11-19 | Pluggable captioners: `api` / `local` / `cli` / `precomputed` | Maximize options; headless subscription CLIs avoid API spend; precomputed captions are shareable for reproducibility |
| 2026-11-19 | Liquid `d1-3b` as the open decision reranker; `bge-reranker-v2-m3` as the cross-encoder baseline | Open + image-native alternative to Jev; strong multilingual baseline |
| 2026-11-19 | Captioning is optional; dataset OCR text is the default text proxy; Muse is the default captioner with frozen, published captions | Phase 1 doesn't depend on captioning. Frozen captions make CLI captioning reproducible |
| 2026-11-19 | Only Liquid d1-3B in scope (no omni-600M, no d1.2) | User decision; keeps the reranker matrix small |
| 2026-11-19 | **Supersedes the two rows above:** Liquid `d1-2B` replaces d1-3B as the only open decision reranker | User decision. d1-2B is smaller and scores higher on Liquid's card; same `system_one` API and llama.cpp `/v1/systemone` support |
| 2026-11-19 | Video segment retrieval stays in Phase 4 (M5); plan recorded in IMPLEMENTATION §8 | User decision. Neither ViDoRe V3 nor SciFact has video; EmbeddingGemma 2 publishes no segment-level result, so it is worth measuring, but after Phase 1 |
| 2026-11-20 | M1 semantics settled by the workstreams: `page_image` chunks carry the page image **and** its text with a full-range char span; nDCG uses linear gain (= grade, as `ranx.ndcg`); `region` coverage = area(chunk ∩ gold union) / area(gold union), page-level chunks cover fully; Recall@Budget charges image/mixed chunks `image_token_cost` only; caption `config_hash` covers captioner name/version/params + prompt version + prompt text sha256; SciFact `dataset.version` = `<corpus sha>+<qrels sha[:12]>` | Recorded from the M1 agents' reports; each is documented in its module docstring |
| 2026-11-20 | Run bundles add `queries.parquet` (query order + tags, so bootstrap CIs recompute bit-identically) and `pages.parquet` (page pixel sizes, so `--gold source` rebuilds bbox gold without downloading images) | Needed for exact, download-light validation |
| 2026-11-21 | Runner: retrieve and rerank once at `candidate_k`, score every `final_k` from the stored lists; `none` reranker writes no rerank rows; `release_memory` frees an embedder/reranker when the next config doesn't use it | Avoids duplicate work; keeps the Phase 1 matrix within 24 GB (three resident models had pushed one process to 16 GB) |
| 2026-11-21 | Query sampling: `queries: {sample: N, seed}` per experiment or per reranker; part of the run hash and `run.metadata`; scoring and bundles cover only the sampled queries | Lets expensive rerankers (d1-2B image) run on a fixed subsample without corpus subsampling |
| 2026-11-21 | d1-2B image input is downscaled to `max_pixels` (Phase 1: 589,824 = 768×768), recorded in params and hash. Measured on `tiny_mm`, 20 candidates: p50 71.9 s/query at the model default vs 49.4 s at 768×768 | d1-2B on MPS is far slower than the card's 0.2 s text figure (text ≈ 20 s per 20 candidates on the M3); image mode would otherwise take ~a day for the Phase 1 sample |
| 2026-11-21 | Fixed: exclude rules on boolean axes never matched (`str(True)` vs `true`) | Found while trimming the tiny_mm matrix; unit-tested |
| 2026-11-21 | The Phase 1 caption set is pinned to Muse CLI revision `Muse Code 1.4.24 (1.4.24-R9131.1)` via `captions.params.revision` (enrichment hash `cf47b435c5`). The CLI auto-updated to 1.4.25 at 15:16 local while industrial was being captioned; captions after that point were generated by 1.4.25 but are recorded as 1.4.24 (the in-process revision is read once) | The CLI version is part of the caption config hash, so after the update the runner looked up a new hash and skipped every caption config as `0/N` captioned. Re-captioning would cost a full week of allowance for a patch-level change; the drift is disclosed instead |
| 2026-11-21 | d1-2B runs set `token_budget: 8192` (padded tokens per forward pass; model default 65,536), recorded in params and hash only when set | On ViDoRe finance pages (long OCR text) the default packs all 20 candidates into one forward pass; the run process reached 21-22 GB on the 24 GB M3 and swapped (≈3.8 min/query vs 10-20 s on SciFact). It changes batching only, so scores should match up to bf16 padding noise (not yet measured); the partial run 29 was cancelled and superseded |
| 2026-11-22 | Phase 1 d1-2B text reranking: all queries on SciFact and finance_en, a fixed 100-query sample (seed 0) per dataset on ViDoRe industrial and pharmaceuticals (`phase1_d1.yaml`, `phase1_d1_full.yaml`); d1 latency on a 20-query sample (`phase1_latency_d1.yaml`). No-rerank and bge runs stay on all queries | Measured d1 at ~60 s/query on ViDoRe pages on the M3 (long OCR text), so the full plan needed ~4 days of machine time. finance_en's full-query d1 runs had already finished when this was decided, so they were kept. User decision |
| 2026-11-22 | EmbeddingGemma 2 `batch_size: 4` in all Phase 1 experiments (default 16) | Runtime-only (not in the embedding or run hash; dry-run confirmed every completed run stays cached). The runner's peak footprint reached 37 GB on the 24 GB M3 while building text and caption embedding sets from long OCR pages |
| 2026-11-22 | Muse caption parser takes the first JSON object of the payload (`raw_decode`) | Industrial page 6653 failed three times with `Extra data`: Muse appended text after a valid object. Unit-tested |
| 2026-11-22 | A second industrial caption set exists under hash `9d3c7ca1e1` (Muse CLI 1.4.25, all 5,244 pages) and is not used by Phase 1 | `run_phase1.sh` retried after 4 failed pages; the new process read the updated CLI version and recaptioned the whole dataset. Kept: it can measure CLI-version drift on identical pages in a later phase |
| 2026-11-22 | `bundle validate` accepts metric values that differ only in the last place (relative 1e-13, absolute 1e-15), counts them and reports the largest difference; everything else must still be bit-identical | Validating a Phase 1 bundle on Linux aarch64 gave 68 bootstrap CI bounds differing by ≤ 4.4e-16 from the macOS values (numpy reduces sums in a different order); exact equality across platforms is not achievable for float sums. Same-machine rescoring is still bit-identical and reported as such |
| 2026-11-26 | The rest of the Phase 1 quality runs (`phase1.yaml`, `phase1_d1_full.yaml`, `phase1_d1.yaml`, `phase1_rerank_image.yaml`) run on a rented CUDA GPU (RunPod RTX 4090; `scripts/runpod_*.sh`); the latency suites (`phase1_latency*.yaml`) stay on the M3 reference machine. EmbeddingGemma 2 is pinned to `dtype: float32` in every Phase 1 experiment, so CUDA builds share the MPS config hashes (its `auto` default is bfloat16 on CUDA, float32 on MPS). d1-2B and bge already use bfloat16 on both devices. Each `embedding_set` and `run` records its own hardware row, so the report can tell CUDA from MPS work. Before the queue starts, `scripts/gpu_parity.py` re-embeds a finance_en sample on CUDA and requires cosine ≥ 0.999 against the stored MPS vectors | The remaining matrix was ~3-4 days on the M3 (~30-35 h of embedding builds, d1-2B at ~1 min/query). Vultr VX1 is CPU-only and wouldn't be faster; a 4090 is estimated (not measured) at well under a day for ~$5-10. Cached MPS document vectors get mixed with CUDA query vectors, which is only valid if the two devices agree, hence the parity gate. Latency is hardware-specific, so the latency suites stay on the Mac. Dry run after the pin: same counts (18 complete, 21 cached in `phase1-core`), so no hash changed. User decision |
| 2026-11-27 | Both Phase 1 latency suites (`phase1_latency.yaml`, `phase1_latency_d1.yaml`) run on the Modal L40S (`scripts/modal_latency.sh`), all 45 runs from scratch, instead of on the M3. This supersedes the latency half of the 2026-11-26 entry. The quality runs also ran on Modal L40S (not RunPod; `modal_app.py`). The latency job takes no timed DB checkpoints (`--checkpoint-min 0`), so no `pg_dump` runs while timings are taken; it checkpoints after each suite | On the M3, `phase1_latency_d1` alone needed ~15 h (~62 min per run). Latency is compared only within one machine, so the suites restart on one GPU, not mixing the 31 finished M3 runs with GPU runs (the hardware isn't part of a run's hash). The M3 latency runs are kept in `data/transfer/mmrag.mac_latency.dump`, not in the main DB. Modal containers run under gVisor on shared hosts, so timings include that overhead and noise. User decision |
| 2026-11-27 | Phase 1 (M2) is closed and Phase 2 (M3) starts, with the API-key-blocked Phase 1 items deferred, not dropped: the 65 configs that need `OPENAI_API_KEY` (OpenAI text-embedding-3) or `TYPESAFE_API_KEY` (Jev), the SciFact Jev reproduction anchor, and Jev's reranker lift. They run as their own experiment when the keys are available; nothing else in Phase 1 depends on them. `reports/phase1.md` lists them as skipped with reasons, which the M2 "one command" criterion allows | Everything else on the M2 checklist is done (all 161 runnable runs, six bundles valid in a clean Linux container, the report, determinism with a reranked config). Waiting for keys would block the UI work, which only needs the bundles and the report. User asked to move on to the UI per the plan |
| 2026-11-19 | ViDoRe V3: score 1 (critical) → grade 2, score 2 (fully) → grade 1; bboxes are pixel xyxy dicts; pages 0-based | Verified against `vidore_v3_finance_en` rows |
| 2026-11-19 | Gold evidence = one row per (query, page) with a union of boxes | Overlapping boxes from different annotators would otherwise double-count recall |
| 2026-11-19 | Muse captioning via `muse exec` with no tools and no personal context | Reproducible single-call captioning |
| 2026-11-19 | d1 reranking = pointwise `noul` P(yes) over top-20, packed batch, Transformers runtime pinned to a revision | Calibrated, parallel, same scoring mode as Jev; avoids a 20-image context and position bias |
| 2026-11-19 | Muse captioning: `muse-spark-1.3`, effort `low`, full-res images, 4 workers, quota-aware pausing | Measured: ~21k fixed tokens/call, 15–30 s/call; downscaling hurt fidelity |
| 2026-11-19 | ViDoRe V3 adapter: pixel-xyxy → per-page normalization; drop zero-area boxes; boxless qrels → page-level | Verified on every qrel row of all 8 corpora |
| 2026-11-19 | M0 schema details: bigint identity IDs; enums as TEXT + CHECK; `page.external_id` holds the contract `corpus_id`; `dataset.contract_version`; `run.config_hash` (not unique, so re-runs are allowed); `run_timing.stage = model_load` with NULL `query_id` for cold starts; `text+image` input mode; `metadata`/`params` JSONB on several tables; graph tables deferred to Phase 3 | Settled while implementing M0. Enum CHECKs are easier to evolve than Postgres enums |
| 2026-11-19 | `tiny_mm` fixture ships inside the package (`src/mmrag/fixtures/`) | Contract kits and the quickstart need it from an installed package, not only from a repo checkout |
| 2026-11-19 | Remaining defaults: ≤100k units exact search, `bm25s`, `o200k_base`, 1,000 tokens/image, nDCG@10 headline, run-bundle sharing | See §13 |
| 2026-11-19 | UI: FastAPI (host) + React/TS/Vite SPA, Observable Plot | Annotation needs custom interaction (drawing bboxes) that Streamlit/Gradio handle poorly. FastAPI shares the host process with MPS-backed models. Prebuilt assets mean users don't need Node |

## 13. Defaults & remaining open items

### Resolved defaults (2026-11-19)
| Topic | Default | Rationale |
|---|---|---|
| Open decision model | `LiquidAI/d1-2B` only (text+image, llama.cpp) | Open, image-native counterpart to Jev |
| Cross-encoder baseline | `BAAI/bge-reranker-v2-m3` | Strong, widely cited, multilingual, Apache-2.0, runs on MPS |
| Default text proxy | Dataset-provided OCR text (ViDoRe `markdown`) | No captioning needed for Phase 1 |
| Default captioner | Muse via `muse exec` (template in §3.3), `dense` prompt, published as a `precomputed` caption set | User preference. Freezing captions solves reproducibility |
| Corpus scale | Designed for ≤ 100k retrievable units per corpus with exact search (Phase 1 ≈ 10.5k pages) | Exact scan stays fast at this scale. An optional `hnsw` flag can come later, recorded in the pipeline config |
| BM25 | In-app `bm25s` (§4) | Real BM25, light, no AGPL dependency |
| Reference tokenizer | `tiktoken` `o200k_base` (§7.3) | Neutral, fast, no download |
| Image cost | 1,000 tokens / page (§7.4) | Simple, configurable, recorded |
| Headline metric | nDCG@10, with Evidence Recall@k and Recall@Budget alongside | Comparable with MTEB/ViDoRe |
| ViDoRe queries | Corpus language only; cross-lingual opt-in | Avoids 6× duplicated queries that mix in cross-lingual difficulty |
| Results sharing | **Run bundle** (below) | Portable, can be rescored, can be validated |

### Run bundle (results sharing format)
A directory or `.zip` created by `mmrag export`:
```
bundle/
  manifest.json      # bundle_version, contract_version, code git SHA, hardware, created_at,
                     # dataset IDs + revisions, model IDs + revisions, all config hashes
  configs.parquet    # chunk_set / embedding_set / pipeline_config / captioner configs
  runs.parquet
  results.parquet    # full ranked lists (retrieve + rerank stages), so anyone can rescore
  timings.parquet
  metrics.parquet    # as computed by the exporter, with relevance policy + version
```
- Captions are referenced by caption-set ID + hash, not embedded. Datasets are referenced by Hugging Face revision, never copied.
- `mmrag bundle validate` checks the schema, hash consistency, and that metrics recompute from `results` + gold.
- **Sharing:** submit bundles to a project-owned Hugging Face dataset repo (PR-based). A static leaderboard page can be generated from the bundles later (Phase 4).

### Still open
Nothing blocking. Items to verify during implementation:
1. **d1 image-mode latency:** measure on MPS (only text throughput is published).
2. **Muse quota:** watch weekly allowance over the first ~200 pages to estimate how many plan-weeks Phase 1 captioning will take.
