# Results report: quickstart

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens).

### tiny_mm

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 2 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 4 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 6 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.980 [0.940, 1.000] | 1.000 | 1.000 | 1.000 | 3 |
| page_image \| bm25/text | 0.969 [0.908, 1.000] | 1.000 | 0.958 | 1.000 | 5 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.958 [0.896, 1.000] | 1.000 | 0.958 | 1.000 | 1 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

| Dataset | Chunker | Dim | Native image | OCR text | Caption |
| --- | --- | --- | --- | --- | --- |
| tiny_mm | page_image | 768 | 0.958 [0.896, 1.000] | 0.980 [0.940, 1.000] | pending |

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

### tiny_mm / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.958 [0.896, 1.000] | 6.38 | 30 |

### tiny_mm / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.980 [0.940, 1.000] | 10.67 | 30 |

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.958 | 0.988 | 0.031 [0.000, 0.092] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.980 | 0.988 | 0.008 [0.000, 0.025] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.969 | 0.988 | 0.019 [-0.023, 0.092] | 1.0000 | 0.000 |

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on Apple M3, mps (Apple GPU (Metal)), 24.0 GB (`704eccf50125`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 | 30 | 62.02 / 71.63 | 6.38 / 11.41 | - | 70.27 / 79.63 | 24854 | no |
| 2 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 30 | 380.83 / 795.79 | 7.37 / 18.66 | 4048.00 / 7619.06 | 4656.68 / 8138.20 | 48819 | no |
| 3 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d768 | 30 | 506.63 / 700.33 | 10.67 / 94.09 | - | 517.29 / 766.49 | 24854 | no |
| 4 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 30 | 468.77 / 762.09 | 8.49 / 23.49 | 2156.22 / 7148.16 | 2376.29 / 7816.54 | 38279 | no |
| 5 | tiny_mm \| page_image \| bm25/text | 30 | - | 0.21 / 0.53 | - | 0.21 / 0.53 | 18 | no |
| 6 | tiny_mm \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 30 | - | 0.49 / 1.16 | 911.79 / 7337.46 | 912.25 / 7338.52 | 23079 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag).

### tiny_mm

_No `query_type:*` tags on this dataset's queries._

## Skipped configs

Configs skipped at planning time (missing API keys, unsupported input modes) are not stored with the runs; pass the experiment file (`--plan`) to list them.

_No unfinished runs._

## Provenance

- Generated 2026-11-21 18:59 UTC by mmrag 0.1.0.dev0 from the database; 6 run(s); relevance policy `page`.
- Code version (exporter): `0.1.0.dev0+nogit`; runs were produced with: `0.1.0.dev0+nogit`.
- Bundle format version 1, dataset contract version 1.

**Datasets (pinned revisions)**

| Dataset | Revision | Source | Loader | Query language |
| --- | --- | --- | --- | --- |
| tiny_mm | `c8a99f1f761abf6485b3278ab4233d270fa26f45` | local | contract 1 | - |

**Models (pinned revisions)**

| Slug | Role | Model | Revision | Execution |
| --- | --- | --- | --- | --- |
| bge-reranker-v2-m3 | reranker | BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | local |
| embeddinggemma-2 | embedder | google/embeddinggemma-2 | `f9972ac22e696a105c482202646979e33e4b5a1e` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `704eccf50125` | Darwin 25.0.0 (arm64) | Apple M3 | 24.0 | mps (Apple GPU (Metal)) | no |
