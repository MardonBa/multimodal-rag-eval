# Results report: vidore-anchor

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens). The main table ranks runs that scored the dataset's full query set; runs on query samples (latency suites) are listed separately below it.

### vidore_v3_finance_en

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.494 [0.457, 0.532] | 0.575 | 0.658 | 0.422 | 309 | 223 |
| page_image \| dense bge-m3/text/d1024 | 0.417 [0.379, 0.453] | 0.482 | 0.581 | 0.353 | 309 | 224 |

### vidore_v3_industrial

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.401 [0.359, 0.444] | 0.460 | 0.539 | 0.367 | 283 | 225 |
| page_image \| dense bge-m3/text/d1024 | 0.363 [0.321, 0.403] | 0.444 | 0.487 | 0.317 | 283 | 226 |

### vidore_v3_pharmaceuticals

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.546 [0.514, 0.581] | 0.637 | 0.650 | 0.485 | 364 | 227 |
| page_image \| dense bge-m3/text/d1024 | 0.521 [0.488, 0.558] | 0.598 | 0.648 | 0.461 | 364 | 228 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

_No runs with embedder `embeddinggemma-2`._

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

_No dense runs with embedder `embeddinggemma-2`._

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

_No reranked runs._

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on Apple M3, mps (Apple GPU (Metal)), 24.0 GB (`704eccf50125`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 223 | vidore_v3_finance_en \| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 2942 | 60.84 / 78.89 | 18.87 / 24.36 | - | 80.21 / 101.19 | 1577 | no |
| 224 | vidore_v3_finance_en \| page_image \| dense bge-m3/text/d1024 | 2942 | 33.63 / 38.78 | 12.43 / 15.98 | - | 45.97 / 53.29 | 3988 | no |
| 225 | vidore_v3_industrial \| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 5244 | 67.41 / 112.08 | 26.21 / 35.16 | - | 94.27 / 142.62 | 2481 | no |
| 226 | vidore_v3_industrial \| page_image \| dense bge-m3/text/d1024 | 5244 | 35.83 / 41.16 | 17.48 / 19.93 | - | 53.16 / 59.84 | 3993 | no |
| 227 | vidore_v3_pharmaceuticals \| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 2313 | 59.31 / 68.40 | 16.23 / 21.95 | - | 76.16 / 87.11 | 1321 | no |
| 228 | vidore_v3_pharmaceuticals \| page_image \| dense bge-m3/text/d1024 | 2313 | 35.70 / 43.66 | 12.28 / 17.13 | - | 48.20 / 59.39 | 4104 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag). Only runs that scored the dataset's largest query set are ranked, so query samples don't crowd out full runs.

### vidore_v3_finance_en

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.494 | 0.607 (n=48) | 0.388 (n=52) | 0.537 (n=33) | 0.519 (n=136) | 0.358 (n=24) | 0.541 (n=101) | 0.445 (n=54) |
| page_image \| dense bge-m3/text/d1024 | 0.417 | 0.513 (n=48) | 0.321 (n=52) | 0.499 (n=33) | 0.437 (n=136) | 0.316 (n=24) | 0.409 (n=101) | 0.415 (n=54) |

### vidore_v3_industrial

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.401 | 0.459 (n=44) | 0.451 (n=29) | 0.322 (n=55) | 0.483 (n=125) | 0.417 (n=28) | 0.606 (n=29) | 0.209 (n=67) |
| page_image \| dense bge-m3/text/d1024 | 0.363 | 0.426 (n=44) | 0.416 (n=29) | 0.295 (n=55) | 0.444 (n=125) | 0.372 (n=28) | 0.520 (n=29) | 0.187 (n=67) |

### vidore_v3_pharmaceuticals

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense qwen3-embedding-0.6b/text/d1024 | 0.546 | 0.603 (n=38) | 0.590 (n=59) | 0.584 (n=58) | 0.622 (n=102) | 0.510 (n=35) | 0.699 (n=50) | 0.450 (n=144) |
| page_image \| dense bge-m3/text/d1024 | 0.521 | 0.582 (n=38) | 0.557 (n=59) | 0.562 (n=58) | 0.556 (n=102) | 0.516 (n=35) | 0.675 (n=50) | 0.447 (n=144) |

## Skipped configs

Configs skipped at planning time (missing API keys, unsupported input modes) are not stored with the runs; pass the experiment file (`--plan`) to list them.

_No unfinished runs._

## Provenance

- Generated 2026-12-16 07:03 UTC by mmrag 0.1.0.dev0 from the database; 6 run(s); relevance policy `page`.
- Code version (exporter): `0.1.0.dev0+67e72ced71f5.dirty`; runs were produced with: `0.1.0.dev0+67e72ced71f5.dirty`.
- Bundle format version 1, dataset contract version 1.

**Datasets (pinned revisions)**

| Dataset | Revision | Source | Loader | Query language |
| --- | --- | --- | --- | --- |
| vidore_v3_finance_en | `7f432c176d82e27546501ad8064a713ac3071809` | https://huggingface.co/datasets/vidore/vidore_v3_finance_en | vidore_v3 1 | en |
| vidore_v3_pharmaceuticals | `3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c` | https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals | vidore_v3 1 | en |
| vidore_v3_industrial | `e26c864724f5dd71a3d7d739272d95637764cee9` | https://huggingface.co/datasets/vidore/vidore_v3_industrial | vidore_v3 1 | en |

**Models (pinned revisions)**

| Slug | Role | Model | Revision | Execution |
| --- | --- | --- | --- | --- |
| bge-m3 | embedder | BAAI/bge-m3 | `5617a9f61b028005a4858fdac845db406aefb181` | local |
| qwen3-embedding-0.6b | embedder | Qwen/Qwen3-Embedding-0.6B | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `704eccf50125` | Darwin 25.0.0 (arm64) | Apple M3 | 24.0 | mps (Apple GPU (Metal)) | no |
