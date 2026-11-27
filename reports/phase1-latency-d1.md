# Results report: phase1-latency-d1

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens).

### vidore_v3_finance_en

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.653 [0.530, 0.772] | 0.714 | 0.800 | 0.650 | 177 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.618 [0.489, 0.742] | 0.751 | 0.703 | 0.594 | 180 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.610 [0.486, 0.736] | 0.746 | 0.709 | 0.521 | 179 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.588 [0.472, 0.711] | 0.652 | 0.767 | 0.588 | 178 |
| page_image \| bm25/text + d1-2b (text) | 0.511 [0.377, 0.646] | 0.654 | 0.643 | 0.487 | 181 |

### vidore_v3_industrial

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + d1-2b (text) | 0.579 [0.425, 0.739] | 0.598 | 0.776 | 0.510 | 186 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.461 [0.316, 0.609] | 0.504 | 0.647 | 0.402 | 182 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.461 [0.314, 0.608] | 0.518 | 0.655 | 0.388 | 184 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.439 [0.280, 0.609] | 0.426 | 0.689 | 0.369 | 183 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.414 [0.264, 0.570] | 0.469 | 0.639 | 0.429 | 185 |

### vidore_v3_pharmaceuticals

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.523 [0.388, 0.653] | 0.649 | 0.656 | 0.445 | 187 |
| page_image \| bm25/text + d1-2b (text) | 0.511 [0.371, 0.646] | 0.586 | 0.665 | 0.404 | 191 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.501 [0.361, 0.636] | 0.628 | 0.620 | 0.420 | 188 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.488 [0.336, 0.640] | 0.574 | 0.635 | 0.415 | 189 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.488 [0.349, 0.618] | 0.572 | 0.660 | 0.417 | 190 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

_No runs with embedder `embeddinggemma-2`._

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

_No dense runs with embedder `embeddinggemma-2`._

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.579 | 0.653 | 0.074 [-0.059, 0.247] | 0.4056 | 0.102 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.537 | 0.588 | 0.051 [-0.035, 0.155] | 0.3407 | 0.096 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.639 | 0.610 | -0.029 [-0.126, 0.065] | 0.5814 | -0.012 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.612 | 0.618 | 0.006 [-0.105, 0.109] | 0.8991 | 0.075 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| bm25/text | 0.537 | 0.511 | -0.026 [-0.139, 0.082] | 0.6553 | 0.049 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.382 | 0.461 | 0.079 [0.008, 0.147] | 0.0519 | 0.096 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.306 | 0.439 | 0.133 [0.057, 0.217] | 0.0020 | 0.074 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.393 | 0.461 | 0.068 [-0.021, 0.149] | 0.1299 | 0.035 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.290 | 0.414 | 0.124 [0.061, 0.199] | 0.0020 | 0.070 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| bm25/text | 0.462 | 0.579 | 0.117 [0.037, 0.208] | 0.0140 | 0.038 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.499 | 0.523 | 0.025 [-0.062, 0.106] | 0.5944 | 0.060 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.454 | 0.501 | 0.048 [-0.041, 0.124] | 0.2877 | 0.041 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.427 | 0.488 | 0.062 [-0.006, 0.141] | 0.1409 | 0.020 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.405 | 0.488 | 0.083 [0.013, 0.162] | 0.0330 | 0.058 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| bm25/text | 0.482 | 0.511 | 0.029 [-0.056, 0.107] | 0.5325 | 0.050 |

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on unknown, cuda (NVIDIA L40S), 335.0 GB (`6b32bbfc6661`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 177 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 2942 | 45.53 / 47.07 | 11.17 / 12.79 | 778.21 / 898.18 | 835.46 / 953.77 | 18913 | no |
| 178 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 2942 | 44.84 / 46.69 | 3.56 / 4.50 | 752.46 / 861.29 | 801.39 / 911.53 | 18911 | no |
| 179 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 2942 | 44.74 / 46.38 | 11.25 / 12.10 | 784.58 / 966.51 | 841.30 / 1021.10 | 18911 | no |
| 180 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 2942 | 44.81 / 46.72 | 3.65 / 4.61 | 763.67 / 991.08 | 813.10 / 1039.30 | 18912 | no |
| 181 | vidore_v3_finance_en \| page_image \| bm25/text + d1-2b (text) | 2942 | - | 0.59 / 0.71 | 782.87 / 931.83 | 783.56 / 932.43 | 6133 | no |
| 182 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 5244 | 44.37 / 46.68 | 17.60 / 18.74 | 499.84 / 654.58 | 561.32 / 716.05 | 9961 | no |
| 183 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 5244 | 41.41 / 42.67 | 3.46 / 3.88 | 516.46 / 664.42 | 562.76 / 710.21 | 9959 | no |
| 184 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 5244 | 42.67 / 44.93 | 17.57 / 19.09 | 478.81 / 648.19 | 539.30 / 706.37 | 9959 | no |
| 185 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 5244 | 41.87 / 44.23 | 3.64 / 4.67 | 499.57 / 748.50 | 545.17 / 797.09 | 9959 | no |
| 186 | vidore_v3_industrial \| page_image \| bm25/text + d1-2b (text) | 5244 | - | 0.61 / 0.75 | 525.34 / 665.96 | 525.99 / 666.62 | 6133 | no |
| 187 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 2313 | 42.86 / 45.36 | 8.74 / 10.25 | 245.78 / 410.18 | 297.37 / 463.70 | 8996 | no |
| 188 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 2313 | 42.04 / 44.28 | 2.83 / 3.48 | 251.55 / 456.77 | 297.49 / 504.15 | 8995 | no |
| 189 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 2313 | 42.29 / 44.31 | 8.78 / 9.97 | 210.07 / 272.31 | 261.89 / 323.94 | 8995 | no |
| 190 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 2313 | 41.53 / 43.88 | 2.45 / 3.17 | 197.90 / 263.70 | 241.90 / 308.13 | 8995 | no |
| 191 | vidore_v3_pharmaceuticals \| page_image \| bm25/text + d1-2b (text) | 2313 | - | 0.44 / 0.52 | 258.82 / 455.39 | 259.27 / 455.86 | 6131 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag).

### vidore_v3_finance_en

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.653 | 0.848 (n=2) | 0.404 (n=3) | 0.353 (n=2) | 0.680 (n=9) | 0.567 (n=1) | 0.655 (n=11) | 0.658 (n=5) |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.618 | 0.992 (n=2) | 0.350 (n=3) | 0.453 (n=2) | 0.595 (n=9) | 0.164 (n=1) | 0.578 (n=11) | 0.721 (n=5) |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.610 | 0.990 (n=2) | 0.350 (n=3) | 0.394 (n=2) | 0.605 (n=9) | 0.164 (n=1) | 0.576 (n=11) | 0.698 (n=5) |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.588 | 0.713 (n=2) | 0.403 (n=3) | 0.425 (n=2) | 0.637 (n=9) | 0.620 (n=1) | 0.633 (n=11) | 0.487 (n=5) |
| page_image \| bm25/text + d1-2b (text) | 0.511 | 0.759 (n=2) | 0.447 (n=3) | 0.408 (n=2) | 0.530 (n=9) | 0.164 (n=1) | 0.508 (n=11) | 0.499 (n=5) |

### vidore_v3_industrial

| Pipeline | All | boolean | compare-contrast | extractive | multi-hop | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + d1-2b (text) | 0.579 | 0.529 (n=3) | 0.869 (n=6) | 0.826 (n=8) | 0.665 (n=2) | 0.120 (n=5) |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.461 | 0.556 (n=3) | 0.663 (n=6) | 0.469 (n=8) | 0.666 (n=2) | 0.252 (n=5) |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.461 | 0.541 (n=3) | 0.645 (n=6) | 0.460 (n=8) | 0.663 (n=2) | 0.295 (n=5) |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.439 | 0.519 (n=3) | 0.718 (n=6) | 0.412 (n=8) | 0.672 (n=2) | 0.209 (n=5) |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.414 | 0.500 (n=3) | 0.626 (n=6) | 0.474 (n=8) | 0.538 (n=2) | 0.185 (n=5) |

### vidore_v3_pharmaceuticals

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.523 | 0.474 (n=2) | 0.406 (n=2) | 0.413 (n=4) | 0.644 (n=10) | 0.126 (n=1) | 0.856 (n=5) | 0.286 (n=4) |
| page_image \| bm25/text + d1-2b (text) | 0.511 | 0.460 (n=2) | 0.486 (n=2) | 0.328 (n=4) | 0.578 (n=10) | 0.648 (n=1) | 0.768 (n=5) | 0.228 (n=4) |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.501 | 0.518 (n=2) | 0.402 (n=2) | 0.417 (n=4) | 0.626 (n=10) | 0.126 (n=1) | 0.847 (n=5) | 0.200 (n=4) |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.488 | 0.265 (n=2) | 0.471 (n=2) | 0.352 (n=4) | 0.611 (n=10) | 0.488 (n=1) | 0.814 (n=5) | 0.175 (n=4) |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.488 | 0.458 (n=2) | 0.439 (n=2) | 0.402 (n=4) | 0.604 (n=10) | 0.379 (n=1) | 0.814 (n=5) | 0.133 (n=4) |

## Skipped configs

Configs skipped at planning time (missing API keys, unsupported input modes) are not stored with the runs; pass the experiment file (`--plan`) to list them.

_No unfinished runs._

## Provenance

- Generated 2026-11-27 20:10 UTC by mmrag 0.1.0.dev0 from the database; 15 run(s); relevance policy `page`.
- Code version (exporter): `0.1.0.dev0+nogit`; runs were produced with: `0.0.0+unknown+nogit`.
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
| d1-2b | reranker | LiquidAI/d1-2B | `a6bce774e6dde338dcc3036ceb5d91f78bf4c19e` | local |
| embeddinggemma-2 | embedder | google/embeddinggemma-2 | `f9972ac22e696a105c482202646979e33e4b5a1e` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `6b32bbfc6661` | Linux 4.19.0-gvisor (x86_64) | unknown | 335.0 | cuda (NVIDIA L40S) | no |
