# Results report: phase2-hybrid

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens). The main table ranks runs that scored the dataset's full query set; runs on query samples (latency suites) are listed separately below it.

### vidore_v3_finance_en

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.564 [0.531, 0.597] | 0.664 | 0.717 | 0.488 | 309 | 199 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.561 [0.526, 0.598] | 0.639 | 0.724 | 0.488 | 309 | 212 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.560 [0.526, 0.595] | 0.653 | 0.705 | 0.501 | 309 | 198 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.560 [0.527, 0.597] | 0.636 | 0.726 | 0.494 | 309 | 194 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.559 [0.526, 0.594] | 0.640 | 0.721 | 0.489 | 309 | 214 |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.558 [0.523, 0.592] | 0.656 | 0.716 | 0.486 | 309 | 196 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.558 [0.523, 0.593] | 0.637 | 0.715 | 0.485 | 309 | 213 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.556 [0.521, 0.590] | 0.649 | 0.698 | 0.491 | 309 | 195 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.505 [0.472, 0.540] | 0.609 | 0.655 | 0.433 | 309 | 197 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.502 [0.468, 0.537] | 0.605 | 0.658 | 0.430 | 309 | 193 |

### vidore_v3_industrial

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.479 [0.437, 0.522] | 0.537 | 0.632 | 0.433 | 283 | 216 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.477 [0.434, 0.520] | 0.534 | 0.628 | 0.426 | 283 | 215 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.474 [0.433, 0.518] | 0.534 | 0.617 | 0.427 | 283 | 218 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.474 [0.431, 0.518] | 0.527 | 0.619 | 0.429 | 283 | 217 |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.464 [0.425, 0.505] | 0.549 | 0.588 | 0.429 | 283 | 202 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.454 [0.415, 0.495] | 0.551 | 0.574 | 0.421 | 283 | 201 |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.451 [0.410, 0.492] | 0.518 | 0.579 | 0.424 | 283 | 205 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.443 [0.402, 0.485] | 0.529 | 0.568 | 0.410 | 283 | 200 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.440 [0.401, 0.482] | 0.514 | 0.571 | 0.409 | 283 | 204 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.439 [0.398, 0.481] | 0.515 | 0.562 | 0.403 | 283 | 203 |

### vidore_v3_pharmaceuticals

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.613 [0.579, 0.650] | 0.680 | 0.748 | 0.534 | 364 | 208 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.610 [0.579, 0.645] | 0.675 | 0.748 | 0.545 | 364 | 219 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.609 [0.577, 0.644] | 0.676 | 0.740 | 0.542 | 364 | 220 |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.608 [0.575, 0.646] | 0.672 | 0.745 | 0.529 | 364 | 211 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.608 [0.577, 0.643] | 0.671 | 0.745 | 0.543 | 364 | 222 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.603 [0.572, 0.638] | 0.667 | 0.742 | 0.541 | 364 | 221 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.598 [0.566, 0.632] | 0.663 | 0.737 | 0.527 | 364 | 207 |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.597 [0.565, 0.633] | 0.662 | 0.737 | 0.526 | 364 | 210 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.581 [0.548, 0.616] | 0.661 | 0.709 | 0.513 | 364 | 206 |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.574 [0.540, 0.612] | 0.645 | 0.708 | 0.513 | 364 | 209 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

| Dataset | Chunker | Dim | Native image | OCR text | Caption |
| --- | --- | --- | --- | --- | --- |
| vidore_v3_finance_en | page_image | 768 | 0.505 [0.472, 0.540] | 0.560 [0.526, 0.595] | 0.564 [0.531, 0.597] |
| vidore_v3_industrial | page_image | 768 | 0.439 [0.398, 0.481] | 0.440 [0.401, 0.482] | 0.451 [0.410, 0.492] |
| vidore_v3_pharmaceuticals | page_image | 768 | 0.574 [0.540, 0.612] | 0.597 [0.565, 0.633] | 0.608 [0.575, 0.646] |

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

_No dense runs with embedder `embeddinggemma-2`._

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift | Queries |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.502 | 0.560 | 0.058 [0.033, 0.086] | 0.0010 | 0.031 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.556 | 0.561 | 0.005 [-0.018, 0.029] | 0.7043 | -0.010 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.505 | 0.558 | 0.053 [0.025, 0.080] | 0.0010 | 0.028 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.560 | 0.559 | -0.001 [-0.025, 0.025] | 0.9341 | -0.013 | 309 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.443 | 0.477 | 0.034 [0.012, 0.057] | 0.0020 | 0.004 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.454 | 0.479 | 0.024 [0.003, 0.046] | 0.0260 | -0.014 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.439 | 0.474 | 0.036 [0.012, 0.059] | 0.0060 | 0.012 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.441 | 0.474 | 0.034 [0.012, 0.058] | 0.0050 | 0.020 | 283 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.581 | 0.610 | 0.029 [0.011, 0.047] | 0.0030 | 0.014 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.598 | 0.609 | 0.011 [-0.007, 0.030] | 0.2328 | 0.013 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 0.574 | 0.603 | 0.029 [0.010, 0.049] | 0.0060 | 0.022 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.597 | 0.608 | 0.010 [-0.008, 0.029] | 0.2787 | 0.008 | 364 |

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on Apple M3, mps (Apple GPU (Metal)), 24.0 GB (`704eccf50125`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 193 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 2942 | 45.79 / 65.32 | 13.62 / 20.83 | - | 60.16 / 82.83 | 14834 | no |
| 194 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2942 | 38.21 / 1383.49 | 12.35 / 44.15 | 1543.15 / 17144.94 | 1592.28 / 18611.14 | 23553 | no |
| 195 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 2942 | 44.76 / 62.39 | 14.87 / 21.22 | - | 59.83 / 82.80 | 11039 | no |
| 196 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 2942 | 46.28 / 56.00 | 15.28 / 20.25 | - | 62.06 / 73.99 | 11032 | no |
| 197 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 2942 | 41.71 / 55.52 | 13.81 / 18.82 | - | 54.90 / 73.90 | 11037 | no |
| 198 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 2942 | 35.28 / 43.16 | 9.59 / 15.87 | - | 45.78 / 56.13 | 11024 | no |
| 199 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 2942 | 33.92 / 42.92 | 9.35 / 15.69 | - | 44.24 / 56.93 | 11023 | no |
| 200 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 5244 | 34.88 / 43.09 | 12.54 / 15.11 | - | 47.49 / 57.76 | 11030 | no |
| 201 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 5244 | 34.83 / 40.93 | 13.45 / 16.51 | - | 48.35 / 55.95 | 11027 | no |
| 202 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 5244 | 35.08 / 43.32 | 13.54 / 17.47 | - | 48.61 / 60.25 | 11028 | no |
| 203 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 5244 | 35.07 / 43.35 | 12.89 / 16.01 | - | 48.07 / 57.73 | 11027 | no |
| 204 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 5244 | 36.50 / 42.80 | 15.07 / 19.06 | - | 51.60 / 60.87 | 11027 | no |
| 205 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 5244 | 35.84 / 43.57 | 15.23 / 19.44 | - | 51.24 / 61.53 | 11037 | no |
| 206 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 2313 | 35.22 / 42.67 | 9.01 / 14.06 | - | 44.65 / 55.36 | 11024 | no |
| 207 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 2313 | 36.58 / 44.79 | 10.38 / 14.12 | - | 46.47 / 57.42 | 11024 | no |
| 208 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 2313 | 35.93 / 45.11 | 10.00 / 15.38 | - | 46.32 / 57.06 | 11024 | no |
| 209 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text | 2313 | 33.40 / 43.14 | 7.47 / 14.71 | - | 42.35 / 54.90 | 11024 | no |
| 210 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 2313 | 34.93 / 53.05 | 11.08 / 16.35 | - | 45.97 / 67.99 | 11026 | no |
| 211 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 2313 | 51.14 / 60.87 | 16.23 / 22.59 | - | 67.53 / 81.85 | 11032 | no |

### LOCAL on unknown, cuda (NVIDIA A10), 906.3 GB (`93a787358716`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 212 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2942 | 36.84 / 40.39 | 12.35 / 12.94 | 1552.68 / 1607.40 | 1601.80 / 1657.68 | 29047 | no |
| 213 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2942 | 39.79 / 40.85 | 12.47 / 13.21 | 1554.53 / 1606.95 | 1605.95 / 1659.20 | 29043 | no |
| 214 | vidore_v3_finance_en \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2942 | 39.98 / 41.39 | 13.07 / 13.84 | 1554.04 / 1606.77 | 1606.81 / 1659.90 | 29042 | no |
| 215 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 5244 | 40.84 / 42.28 | 20.87 / 22.24 | 1403.22 / 1589.21 | 1463.85 / 1649.66 | 29054 | no |
| 216 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 5244 | 40.30 / 42.76 | 21.49 / 22.35 | 1379.28 / 1591.96 | 1439.68 / 1652.27 | 29048 | no |
| 217 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 5244 | 38.27 / 41.27 | 21.99 / 22.73 | 1397.27 / 1588.22 | 1457.93 / 1648.85 | 29099 | no |
| 218 | vidore_v3_industrial \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 5244 | 38.73 / 42.30 | 22.10 / 22.95 | 1388.55 / 1591.60 | 1451.62 / 1653.25 | 29058 | no |
| 219 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2313 | 38.82 / 46.17 | 11.47 / 12.44 | 871.13 / 1397.55 | 922.88 / 1450.75 | 29052 | no |
| 220 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2313 | 37.45 / 40.86 | 10.31 / 10.91 | 792.87 / 1397.92 | 841.70 / 1445.72 | 14226 | no |
| 221 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2313 | 38.07 / 40.91 | 10.98 / 11.67 | 804.45 / 1407.49 | 852.62 / 1458.32 | 14225 | no |
| 222 | vidore_v3_pharmaceuticals \| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 2313 | 38.64 / 40.74 | 10.80 / 11.50 | 703.38 / 1400.11 | 751.30 / 1447.84 | 14228 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag). Only runs that scored the dataset's largest query set are ranked, so query samples don't crowd out full runs.

### vidore_v3_finance_en

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.564 | 0.686 (n=48) | 0.367 (n=52) | 0.626 (n=33) | 0.629 (n=136) | 0.460 (n=24) | 0.600 (n=101) | 0.452 (n=54) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.561 | 0.709 (n=48) | 0.356 (n=52) | 0.650 (n=33) | 0.603 (n=136) | 0.421 (n=24) | 0.577 (n=101) | 0.484 (n=54) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text | 0.560 | 0.706 (n=48) | 0.350 (n=52) | 0.633 (n=33) | 0.621 (n=136) | 0.421 (n=24) | 0.598 (n=101) | 0.463 (n=54) |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.560 | 0.700 (n=48) | 0.356 (n=52) | 0.660 (n=33) | 0.610 (n=136) | 0.445 (n=24) | 0.580 (n=101) | 0.462 (n=54) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.559 | 0.696 (n=48) | 0.354 (n=52) | 0.634 (n=33) | 0.603 (n=136) | 0.421 (n=24) | 0.594 (n=101) | 0.480 (n=54) |

### vidore_v3_industrial

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.479 | 0.571 (n=44) | 0.557 (n=29) | 0.400 (n=55) | 0.618 (n=125) | 0.420 (n=28) | 0.720 (n=29) | 0.195 (n=67) |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.477 | 0.577 (n=44) | 0.541 (n=29) | 0.391 (n=55) | 0.613 (n=125) | 0.428 (n=28) | 0.713 (n=29) | 0.181 (n=67) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.474 | 0.554 (n=44) | 0.557 (n=29) | 0.388 (n=55) | 0.617 (n=125) | 0.426 (n=28) | 0.734 (n=29) | 0.185 (n=67) |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.474 | 0.559 (n=44) | 0.551 (n=29) | 0.380 (n=55) | 0.617 (n=125) | 0.433 (n=28) | 0.735 (n=29) | 0.181 (n=67) |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.464 | 0.511 (n=44) | 0.531 (n=29) | 0.406 (n=55) | 0.584 (n=125) | 0.439 (n=28) | 0.736 (n=29) | 0.216 (n=67) |

### vidore_v3_pharmaceuticals

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.613 | 0.685 (n=38) | 0.644 (n=59) | 0.676 (n=58) | 0.694 (n=102) | 0.620 (n=35) | 0.768 (n=50) | 0.495 (n=144) |
| page_image \| hybrid embeddinggemma-2/image/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.610 | 0.699 (n=38) | 0.626 (n=59) | 0.660 (n=58) | 0.686 (n=102) | 0.638 (n=35) | 0.803 (n=50) | 0.499 (n=144) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.609 | 0.698 (n=38) | 0.622 (n=59) | 0.663 (n=58) | 0.699 (n=102) | 0.638 (n=35) | 0.798 (n=50) | 0.487 (n=144) |
| page_image \| hybrid embeddinggemma-2/caption/d768 + bm25/text | 0.608 | 0.682 (n=38) | 0.643 (n=59) | 0.658 (n=58) | 0.676 (n=102) | 0.610 (n=35) | 0.768 (n=50) | 0.501 (n=144) |
| page_image \| hybrid embeddinggemma-2/text/d768 + bm25/text + bge-reranker-v2-m3 (text) | 0.608 | 0.693 (n=38) | 0.615 (n=59) | 0.662 (n=58) | 0.694 (n=102) | 0.646 (n=35) | 0.804 (n=50) | 0.487 (n=144) |

## Skipped configs

Configs skipped at planning time (missing API keys, unsupported input modes) are not stored with the runs; pass the experiment file (`--plan`) to list them.

_No unfinished runs._

## Provenance

- Generated 2026-12-16 00:21 UTC by mmrag 0.1.0.dev0 from the database; 30 run(s); relevance policy `page`.
- Code version (exporter): `0.1.0.dev0+78b685699ccc.dirty`; runs were produced with: `0.0.0+unknown+nogit`, `0.1.0.dev0+29445e734b20`, `0.1.0.dev0+29445e734b20.dirty`, `0.1.0.dev0+cd51f8bb04fb`.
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
| bge-reranker-v2-m3 | reranker | BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | local |
| embeddinggemma-2 | embedder | google/embeddinggemma-2 | `f9972ac22e696a105c482202646979e33e4b5a1e` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `704eccf50125` | Darwin 25.0.0 (arm64) | Apple M3 | 24.0 | mps (Apple GPU (Metal)) | no |
| `93a787358716` | Linux 4.19.0-gvisor (x86_64) | unknown | 906.3 | cuda (NVIDIA A10) | no |
