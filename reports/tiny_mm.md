# Results report: tiny-mm

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens).

### tiny_mm

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 | 10 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 2 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 13 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 17 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 20 |
| fixed_tokens \| bm25/text + bge-reranker-v2-m3 (text) | 0.988 [0.965, 1.000] | 1.000 | 1.000 | 1.000 | 24 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.980 [0.940, 1.000] | 1.000 | 1.000 | 1.000 | 12 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.980 [0.940, 1.000] | 1.000 | 1.000 | 1.000 | 19 |
| page_image \| bm25/text | 0.969 [0.908, 1.000] | 1.000 | 0.958 | 1.000 | 16 |
| fixed_tokens \| bm25/text | 0.969 [0.908, 1.000] | 1.000 | 0.958 | 1.000 | 23 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.968 [0.905, 1.000] | 1.000 | 0.958 | 1.000 | 15 |
| fixed_tokens \| dense embeddinggemma-2/text/d256 | 0.968 [0.905, 1.000] | 1.000 | 0.958 | 1.000 | 22 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.958 [0.875, 1.000] | 1.000 | 0.944 | 1.000 | 9 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.958 [0.875, 1.000] | 1.000 | 0.944 | 1.000 | 14 |
| page_image \| bm25/text + d1-2b (text) | 0.958 [0.875, 1.000] | 1.000 | 0.944 | 1.000 | 18 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.958 [0.875, 1.000] | 1.000 | 0.944 | 1.000 | 21 |
| fixed_tokens \| bm25/text + d1-2b (text) | 0.958 [0.875, 1.000] | 1.000 | 0.944 | 1.000 | 25 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.958 [0.896, 1.000] | 1.000 | 0.958 | 1.000 | 1 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.934 [0.844, 1.000] | 1.000 | 0.944 | 1.000 | 5 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

| Dataset | Chunker | Dim | Native image | OCR text | Caption |
| --- | --- | --- | --- | --- | --- |
| tiny_mm | fixed_tokens | 768 | n/a | 0.980 [0.940, 1.000] | pending |
| tiny_mm | fixed_tokens | 256 | n/a | 0.968 [0.905, 1.000] | pending |
| tiny_mm | page_image | 768 | 0.958 [0.896, 1.000] | 0.980 [0.940, 1.000] | pending |
| tiny_mm | page_image | 256 | 0.934 [0.844, 1.000] | 0.968 [0.905, 1.000] | pending |

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

### tiny_mm / fixed_tokens / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.980 [0.940, 1.000] | 3.24 | 30 |
| 256 | truncated | 0.968 [0.905, 1.000] | 3.38 | 30 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.9683, 0.9800]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 3.885
    line [3.3781, 3.2413]
```

### tiny_mm / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.958 [0.896, 1.000] | 4.44 | 30 |
| 256 | truncated | 0.934 [0.844, 1.000] | 3.07 | 30 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.9340, 0.9576]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 5.110
    line [3.0743, 4.4431]
```

### tiny_mm / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.980 [0.940, 1.000] | 3.53 | 30 |
| 256 | truncated | 0.968 [0.905, 1.000] | 3.45 | 30 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.9683, 0.9800]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (tiny_mm)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 4.059
    line [3.4544, 3.5298]
```

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.958 | 0.988 | 0.031 [0.000, 0.092] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.980 | 0.988 | 0.008 [0.000, 0.025] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.969 | 0.988 | 0.019 [-0.023, 0.092] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.980 | 0.988 | 0.008 [0.000, 0.025] | 1.0000 | 0.000 |
| tiny_mm | bge-reranker-v2-m3 (text input) | fixed_tokens \| bm25/text | 0.969 | 0.988 | 0.019 [-0.023, 0.092] | 1.0000 | 0.000 |
| tiny_mm | d1-2b (image input) | page_image \| dense embeddinggemma-2/image/d768 | 0.958 | 1.000 | 0.042 [0.000, 0.104] | 0.4985 | 0.000 |
| tiny_mm | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.958 | 0.958 | 0.001 [-0.113, 0.097] | 1.0000 | 0.000 |
| tiny_mm | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.980 | 0.958 | -0.022 [-0.125, 0.060] | 1.0000 | 0.000 |
| tiny_mm | d1-2b (text input) | page_image \| bm25/text | 0.969 | 0.958 | -0.011 [-0.125, 0.092] | 1.0000 | 0.000 |
| tiny_mm | d1-2b (text input) | fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.980 | 0.958 | -0.022 [-0.125, 0.060] | 1.0000 | 0.000 |
| tiny_mm | d1-2b (text input) | fixed_tokens \| bm25/text | 0.969 | 0.958 | -0.011 [-0.125, 0.092] | 1.0000 | 0.000 |

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on Apple M3, mps (Apple GPU (Metal)), 24.0 GB (`704eccf50125`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 | 30 | 51.72 / 122.91 | 4.44 / 7.65 | - | 57.14 / 129.21 | 4 | no |
| 2 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 30 | 296.38 / 651.14 | 24.24 / 62.13 | 1112.76 / 1749.10 | 1517.57 / 2486.83 | 10006 | no |
| 5 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d256 | 30 | 37.59 / 49.68 | 3.07 / 5.31 | - | 41.36 / 53.86 | 6752 | no |
| 9 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 30 | 148.46 / 193.14 | 6.25 / 11.70 | 8637.62 / 9371.92 | 8806.27 / 9555.78 | 22109 | no |
| 10 | tiny_mm \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 30 | 1026.15 / 1329.03 | 9.16 / 27.45 | 49376.67 / 50911.08 | 50382.90 / 51916.69 | 61903 | no |
| 12 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d768 | 30 | 33.39 / 40.75 | 3.53 / 4.20 | - | 36.83 / 44.20 | 1796 | no |
| 13 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 30 | 39.92 / 47.45 | 3.73 / 7.12 | 585.87 / 656.92 | 632.80 / 703.59 | 5353 | no |
| 14 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 30 | 90.14 / 123.89 | 3.42 / 6.31 | 8707.35 / 11684.72 | 8798.78 / 11798.75 | 12371 | no |
| 15 | tiny_mm \| page_image \| dense embeddinggemma-2/text/d256 | 30 | 41.52 / 54.04 | 3.45 / 4.53 | - | 44.88 / 57.20 | 1799 | no |
| 16 | tiny_mm \| page_image \| bm25/text | 30 | - | 0.07 / 0.11 | - | 0.07 / 0.11 | 5 | no |
| 17 | tiny_mm \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 30 | - | 0.51 / 1.10 | 677.32 / 1599.45 | 678.09 / 1600.04 | 3269 | no |
| 18 | tiny_mm \| page_image \| bm25/text + d1-2b (text) | 30 | - | 0.47 / 0.71 | 4898.43 / 8782.43 | 4898.90 / 8783.11 | 12646 | no |
| 19 | tiny_mm \| fixed_tokens \| dense embeddinggemma-2/text/d768 | 30 | 34.40 / 42.32 | 3.24 / 3.84 | - | 37.81 / 45.27 | 2632 | no |
| 20 | tiny_mm \| fixed_tokens \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 30 | 53.43 / 68.87 | 3.97 / 5.37 | 986.23 / 1306.94 | 1055.58 / 1369.42 | 6907 | no |
| 21 | tiny_mm \| fixed_tokens \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 30 | 165.89 / 199.54 | 6.05 / 10.88 | 8565.69 / 8874.84 | 8754.67 / 9050.41 | 17025 | no |
| 22 | tiny_mm \| fixed_tokens \| dense embeddinggemma-2/text/d256 | 30 | 38.09 / 45.89 | 3.38 / 4.33 | - | 40.75 / 49.08 | 2632 | no |
| 23 | tiny_mm \| fixed_tokens \| bm25/text | 30 | - | 0.08 / 0.30 | - | 0.08 / 0.30 | 16 | no |
| 24 | tiny_mm \| fixed_tokens \| bm25/text + bge-reranker-v2-m3 (text) | 30 | - | 0.55 / 0.85 | 619.21 / 1124.80 | 619.91 / 1125.24 | 4148 | no |
| 25 | tiny_mm \| fixed_tokens \| bm25/text + d1-2b (text) | 30 | - | 0.49 / 0.74 | 4807.70 / 8907.03 | 4808.34 / 8908.39 | 12469 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag).

### tiny_mm

_No `query_type:*` tags on this dataset's queries._

## Skipped configs

| Config | Reason |
| --- | --- |
| run 3: tiny_mm \| page_image \| embeddinggemma-2/image/d768 \| d1-2b/text | status cancelled: superseded by a trimmed tiny_mm.yaml |
| run 4: tiny_mm \| page_image \| embeddinggemma-2/image/d768 \| d1-2b/image | status cancelled: superseded by a trimmed tiny_mm.yaml |
| run 6: tiny_mm \| page_image \| embeddinggemma-2/image/d256 \| bge-reranker-v2-m3/text | status cancelled: superseded by a trimmed tiny_mm.yaml |
| run 7: tiny_mm \| page_image \| embeddinggemma-2/image/d256 \| d1-2b/text | status cancelled: superseded by a trimmed tiny_mm.yaml |
| run 8: tiny_mm \| page_image \| embeddinggemma-2/image/d256 \| d1-2b/image | status cancelled: superseded by a trimmed tiny_mm.yaml |
| run 11: tiny_mm \| page_image \| embeddinggemma-2/image/d256 \| d1-2b/text | status cancelled: superseded by a trimmed tiny_mm.yaml |

## Provenance

- Generated 2026-11-21 18:43 UTC by mmrag 0.1.0.dev0 from the database; 19 run(s); relevance policy `page`.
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
| d1-2b | reranker | LiquidAI/d1-2B | `a6bce774e6dde338dcc3036ceb5d91f78bf4c19e` | local |
| embeddinggemma-2 | embedder | google/embeddinggemma-2 | `f9972ac22e696a105c482202646979e33e4b5a1e` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `704eccf50125` | Darwin 25.0.0 (arm64) | Apple M3 | 24.0 | mps (Apple GPU (Metal)) | no |
