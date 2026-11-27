# Results report: phase1-latency

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens).

### vidore_v3_finance_en

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 | 0.623 [0.541, 0.702] | 0.705 | 0.781 | 0.557 | 151 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.612 [0.536, 0.691] | 0.693 | 0.765 | 0.570 | 152 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.602 [0.524, 0.687] | 0.668 | 0.774 | 0.560 | 154 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.586 [0.506, 0.667] | 0.636 | 0.779 | 0.532 | 148 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.582 [0.497, 0.661] | 0.653 | 0.773 | 0.495 | 153 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.575 [0.486, 0.651] | 0.639 | 0.751 | 0.513 | 156 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.553 [0.457, 0.639] | 0.600 | 0.730 | 0.505 | 150 |
| page_image \| bm25/text | 0.549 [0.459, 0.636] | 0.603 | 0.727 | 0.490 | 155 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.513 [0.421, 0.607] | 0.570 | 0.713 | 0.437 | 147 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.459 [0.364, 0.553] | 0.502 | 0.641 | 0.402 | 149 |

### vidore_v3_industrial

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.488 [0.378, 0.595] | 0.548 | 0.614 | 0.437 | 166 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.433 [0.333, 0.536] | 0.477 | 0.594 | 0.383 | 158 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.425 [0.328, 0.526] | 0.484 | 0.571 | 0.382 | 162 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.416 [0.315, 0.516] | 0.477 | 0.527 | 0.392 | 164 |
| page_image \| bm25/text | 0.405 [0.307, 0.510] | 0.509 | 0.483 | 0.397 | 165 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.387 [0.287, 0.493] | 0.416 | 0.525 | 0.357 | 160 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.371 [0.274, 0.468] | 0.446 | 0.454 | 0.382 | 161 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.367 [0.267, 0.470] | 0.423 | 0.469 | 0.320 | 157 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.304 [0.214, 0.396] | 0.403 | 0.367 | 0.293 | 163 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.294 [0.207, 0.389] | 0.373 | 0.387 | 0.288 | 159 |

### vidore_v3_pharmaceuticals

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.646 [0.561, 0.735] | 0.690 | 0.827 | 0.583 | 176 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.643 [0.557, 0.733] | 0.710 | 0.791 | 0.572 | 170 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.639 [0.553, 0.731] | 0.698 | 0.804 | 0.573 | 174 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.636 [0.550, 0.724] | 0.697 | 0.795 | 0.570 | 168 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.636 [0.548, 0.727] | 0.699 | 0.800 | 0.568 | 172 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.589 [0.504, 0.679] | 0.695 | 0.716 | 0.510 | 171 |
| page_image \| bm25/text | 0.579 [0.501, 0.667] | 0.671 | 0.718 | 0.521 | 175 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.571 [0.486, 0.661] | 0.670 | 0.700 | 0.539 | 167 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.565 [0.475, 0.662] | 0.631 | 0.721 | 0.514 | 173 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.535 [0.447, 0.620] | 0.650 | 0.657 | 0.481 | 169 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

| Dataset | Chunker | Dim | Native image | OCR text | Caption |
| --- | --- | --- | --- | --- | --- |
| vidore_v3_finance_en | page_image | 768 | 0.513 [0.421, 0.607] | 0.623 [0.541, 0.702] | pending |
| vidore_v3_finance_en | page_image | 256 | 0.459 [0.364, 0.553] | 0.582 [0.497, 0.661] | pending |
| vidore_v3_industrial | page_image | 768 | 0.367 [0.267, 0.470] | 0.371 [0.274, 0.468] | pending |
| vidore_v3_industrial | page_image | 256 | 0.294 [0.207, 0.389] | 0.304 [0.214, 0.396] | pending |
| vidore_v3_pharmaceuticals | page_image | 768 | 0.571 [0.486, 0.661] | 0.589 [0.504, 0.679] | pending |
| vidore_v3_pharmaceuticals | page_image | 256 | 0.535 [0.447, 0.620] | 0.565 [0.475, 0.662] | pending |

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

### vidore_v3_finance_en / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.513 [0.421, 0.607] | 9.97 | 2942 |
| 256 | truncated | 0.459 [0.364, 0.553] | 3.47 | 2942 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4591, 0.5133]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 11.468
    line [3.4712, 9.9726]
```

### vidore_v3_finance_en / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.623 [0.541, 0.702] | 10.72 | 2942 |
| 256 | truncated | 0.582 [0.497, 0.661] | 3.24 | 2942 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.5818, 0.6234]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 12.325
    line [3.2385, 10.7171]
```

### vidore_v3_industrial / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.367 [0.267, 0.470] | 17.26 | 5244 |
| 256 | truncated | 0.294 [0.207, 0.389] | 4.34 | 5244 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2936, 0.3665]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 19.851
    line [4.3369, 17.2621]
```

### vidore_v3_industrial / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.371 [0.274, 0.468] | 16.54 | 5244 |
| 256 | truncated | 0.304 [0.214, 0.396] | 4.36 | 5244 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.3044, 0.3708]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 19.022
    line [4.3648, 16.5407]
```

### vidore_v3_pharmaceuticals / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.571 [0.486, 0.661] | 9.14 | 2313 |
| 256 | truncated | 0.535 [0.447, 0.620] | 2.60 | 2313 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.5346, 0.5713]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 10.512
    line [2.5995, 9.1406]
```

### vidore_v3_pharmaceuticals / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.589 [0.504, 0.679] | 9.47 | 2313 |
| 256 | truncated | 0.565 [0.475, 0.662] | 3.25 | 2313 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [256, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.5651, 0.5886]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [256, 768]
    y-axis "ms" 0 --> 10.887
    line [3.2516, 9.4668]
```

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.513 | 0.586 | 0.073 [0.011, 0.151] | 0.0430 | 0.066 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.459 | 0.553 | 0.094 [0.039, 0.155] | 0.0020 | 0.098 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.623 | 0.612 | -0.011 [-0.058, 0.042] | 0.6783 | -0.012 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.582 | 0.602 | 0.020 [-0.029, 0.079] | 0.4565 | 0.015 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.549 | 0.575 | 0.026 [-0.027, 0.085] | 0.3666 | 0.036 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.367 | 0.433 | 0.066 [0.022, 0.115] | 0.0100 | 0.053 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.294 | 0.387 | 0.094 [0.042, 0.146] | 0.0010 | 0.043 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.371 | 0.425 | 0.055 [0.011, 0.099] | 0.0190 | 0.037 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.304 | 0.416 | 0.111 [0.063, 0.160] | 0.0010 | 0.074 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.405 | 0.488 | 0.083 [0.041, 0.124] | 0.0010 | 0.039 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.571 | 0.636 | 0.065 [0.004, 0.125] | 0.0280 | 0.028 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.535 | 0.643 | 0.109 [0.044, 0.177] | 0.0010 | 0.060 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.589 | 0.636 | 0.047 [0.004, 0.095] | 0.0310 | 0.003 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.565 | 0.639 | 0.074 [0.013, 0.137] | 0.0190 | 0.067 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.579 | 0.646 | 0.067 [0.023, 0.113] | 0.0070 | 0.019 |

## Latency

Per query, concurrency as recorded per run; p50 / p95 in ms over the stored repetitions (warm-up excluded). Model load is the cold start, recorded separately. Local and API runs are listed separately and never ranked against each other; `search` includes the database round trip.

### LOCAL on unknown, cuda (NVIDIA L40S), 335.0 GB (`6b32bbfc6661`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 147 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 | 2942 | 42.72 / 45.54 | 9.97 / 11.15 | - | 52.91 / 55.98 | 9584 | no |
| 148 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 2942 | 44.19 / 60.06 | 10.70 / 15.77 | 519.15 / 568.10 | 573.93 / 638.76 | 13683 | no |
| 149 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d256 | 2942 | 47.77 / 78.73 | 3.47 / 6.57 | - | 51.59 / 82.87 | 9584 | no |
| 150 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 2942 | 44.18 / 67.08 | 3.32 / 5.62 | 554.78 / 573.74 | 605.77 / 625.61 | 11767 | no |
| 151 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 | 2942 | 44.45 / 46.50 | 10.72 / 12.15 | - | 55.34 / 58.75 | 9585 | no |
| 152 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 2942 | 43.64 / 49.35 | 10.95 / 12.07 | 531.36 / 549.97 | 586.32 / 606.49 | 11643 | no |
| 153 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d256 | 2942 | 44.44 / 46.38 | 3.24 / 3.63 | - | 47.77 / 49.74 | 9584 | no |
| 154 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 2942 | 44.14 / 46.40 | 3.46 / 3.85 | 528.94 / 544.01 | 576.52 / 593.17 | 11752 | no |
| 155 | vidore_v3_finance_en \| page_image \| bm25/text | 2942 | - | 0.39 / 0.48 | - | 0.39 / 0.48 | 19 | no |
| 156 | vidore_v3_finance_en \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 2942 | - | 0.67 / 0.87 | 549.33 / 577.44 | 550.01 / 578.10 | 2040 | no |
| 157 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 | 5244 | 44.69 / 47.42 | 17.26 / 18.24 | - | 62.02 / 65.05 | 3191 | no |
| 158 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 5244 | 44.24 / 46.93 | 17.20 / 17.98 | 474.39 / 544.72 | 535.77 / 606.33 | 5374 | no |
| 159 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d256 | 5244 | 44.63 / 47.10 | 4.34 / 4.83 | - | 48.94 / 51.47 | 3190 | no |
| 160 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 5244 | 44.20 / 47.03 | 4.37 / 4.77 | 483.28 / 549.36 | 531.39 / 599.62 | 5302 | no |
| 161 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 | 5244 | 43.44 / 46.68 | 16.54 / 17.94 | - | 59.95 / 64.31 | 3190 | no |
| 162 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 5244 | 44.06 / 47.56 | 17.46 / 18.44 | 456.09 / 529.41 | 519.38 / 591.33 | 6451 | no |
| 163 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d256 | 5244 | 45.79 / 49.21 | 4.36 / 5.21 | - | 50.41 / 53.89 | 3190 | no |
| 164 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 5244 | 44.21 / 47.00 | 4.27 / 4.80 | 475.34 / 539.93 | 524.55 / 588.30 | 5415 | no |
| 165 | vidore_v3_industrial \| page_image \| bm25/text | 5244 | - | 0.50 / 0.64 | - | 0.50 / 0.65 | 23 | no |
| 166 | vidore_v3_industrial \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 5244 | - | 0.70 / 0.82 | 475.21 / 531.84 | 475.93 / 532.51 | 2181 | no |
| 167 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 | 2313 | 44.30 / 47.82 | 9.14 / 10.08 | - | 53.69 / 57.44 | 3464 | no |
| 168 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 2313 | 44.16 / 46.90 | 9.15 / 9.95 | 247.73 / 409.05 | 300.29 / 461.61 | 5579 | no |
| 169 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d256 | 2313 | 43.08 / 46.72 | 2.60 / 3.23 | - | 45.94 / 49.41 | 3463 | no |
| 170 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 2313 | 45.22 / 48.70 | 3.14 / 4.04 | 249.69 / 421.04 | 299.53 / 472.06 | 5642 | no |
| 171 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 | 2313 | 46.77 / 52.33 | 9.47 / 12.21 | - | 56.88 / 63.94 | 3464 | no |
| 172 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 2313 | 45.84 / 55.04 | 9.53 / 12.52 | 161.80 / 414.52 | 219.45 / 477.11 | 6236 | no |
| 173 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d256 | 2313 | 46.73 / 52.34 | 3.25 / 4.14 | - | 50.06 / 55.48 | 3464 | no |
| 174 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 2313 | 45.99 / 51.20 | 3.24 / 4.64 | 196.63 / 440.78 | 245.46 / 491.22 | 6051 | no |
| 175 | vidore_v3_pharmaceuticals \| page_image \| bm25/text | 2313 | - | 0.37 / 0.61 | - | 0.37 / 0.61 | 22 | no |
| 176 | vidore_v3_pharmaceuticals \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 2313 | - | 0.53 / 0.67 | 288.43 / 489.85 | 289.13 / 490.36 | 2332 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag).

### vidore_v3_finance_en

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 | 0.623 | 0.792 (n=7) | 0.609 (n=4) | 0.787 (n=4) | 0.625 (n=23) | 0.440 (n=6) | 0.643 (n=21) | 0.558 (n=9) |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.612 | 0.734 (n=7) | 0.471 (n=4) | 0.708 (n=4) | 0.594 (n=23) | 0.484 (n=6) | 0.646 (n=21) | 0.622 (n=9) |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.602 | 0.732 (n=7) | 0.496 (n=4) | 0.798 (n=4) | 0.603 (n=23) | 0.384 (n=6) | 0.640 (n=21) | 0.603 (n=9) |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.586 | 0.648 (n=7) | 0.386 (n=4) | 0.706 (n=4) | 0.564 (n=23) | 0.550 (n=6) | 0.638 (n=21) | 0.603 (n=9) |
| page_image \| dense embeddinggemma-2/text/d256 | 0.582 | 0.747 (n=7) | 0.557 (n=4) | 0.808 (n=4) | 0.607 (n=23) | 0.380 (n=6) | 0.578 (n=21) | 0.543 (n=9) |

### vidore_v3_industrial

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.488 | 0.497 (n=4) | 0.759 (n=8) | 0.582 (n=7) | 0.757 (n=22) | 0.373 (n=5) | 0.823 (n=3) | 0.100 (n=14) |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.433 | 0.514 (n=4) | 0.650 (n=8) | 0.569 (n=7) | 0.595 (n=22) | 0.373 (n=5) | 0.823 (n=3) | 0.132 (n=14) |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.425 | 0.462 (n=4) | 0.631 (n=8) | 0.542 (n=7) | 0.600 (n=22) | 0.373 (n=5) | 0.823 (n=3) | 0.143 (n=14) |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.416 | 0.470 (n=4) | 0.634 (n=8) | 0.543 (n=7) | 0.602 (n=22) | 0.323 (n=5) | 0.667 (n=3) | 0.120 (n=14) |
| page_image \| bm25/text | 0.405 | 0.483 (n=4) | 0.626 (n=8) | 0.476 (n=7) | 0.639 (n=22) | 0.371 (n=5) | 0.765 (n=3) | 0.043 (n=14) |

### vidore_v3_pharmaceuticals

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.646 | 0.621 (n=6) | 0.771 (n=9) | 0.757 (n=11) | 0.711 (n=22) | 0.507 (n=3) | 0.754 (n=9) | 0.439 (n=11) |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.643 | 0.607 (n=6) | 0.745 (n=9) | 0.794 (n=11) | 0.733 (n=22) | 0.418 (n=3) | 0.785 (n=9) | 0.427 (n=11) |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.639 | 0.603 (n=6) | 0.747 (n=9) | 0.789 (n=11) | 0.728 (n=22) | 0.460 (n=3) | 0.788 (n=9) | 0.409 (n=11) |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.636 | 0.577 (n=6) | 0.754 (n=9) | 0.794 (n=11) | 0.723 (n=22) | 0.418 (n=3) | 0.773 (n=9) | 0.423 (n=11) |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.636 | 0.563 (n=6) | 0.754 (n=9) | 0.764 (n=11) | 0.714 (n=22) | 0.484 (n=3) | 0.774 (n=9) | 0.429 (n=11) |

## Skipped configs

Configs skipped at planning time (missing API keys, unsupported input modes) are not stored with the runs; pass the experiment file (`--plan`) to list them.

_No unfinished runs._

## Provenance

- Generated 2026-11-27 20:10 UTC by mmrag 0.1.0.dev0 from the database; 30 run(s); relevance policy `page`.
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
| bge-reranker-v2-m3 | reranker | BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | local |
| embeddinggemma-2 | embedder | google/embeddinggemma-2 | `f9972ac22e696a105c482202646979e33e4b5a1e` | local |

**Hardware**

| Fingerprint | OS | CPU | RAM (GB) | Device | Docker |
| --- | --- | --- | --- | --- | --- |
| `6b32bbfc6661` | Linux 4.19.0-gvisor (x86_64) | unknown | 335.0 | cuda (NVIDIA L40S) | no |
