# Results report: phase1-core, phase1-d1, phase1-d1-full, phase1-latency, phase1-latency-d1, phase1-rerank-image

## Headline: nDCG@10 per dataset and pipeline

Relevance policy `page`; final stage (reranked when a reranker is part of the pipeline). nDCG@10 with a 95% bootstrap CI over queries. Recall@Budget is evidence recall within 4000 tokens (an image chunk costs a fixed number of tokens). The main table ranks runs that scored the dataset's full query set; runs on query samples (latency suites) are listed separately below it.

### scifact

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.846 [0.810, 0.880] | 0.932 | 0.826 | 0.940 | 300 | 122 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.845 [0.810, 0.879] | 0.935 | 0.823 | 0.937 | 300 | 116 |
| fixed_tokens \| dense embeddinggemma-2/text/d512 | 0.843 [0.805, 0.878] | 0.919 | 0.827 | 0.930 | 300 | 123 |
| page_image \| dense embeddinggemma-2/text/d512 | 0.843 [0.806, 0.878] | 0.920 | 0.826 | 0.920 | 300 | 118 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.829 [0.792, 0.866] | 0.910 | 0.810 | 0.907 | 300 | 119 |
| fixed_tokens \| dense embeddinggemma-2/text/d256 | 0.828 [0.790, 0.865] | 0.910 | 0.809 | 0.908 | 300 | 124 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.789 [0.751, 0.823] | 0.925 | 0.753 | 0.938 | 300 | 127 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.777 [0.738, 0.811] | 0.913 | 0.743 | 0.914 | 300 | 117 |
| page_image \| dense embeddinggemma-2/text/d128 | 0.776 [0.731, 0.817] | 0.854 | 0.759 | 0.859 | 300 | 120 |
| fixed_tokens \| dense embeddinggemma-2/text/d128 | 0.774 [0.729, 0.815] | 0.854 | 0.756 | 0.864 | 300 | 125 |
| page_image \| bm25/text + d1-2b (text) | 0.745 [0.704, 0.786] | 0.851 | 0.721 | 0.851 | 300 | 128 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.733 [0.688, 0.772] | 0.836 | 0.710 | 0.839 | 300 | 121 |
| page_image \| bm25/text | 0.686 [0.641, 0.727] | 0.819 | 0.652 | 0.827 | 300 | 51 |
| fixed_tokens \| bm25/text | 0.686 [0.639, 0.726] | 0.817 | 0.652 | 0.835 | 300 | 126 |

### vidore_v3_finance_en

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.614 [0.579, 0.649] | 0.677 | 0.782 | 0.544 | 309 | 36 |
| page_image \| bm25/text + d1-2b (text) | 0.577 [0.540, 0.612] | 0.630 | 0.768 | 0.518 | 309 | 45 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.566 [0.533, 0.602] | 0.611 | 0.755 | 0.502 | 309 | 30 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.548 [0.515, 0.583] | 0.621 | 0.700 | 0.486 | 309 | 35 |
| page_image \| dense embeddinggemma-2/caption/d768 | 0.543 [0.507, 0.580] | 0.612 | 0.695 | 0.485 | 309 | 52 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.537 [0.500, 0.576] | 0.599 | 0.711 | 0.475 | 309 | 44 |
| page_image \| dense embeddinggemma-2/caption/d512 | 0.531 [0.496, 0.568] | 0.606 | 0.677 | 0.481 | 309 | 40 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.527 [0.494, 0.561] | 0.623 | 0.680 | 0.485 | 309 | 34 |
| page_image \| dense embeddinggemma-2/text/d512 | 0.521 [0.487, 0.556] | 0.615 | 0.671 | 0.476 | 309 | 37 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.517 [0.482, 0.556] | 0.578 | 0.684 | 0.459 | 309 | 28 |
| page_image \| dense embeddinggemma-2/caption/d256 | 0.492 [0.458, 0.527] | 0.586 | 0.627 | 0.438 | 309 | 41 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.487 [0.454, 0.523] | 0.583 | 0.650 | 0.435 | 309 | 38 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.485 [0.453, 0.519] | 0.573 | 0.665 | 0.559 | 309 | 54 |
| fixed_tokens \| dense embeddinggemma-2/text/d512 | 0.477 [0.445, 0.512] | 0.569 | 0.649 | 0.554 | 309 | 55 |
| page_image \| bm25/caption | 0.476 [0.439, 0.514] | 0.567 | 0.618 | 0.426 | 309 | 53 |
| page_image \| bm25/text | 0.467 [0.430, 0.504] | 0.556 | 0.610 | 0.424 | 309 | 43 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.445 [0.411, 0.483] | 0.534 | 0.603 | 0.401 | 309 | 27 |
| page_image \| dense embeddinggemma-2/image/d512 | 0.443 [0.406, 0.480] | 0.534 | 0.595 | 0.400 | 309 | 31 |
| fixed_tokens \| dense embeddinggemma-2/text/d256 | 0.442 [0.409, 0.476] | 0.528 | 0.609 | 0.516 | 309 | 56 |
| page_image \| dense embeddinggemma-2/caption/d128 | 0.442 [0.407, 0.478] | 0.528 | 0.582 | 0.396 | 309 | 42 |
| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 0.431 [0.394, 0.469] | 0.489 | 0.646 | 0.467 | 309 | 58 |
| page_image \| dense embeddinggemma-2/text/d128 | 0.428 [0.393, 0.466] | 0.509 | 0.584 | 0.384 | 309 | 39 |
| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 0.416 [0.378, 0.453] | 0.478 | 0.622 | 0.455 | 309 | 59 |
| fixed_tokens \| bm25/text | 0.413 [0.376, 0.451] | 0.499 | 0.562 | 0.483 | 309 | 62 |
| fixed_tokens \| dense embeddinggemma-2/text/d128 | 0.412 [0.378, 0.448] | 0.497 | 0.579 | 0.479 | 309 | 57 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.401 [0.366, 0.438] | 0.489 | 0.536 | 0.354 | 309 | 32 |
| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 0.373 [0.336, 0.411] | 0.434 | 0.570 | 0.413 | 309 | 60 |
| fixed_tokens \| bm25/caption | 0.366 [0.329, 0.406] | 0.429 | 0.544 | 0.412 | 309 | 63 |
| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 0.341 [0.304, 0.378] | 0.403 | 0.522 | 0.384 | 309 | 61 |
| page_image \| dense embeddinggemma-2/image/d128 | 0.308 [0.275, 0.342] | 0.383 | 0.434 | 0.276 | 309 | 33 |

Runs on query samples (20, 50, 60 queries), ranked only against each other: a sample's score is not comparable with the full set's.

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 0.607 [0.529, 0.677] | 0.654 | 0.804 | 0.530 | 60 | 136 |
| page_image \| bm25/text + d1-2b (image) | 0.582 [0.509, 0.646] | 0.673 | 0.747 | 0.498 | 60 | 138 |
| page_image \| bm25/text | 0.561 [0.486, 0.636] | 0.616 | 0.735 | 0.496 | 60 | 137 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.510 [0.427, 0.590] | 0.566 | 0.719 | 0.444 | 60 | 135 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.623 [0.541, 0.702] | 0.705 | 0.781 | 0.557 | 50 | 151 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.612 [0.536, 0.691] | 0.693 | 0.765 | 0.570 | 50 | 152 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.602 [0.524, 0.687] | 0.668 | 0.774 | 0.560 | 50 | 154 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.586 [0.506, 0.667] | 0.636 | 0.779 | 0.532 | 50 | 148 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.582 [0.497, 0.661] | 0.653 | 0.773 | 0.495 | 50 | 153 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.575 [0.486, 0.651] | 0.639 | 0.751 | 0.513 | 50 | 156 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.553 [0.457, 0.639] | 0.600 | 0.730 | 0.505 | 50 | 150 |
| page_image \| bm25/text | 0.549 [0.459, 0.636] | 0.603 | 0.727 | 0.490 | 50 | 155 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.513 [0.421, 0.607] | 0.570 | 0.713 | 0.437 | 50 | 147 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.459 [0.364, 0.553] | 0.502 | 0.641 | 0.402 | 50 | 149 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.653 [0.530, 0.772] | 0.714 | 0.800 | 0.650 | 20 | 177 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.618 [0.489, 0.742] | 0.751 | 0.703 | 0.594 | 20 | 180 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.610 [0.486, 0.736] | 0.746 | 0.709 | 0.521 | 20 | 179 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.588 [0.472, 0.711] | 0.652 | 0.767 | 0.588 | 20 | 178 |
| page_image \| bm25/text + d1-2b (text) | 0.511 [0.377, 0.646] | 0.654 | 0.643 | 0.487 | 20 | 181 |

### vidore_v3_industrial

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.470 [0.428, 0.514] | 0.530 | 0.614 | 0.423 | 283 | 78 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.453 [0.412, 0.495] | 0.507 | 0.610 | 0.416 | 283 | 70 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.443 [0.399, 0.486] | 0.488 | 0.599 | 0.394 | 283 | 65 |
| page_image \| bm25/caption | 0.431 [0.392, 0.476] | 0.507 | 0.559 | 0.390 | 283 | 79 |
| page_image \| bm25/text | 0.428 [0.388, 0.474] | 0.504 | 0.547 | 0.394 | 283 | 49 |
| fixed_tokens \| bm25/text | 0.424 [0.384, 0.467] | 0.505 | 0.542 | 0.497 | 283 | 88 |
| page_image \| dense embeddinggemma-2/caption/d768 | 0.403 [0.362, 0.442] | 0.487 | 0.538 | 0.362 | 283 | 74 |
| page_image \| dense embeddinggemma-2/caption/d512 | 0.396 [0.356, 0.437] | 0.471 | 0.536 | 0.354 | 283 | 75 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.387 [0.348, 0.428] | 0.467 | 0.533 | 0.482 | 283 | 80 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.387 [0.347, 0.426] | 0.473 | 0.511 | 0.356 | 283 | 69 |
| fixed_tokens \| dense embeddinggemma-2/text/d512 | 0.387 [0.348, 0.427] | 0.471 | 0.528 | 0.481 | 283 | 81 |
| page_image \| dense embeddinggemma-2/text/d512 | 0.384 [0.345, 0.422] | 0.473 | 0.506 | 0.347 | 283 | 71 |
| fixed_tokens \| bm25/caption | 0.378 [0.340, 0.423] | 0.441 | 0.515 | 0.444 | 283 | 89 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.371 [0.332, 0.411] | 0.454 | 0.474 | 0.340 | 283 | 64 |
| page_image \| dense embeddinggemma-2/caption/d256 | 0.360 [0.320, 0.400] | 0.443 | 0.494 | 0.333 | 283 | 76 |
| fixed_tokens \| dense embeddinggemma-2/text/d256 | 0.355 [0.316, 0.396] | 0.429 | 0.491 | 0.443 | 283 | 82 |
| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 0.354 [0.313, 0.396] | 0.427 | 0.505 | 0.428 | 283 | 84 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.354 [0.317, 0.393] | 0.445 | 0.470 | 0.308 | 283 | 72 |
| page_image \| dense embeddinggemma-2/image/d512 | 0.353 [0.314, 0.394] | 0.439 | 0.450 | 0.321 | 283 | 66 |
| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 0.351 [0.311, 0.396] | 0.413 | 0.505 | 0.406 | 283 | 85 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.320 [0.282, 0.362] | 0.394 | 0.430 | 0.294 | 283 | 67 |
| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 0.314 [0.274, 0.355] | 0.380 | 0.456 | 0.374 | 283 | 86 |
| fixed_tokens \| dense embeddinggemma-2/text/d128 | 0.300 [0.260, 0.338] | 0.366 | 0.415 | 0.370 | 283 | 83 |
| page_image \| dense embeddinggemma-2/caption/d128 | 0.300 [0.262, 0.336] | 0.368 | 0.414 | 0.270 | 283 | 77 |
| page_image \| dense embeddinggemma-2/text/d128 | 0.289 [0.248, 0.326] | 0.357 | 0.396 | 0.264 | 283 | 73 |
| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 0.256 [0.221, 0.293] | 0.306 | 0.375 | 0.303 | 283 | 87 |
| page_image \| dense embeddinggemma-2/image/d128 | 0.227 [0.193, 0.264] | 0.300 | 0.300 | 0.209 | 283 | 68 |

Runs on query samples (20, 50, 60, 100 queries), ranked only against each other: a sample's score is not comparable with the full set's.

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + d1-2b (text) | 0.448 [0.372, 0.528] | 0.482 | 0.574 | 0.401 | 100 | 131 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.411 [0.344, 0.488] | 0.449 | 0.557 | 0.383 | 100 | 129 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.406 [0.339, 0.476] | 0.450 | 0.561 | 0.367 | 100 | 130 |
| page_image \| bm25/text + d1-2b (image) | 0.468 [0.376, 0.556] | 0.528 | 0.600 | 0.452 | 60 | 142 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 0.430 [0.338, 0.521] | 0.461 | 0.596 | 0.380 | 60 | 140 |
| page_image \| bm25/text | 0.385 [0.295, 0.475] | 0.486 | 0.471 | 0.369 | 60 | 141 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.357 [0.265, 0.450] | 0.414 | 0.445 | 0.300 | 60 | 139 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.488 [0.378, 0.595] | 0.548 | 0.614 | 0.437 | 50 | 166 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.433 [0.333, 0.536] | 0.477 | 0.594 | 0.383 | 50 | 158 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.425 [0.328, 0.526] | 0.484 | 0.571 | 0.382 | 50 | 162 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.416 [0.315, 0.516] | 0.477 | 0.527 | 0.392 | 50 | 164 |
| page_image \| bm25/text | 0.405 [0.307, 0.510] | 0.509 | 0.483 | 0.397 | 50 | 165 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.387 [0.287, 0.493] | 0.416 | 0.525 | 0.357 | 50 | 160 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.371 [0.274, 0.468] | 0.446 | 0.454 | 0.382 | 50 | 161 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.367 [0.267, 0.470] | 0.423 | 0.469 | 0.320 | 50 | 157 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.304 [0.214, 0.396] | 0.403 | 0.367 | 0.293 | 50 | 163 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.294 [0.207, 0.389] | 0.373 | 0.387 | 0.288 | 50 | 159 |
| page_image \| bm25/text + d1-2b (text) | 0.579 [0.425, 0.739] | 0.598 | 0.776 | 0.510 | 20 | 186 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.461 [0.316, 0.609] | 0.504 | 0.647 | 0.402 | 20 | 182 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.461 [0.314, 0.608] | 0.518 | 0.655 | 0.388 | 20 | 184 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.439 [0.280, 0.609] | 0.426 | 0.689 | 0.369 | 20 | 183 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.414 [0.264, 0.570] | 0.469 | 0.639 | 0.429 | 20 | 185 |

### vidore_v3_pharmaceuticals

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.601 [0.570, 0.636] | 0.664 | 0.738 | 0.531 | 364 | 96 |
| page_image \| dense embeddinggemma-2/caption/d768 | 0.596 [0.563, 0.633] | 0.669 | 0.735 | 0.519 | 364 | 100 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.593 [0.562, 0.629] | 0.652 | 0.738 | 0.529 | 364 | 91 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.591 [0.558, 0.628] | 0.647 | 0.725 | 0.535 | 364 | 104 |
| page_image \| dense embeddinggemma-2/caption/d512 | 0.587 [0.555, 0.623] | 0.658 | 0.722 | 0.517 | 364 | 101 |
| page_image \| dense embeddinggemma-2/caption/d256 | 0.576 [0.544, 0.613] | 0.648 | 0.711 | 0.500 | 364 | 102 |
| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 0.573 [0.539, 0.608] | 0.640 | 0.729 | 0.723 | 364 | 110 |
| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 0.567 [0.532, 0.603] | 0.638 | 0.716 | 0.716 | 364 | 111 |
| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 0.554 [0.521, 0.591] | 0.623 | 0.705 | 0.694 | 364 | 112 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.554 [0.521, 0.590] | 0.641 | 0.672 | 0.498 | 364 | 95 |
| fixed_tokens \| dense embeddinggemma-2/text/d768 | 0.549 [0.515, 0.586] | 0.636 | 0.673 | 0.712 | 364 | 106 |
| page_image \| dense embeddinggemma-2/text/d512 | 0.549 [0.515, 0.585] | 0.632 | 0.672 | 0.496 | 364 | 97 |
| fixed_tokens \| dense embeddinggemma-2/text/d512 | 0.545 [0.511, 0.581] | 0.628 | 0.672 | 0.704 | 364 | 107 |
| page_image \| bm25/text | 0.543 [0.508, 0.582] | 0.620 | 0.674 | 0.487 | 364 | 50 |
| page_image \| bm25/caption | 0.542 [0.508, 0.582] | 0.619 | 0.668 | 0.501 | 364 | 105 |
| fixed_tokens \| bm25/text | 0.540 [0.506, 0.578] | 0.615 | 0.671 | 0.678 | 364 | 114 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.536 [0.501, 0.572] | 0.616 | 0.667 | 0.484 | 364 | 98 |
| page_image \| dense embeddinggemma-2/image/d512 | 0.532 [0.498, 0.568] | 0.612 | 0.663 | 0.469 | 364 | 92 |
| fixed_tokens \| dense embeddinggemma-2/text/d256 | 0.532 [0.498, 0.567] | 0.610 | 0.663 | 0.688 | 364 | 108 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.529 [0.494, 0.565] | 0.607 | 0.664 | 0.470 | 364 | 90 |
| fixed_tokens \| bm25/caption | 0.520 [0.486, 0.558] | 0.594 | 0.666 | 0.663 | 364 | 115 |
| page_image \| dense embeddinggemma-2/caption/d128 | 0.510 [0.476, 0.548] | 0.581 | 0.648 | 0.459 | 364 | 103 |
| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 0.493 [0.459, 0.533] | 0.565 | 0.642 | 0.639 | 364 | 113 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.493 [0.459, 0.529] | 0.569 | 0.634 | 0.449 | 364 | 93 |
| page_image \| dense embeddinggemma-2/text/d128 | 0.466 [0.432, 0.503] | 0.547 | 0.596 | 0.431 | 364 | 99 |
| fixed_tokens \| dense embeddinggemma-2/text/d128 | 0.460 [0.427, 0.498] | 0.545 | 0.586 | 0.625 | 364 | 109 |
| page_image \| dense embeddinggemma-2/image/d128 | 0.389 [0.356, 0.425] | 0.466 | 0.511 | 0.359 | 364 | 94 |

Runs on query samples (20, 50, 60, 100 queries), ranked only against each other: a sample's score is not comparable with the full set's.

| Pipeline | nDCG@10 [95% CI] | Evidence Recall@10 | MRR | Recall@Budget | Queries | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.617 [0.546, 0.681] | 0.693 | 0.731 | 0.578 | 100 | 132 |
| page_image \| bm25/text + d1-2b (text) | 0.611 [0.539, 0.681] | 0.681 | 0.708 | 0.564 | 100 | 134 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.596 [0.524, 0.665] | 0.660 | 0.711 | 0.556 | 100 | 133 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 0.644 [0.562, 0.725] | 0.701 | 0.784 | 0.597 | 60 | 144 |
| page_image \| bm25/text + d1-2b (image) | 0.632 [0.550, 0.712] | 0.700 | 0.753 | 0.582 | 60 | 146 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.586 [0.502, 0.671] | 0.676 | 0.705 | 0.555 | 60 | 143 |
| page_image \| bm25/text | 0.571 [0.491, 0.648] | 0.666 | 0.692 | 0.499 | 60 | 145 |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.646 [0.561, 0.735] | 0.690 | 0.827 | 0.583 | 50 | 176 |
| page_image \| dense embeddinggemma-2/image/d256 + bge-reranker-v2-m3 (text) | 0.643 [0.557, 0.733] | 0.710 | 0.791 | 0.572 | 50 | 170 |
| page_image \| dense embeddinggemma-2/text/d256 + bge-reranker-v2-m3 (text) | 0.639 [0.553, 0.731] | 0.698 | 0.804 | 0.573 | 50 | 174 |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.636 [0.550, 0.724] | 0.697 | 0.795 | 0.570 | 50 | 168 |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.636 [0.548, 0.727] | 0.699 | 0.800 | 0.568 | 50 | 172 |
| page_image \| dense embeddinggemma-2/text/d768 | 0.589 [0.504, 0.679] | 0.695 | 0.716 | 0.510 | 50 | 171 |
| page_image \| bm25/text | 0.579 [0.501, 0.667] | 0.671 | 0.718 | 0.521 | 50 | 175 |
| page_image \| dense embeddinggemma-2/image/d768 | 0.571 [0.486, 0.661] | 0.670 | 0.700 | 0.539 | 50 | 167 |
| page_image \| dense embeddinggemma-2/text/d256 | 0.565 [0.475, 0.662] | 0.631 | 0.721 | 0.514 | 50 | 173 |
| page_image \| dense embeddinggemma-2/image/d256 | 0.535 [0.447, 0.620] | 0.650 | 0.657 | 0.481 | 50 | 169 |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.523 [0.388, 0.653] | 0.649 | 0.656 | 0.445 | 20 | 187 |
| page_image \| bm25/text + d1-2b (text) | 0.511 [0.371, 0.646] | 0.586 | 0.665 | 0.404 | 20 | 191 |
| page_image \| dense embeddinggemma-2/image/d256 + d1-2b (text) | 0.501 [0.361, 0.636] | 0.628 | 0.620 | 0.420 | 20 | 188 |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.488 [0.336, 0.640] | 0.574 | 0.635 | 0.415 | 20 | 189 |
| page_image \| dense embeddinggemma-2/text/d256 + d1-2b (text) | 0.488 [0.349, 0.618] | 0.572 | 0.660 | 0.417 | 20 | 190 |

## Native image vs OCR text vs caption (embeddinggemma-2)

Same dataset, chunker and dimension; first-stage dense retrieval without reranking. nDCG@10 [95% CI]. Caption cells say `pending` until caption runs exist.

| Dataset | Chunker | Dim | Native image | OCR text | Caption |
| --- | --- | --- | --- | --- | --- |
| scifact | fixed_tokens | 768 | n/a | 0.846 [0.810, 0.880] | pending |
| scifact | fixed_tokens | 512 | n/a | 0.843 [0.805, 0.878] | pending |
| scifact | fixed_tokens | 256 | n/a | 0.828 [0.790, 0.865] | pending |
| scifact | fixed_tokens | 128 | n/a | 0.774 [0.729, 0.815] | pending |
| scifact | page_image | 768 | n/a | 0.845 [0.810, 0.879] | pending |
| scifact | page_image | 512 | n/a | 0.843 [0.806, 0.878] | pending |
| scifact | page_image | 256 | n/a | 0.829 [0.792, 0.866] | pending |
| scifact | page_image | 128 | n/a | 0.776 [0.731, 0.817] | pending |
| vidore_v3_finance_en | fixed_tokens | 768 | n/a | 0.485 [0.453, 0.519] | 0.431 [0.394, 0.469] |
| vidore_v3_finance_en | fixed_tokens | 512 | n/a | 0.477 [0.445, 0.512] | 0.416 [0.378, 0.453] |
| vidore_v3_finance_en | fixed_tokens | 256 | n/a | 0.442 [0.409, 0.476] | 0.373 [0.336, 0.411] |
| vidore_v3_finance_en | fixed_tokens | 128 | n/a | 0.412 [0.378, 0.448] | 0.341 [0.304, 0.378] |
| vidore_v3_finance_en | page_image | 768 | 0.513 [0.421, 0.607] | 0.623 [0.541, 0.702] | 0.543 [0.507, 0.580] |
| vidore_v3_finance_en | page_image | 512 | 0.443 [0.406, 0.480] | 0.521 [0.487, 0.556] | 0.531 [0.496, 0.568] |
| vidore_v3_finance_en | page_image | 256 | 0.459 [0.364, 0.553] | 0.582 [0.497, 0.661] | 0.492 [0.458, 0.527] |
| vidore_v3_finance_en | page_image | 128 | 0.308 [0.275, 0.342] | 0.428 [0.393, 0.466] | 0.442 [0.407, 0.478] |
| vidore_v3_industrial | fixed_tokens | 768 | n/a | 0.387 [0.348, 0.428] | 0.354 [0.313, 0.396] |
| vidore_v3_industrial | fixed_tokens | 512 | n/a | 0.387 [0.348, 0.427] | 0.351 [0.311, 0.396] |
| vidore_v3_industrial | fixed_tokens | 256 | n/a | 0.355 [0.316, 0.396] | 0.314 [0.274, 0.355] |
| vidore_v3_industrial | fixed_tokens | 128 | n/a | 0.300 [0.260, 0.338] | 0.256 [0.221, 0.293] |
| vidore_v3_industrial | page_image | 768 | 0.367 [0.267, 0.470] | 0.371 [0.274, 0.468] | 0.403 [0.362, 0.442] |
| vidore_v3_industrial | page_image | 512 | 0.353 [0.314, 0.394] | 0.384 [0.345, 0.422] | 0.396 [0.356, 0.437] |
| vidore_v3_industrial | page_image | 256 | 0.294 [0.207, 0.389] | 0.304 [0.214, 0.396] | 0.360 [0.320, 0.400] |
| vidore_v3_industrial | page_image | 128 | 0.227 [0.193, 0.264] | 0.289 [0.248, 0.326] | 0.300 [0.262, 0.336] |
| vidore_v3_pharmaceuticals | fixed_tokens | 768 | n/a | 0.549 [0.515, 0.586] | 0.573 [0.539, 0.608] |
| vidore_v3_pharmaceuticals | fixed_tokens | 512 | n/a | 0.545 [0.511, 0.581] | 0.567 [0.532, 0.603] |
| vidore_v3_pharmaceuticals | fixed_tokens | 256 | n/a | 0.532 [0.498, 0.567] | 0.554 [0.521, 0.591] |
| vidore_v3_pharmaceuticals | fixed_tokens | 128 | n/a | 0.460 [0.427, 0.498] | 0.493 [0.459, 0.533] |
| vidore_v3_pharmaceuticals | page_image | 768 | 0.571 [0.486, 0.661] | 0.589 [0.504, 0.679] | 0.596 [0.563, 0.633] |
| vidore_v3_pharmaceuticals | page_image | 512 | 0.532 [0.498, 0.568] | 0.549 [0.515, 0.585] | 0.587 [0.555, 0.623] |
| vidore_v3_pharmaceuticals | page_image | 256 | 0.535 [0.447, 0.620] | 0.565 [0.475, 0.662] | 0.576 [0.544, 0.613] |
| vidore_v3_pharmaceuticals | page_image | 128 | 0.389 [0.356, 0.425] | 0.466 [0.432, 0.503] | 0.510 [0.476, 0.548] |

## MRL dimension curve (embeddinggemma-2)

Quality (nDCG@10) against embedding dimension and search latency p50 (includes the database round trip; exact search, so it grows with the number of chunks). Truncated dimensions are separate embedding sets.

### scifact / fixed_tokens / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.846 [0.810, 0.880] | 15.03 | 5541 |
| 512 | truncated | 0.843 [0.805, 0.878] | 14.21 | 5541 |
| 256 | truncated | 0.828 [0.790, 0.865] | 2.92 | 5541 |
| 128 | truncated | 0.774 [0.729, 0.815] | 3.59 | 5541 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (scifact)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.7735, 0.8279, 0.8433, 0.8463]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (scifact)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 17.290
    line [3.5948, 2.9211, 14.2050, 15.0347]
```

### scifact / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.845 [0.810, 0.879] | 15.92 | 5183 |
| 512 | truncated | 0.843 [0.806, 0.878] | 13.71 | 5183 |
| 256 | truncated | 0.829 [0.792, 0.866] | 2.73 | 5183 |
| 128 | truncated | 0.776 [0.731, 0.817] | 2.50 | 5183 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (scifact)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.7756, 0.8288, 0.8431, 0.8454]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (scifact)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 18.313
    line [2.5028, 2.7261, 13.7058, 15.9245]
```

### vidore_v3_finance_en / fixed_tokens / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.431 [0.394, 0.469] | 17.44 | 6774 |
| 512 | truncated | 0.416 [0.378, 0.453] | 16.02 | 6774 |
| 256 | truncated | 0.373 [0.336, 0.411] | 3.11 | 6774 |
| 128 | truncated | 0.341 [0.304, 0.378] | 2.77 | 6774 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.3412, 0.3734, 0.4158, 0.4307]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 20.057
    line [2.7698, 3.1149, 16.0235, 17.4411]
```

### vidore_v3_finance_en / fixed_tokens / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.485 [0.453, 0.519] | 16.98 | 6774 |
| 512 | truncated | 0.477 [0.445, 0.512] | 17.67 | 6774 |
| 256 | truncated | 0.442 [0.409, 0.476] | 3.32 | 6774 |
| 128 | truncated | 0.412 [0.378, 0.448] | 2.92 | 6774 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4115, 0.4423, 0.4775, 0.4855]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 20.317
    line [2.9235, 3.3214, 17.6670, 16.9793]
```

### vidore_v3_finance_en / page_image / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.543 [0.507, 0.580] | 8.26 | 2942 |
| 512 | truncated | 0.531 [0.496, 0.568] | 11.25 | 2942 |
| 256 | truncated | 0.492 [0.458, 0.527] | 4.83 | 2942 |
| 128 | truncated | 0.442 [0.407, 0.478] | 4.05 | 2942 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4422, 0.4917, 0.5305, 0.5426]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 12.934
    line [4.0495, 4.8338, 11.2466, 8.2602]
```

### vidore_v3_finance_en / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.445 [0.411, 0.483] | 12.08 | 2942 |
| 768 | inferred | 0.510 [0.427, 0.590] | 9.02 | 2942 |
| 768 | inferred | 0.513 [0.421, 0.607] | 9.97 | 2942 |
| 512 | truncated | 0.443 [0.406, 0.480] | 11.81 | 2942 |
| 256 | truncated | 0.401 [0.366, 0.438] | 4.91 | 2942 |
| 256 | truncated | 0.459 [0.364, 0.553] | 3.47 | 2942 |
| 128 | truncated | 0.308 [0.275, 0.342] | 4.28 | 2942 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.3080, 0.4011, 0.4591, 0.4426, 0.4454, 0.5103, 0.5133]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "ms" 0 --> 13.895
    line [4.2850, 4.9114, 3.4712, 11.8071, 12.0823, 9.0216, 9.9726]
```

### vidore_v3_finance_en / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.527 [0.494, 0.561] | 14.26 | 2942 |
| 768 | inferred | 0.623 [0.541, 0.702] | 10.72 | 2942 |
| 512 | truncated | 0.521 [0.487, 0.556] | 11.54 | 2942 |
| 256 | truncated | 0.487 [0.454, 0.523] | 4.87 | 2942 |
| 256 | truncated | 0.582 [0.497, 0.661] | 3.24 | 2942 |
| 128 | truncated | 0.428 [0.393, 0.466] | 3.86 | 2942 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4279, 0.4873, 0.5818, 0.5209, 0.5269, 0.6234]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_finance_en)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "ms" 0 --> 16.400
    line [3.8573, 4.8744, 3.2385, 11.5358, 14.2609, 10.7171]
```

### vidore_v3_industrial / fixed_tokens / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.354 [0.313, 0.396] | 21.25 | 8159 |
| 512 | truncated | 0.351 [0.311, 0.396] | 20.57 | 8159 |
| 256 | truncated | 0.314 [0.274, 0.355] | 3.52 | 8159 |
| 128 | truncated | 0.256 [0.221, 0.293] | 3.26 | 8159 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2564, 0.3138, 0.3514, 0.3544]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 24.435
    line [3.2648, 3.5207, 20.5672, 21.2475]
```

### vidore_v3_industrial / fixed_tokens / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.387 [0.348, 0.428] | 21.25 | 8159 |
| 512 | truncated | 0.387 [0.348, 0.427] | 20.11 | 8159 |
| 256 | truncated | 0.355 [0.316, 0.396] | 3.47 | 8159 |
| 128 | truncated | 0.300 [0.260, 0.338] | 3.21 | 8159 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2999, 0.3547, 0.3868, 0.3874]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 24.437
    line [3.2064, 3.4697, 20.1115, 21.2497]
```

### vidore_v3_industrial / page_image / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.403 [0.362, 0.442] | 13.53 | 5244 |
| 512 | truncated | 0.396 [0.356, 0.437] | 13.40 | 5244 |
| 256 | truncated | 0.360 [0.320, 0.400] | 2.71 | 5244 |
| 128 | truncated | 0.300 [0.262, 0.336] | 2.48 | 5244 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2998, 0.3602, 0.3965, 0.4029]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 15.564
    line [2.4768, 2.7143, 13.4002, 13.5343]
```

### vidore_v3_industrial / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.371 [0.332, 0.411] | 13.44 | 5244 |
| 768 | inferred | 0.357 [0.265, 0.450] | 15.44 | 5244 |
| 768 | inferred | 0.367 [0.267, 0.470] | 17.26 | 5244 |
| 512 | truncated | 0.353 [0.314, 0.394] | 12.88 | 5244 |
| 256 | truncated | 0.320 [0.282, 0.362] | 2.73 | 5244 |
| 256 | truncated | 0.294 [0.207, 0.389] | 4.34 | 5244 |
| 128 | truncated | 0.227 [0.193, 0.264] | 2.52 | 5244 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2268, 0.3199, 0.2936, 0.3529, 0.3707, 0.3575, 0.3665]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "ms" 0 --> 19.851
    line [2.5179, 2.7339, 4.3369, 12.8778, 13.4447, 15.4430, 17.2621]
```

### vidore_v3_industrial / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.387 [0.347, 0.426] | 13.59 | 5244 |
| 768 | inferred | 0.371 [0.274, 0.468] | 16.54 | 5244 |
| 512 | truncated | 0.384 [0.345, 0.422] | 12.68 | 5244 |
| 256 | truncated | 0.354 [0.317, 0.393] | 2.68 | 5244 |
| 256 | truncated | 0.304 [0.214, 0.396] | 4.36 | 5244 |
| 128 | truncated | 0.289 [0.248, 0.326] | 2.48 | 5244 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.2886, 0.3539, 0.3044, 0.3840, 0.3873, 0.3708]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_industrial)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "ms" 0 --> 19.022
    line [2.4850, 2.6815, 4.3648, 12.6768, 13.5885, 16.5407]
```

### vidore_v3_pharmaceuticals / fixed_tokens / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.573 [0.539, 0.608] | 9.25 | 3119 |
| 512 | truncated | 0.567 [0.532, 0.603] | 8.70 | 3119 |
| 256 | truncated | 0.554 [0.521, 0.591] | 2.16 | 3119 |
| 128 | truncated | 0.493 [0.459, 0.533] | 2.03 | 3119 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4933, 0.5542, 0.5674, 0.5729]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 10.638
    line [2.0295, 2.1608, 8.6986, 9.2505]
```

### vidore_v3_pharmaceuticals / fixed_tokens / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.549 [0.515, 0.586] | 9.13 | 3119 |
| 512 | truncated | 0.545 [0.511, 0.581] | 8.61 | 3119 |
| 256 | truncated | 0.532 [0.498, 0.567] | 2.17 | 3119 |
| 128 | truncated | 0.460 [0.427, 0.498] | 2.04 | 3119 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4602, 0.5316, 0.5448, 0.5495]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 10.498
    line [2.0364, 2.1660, 8.6126, 9.1286]
```

### vidore_v3_pharmaceuticals / page_image / caption

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.596 [0.563, 0.633] | 7.42 | 2313 |
| 512 | truncated | 0.587 [0.555, 0.623] | 6.90 | 2313 |
| 256 | truncated | 0.576 [0.544, 0.613] | 1.95 | 2313 |
| 128 | truncated | 0.510 [0.476, 0.548] | 1.83 | 2313 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.5098, 0.5763, 0.5874, 0.5960]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 512, 768]
    y-axis "ms" 0 --> 8.530
    line [1.8284, 1.9482, 6.8964, 7.4176]
```

### vidore_v3_pharmaceuticals / page_image / image

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.529 [0.494, 0.565] | 7.29 | 2313 |
| 768 | inferred | 0.586 [0.502, 0.671] | 7.39 | 2313 |
| 768 | inferred | 0.571 [0.486, 0.661] | 9.14 | 2313 |
| 512 | truncated | 0.532 [0.498, 0.568] | 6.91 | 2313 |
| 256 | truncated | 0.493 [0.459, 0.529] | 1.94 | 2313 |
| 256 | truncated | 0.535 [0.447, 0.620] | 2.60 | 2313 |
| 128 | truncated | 0.389 [0.356, 0.425] | 1.87 | 2313 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.3892, 0.4926, 0.5346, 0.5317, 0.5292, 0.5859, 0.5713]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 256, 512, 768, 768, 768]
    y-axis "ms" 0 --> 10.512
    line [1.8660, 1.9438, 2.5995, 6.9141, 7.2906, 7.3885, 9.1406]
```

### vidore_v3_pharmaceuticals / page_image / text

| Dim | Derivation | nDCG@10 [95% CI] | Search p50 (ms) | Chunks |
| ---: | --- | ---: | ---: | ---: |
| 768 | inferred | 0.554 [0.521, 0.590] | 7.21 | 2313 |
| 768 | inferred | 0.589 [0.504, 0.679] | 9.47 | 2313 |
| 512 | truncated | 0.549 [0.515, 0.585] | 6.80 | 2313 |
| 256 | truncated | 0.536 [0.501, 0.572] | 1.96 | 2313 |
| 256 | truncated | 0.565 [0.475, 0.662] | 3.25 | 2313 |
| 128 | truncated | 0.466 [0.432, 0.503] | 1.82 | 2313 |

```mermaid
xychart-beta
    title "nDCG@10 vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "nDCG@10" 0 --> 1.000
    line [0.4655, 0.5365, 0.5651, 0.5486, 0.5537, 0.5886]
```

```mermaid
xychart-beta
    title "Search p50 ms vs dimension (vidore_v3_pharmaceuticals)"
    x-axis [128, 256, 256, 512, 768, 768]
    y-axis "ms" 0 --> 10.887
    line [1.8241, 1.9555, 3.2516, 6.7974, 7.2070, 9.4668]
```

## Reranker lift

nDCG@10 and evidence recall@10 after reranking minus before, within the same run, with the paired bootstrap 95% CI and the paired randomization-test p-value (`lift_*` run metrics).

| Dataset | Reranker | First stage | nDCG@10 before | nDCG@10 after | Lift [95% CI] | p | Recall@10 lift | Queries |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scifact | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.845 | 0.777 | -0.069 [-0.104, -0.037] | 0.0010 | -0.022 | 300 |
| scifact | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.686 | 0.733 | 0.047 [0.027, 0.068] | 0.0010 | 0.018 | 300 |
| scifact | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.845 | 0.789 | -0.056 [-0.091, -0.023] | 0.0030 | -0.010 | 300 |
| scifact | d1-2b (text input) | page_image \| bm25/text | 0.686 | 0.745 | 0.059 [0.032, 0.087] | 0.0010 | 0.033 | 300 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.445 | 0.517 | 0.072 [0.046, 0.100] | 0.0010 | 0.045 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.527 | 0.548 | 0.021 [-0.003, 0.046] | 0.1089 | -0.002 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.467 | 0.537 | 0.070 [0.047, 0.095] | 0.0010 | 0.043 | 309 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.513 | 0.586 | 0.073 [0.011, 0.151] | 0.0430 | 0.066 | 50 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.459 | 0.553 | 0.094 [0.039, 0.155] | 0.0020 | 0.098 | 50 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.623 | 0.612 | -0.011 [-0.058, 0.042] | 0.6783 | -0.012 | 50 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.582 | 0.602 | 0.020 [-0.029, 0.079] | 0.4565 | 0.015 | 50 |
| vidore_v3_finance_en | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.549 | 0.575 | 0.026 [-0.027, 0.085] | 0.3666 | 0.036 | 50 |
| vidore_v3_finance_en | d1-2b (image input) | page_image \| dense embeddinggemma-2/image/d768 | 0.510 | 0.607 | 0.096 [0.034, 0.165] | 0.0050 | 0.088 | 60 |
| vidore_v3_finance_en | d1-2b (image input) | page_image \| bm25/text | 0.561 | 0.582 | 0.020 [-0.028, 0.067] | 0.4476 | 0.058 | 60 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.445 | 0.566 | 0.121 [0.096, 0.147] | 0.0010 | 0.078 | 309 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.527 | 0.614 | 0.087 [0.061, 0.112] | 0.0010 | 0.055 | 309 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| bm25/text | 0.467 | 0.577 | 0.110 [0.085, 0.137] | 0.0010 | 0.074 | 309 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.579 | 0.653 | 0.074 [-0.059, 0.247] | 0.4056 | 0.102 | 20 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.537 | 0.588 | 0.051 [-0.035, 0.155] | 0.3407 | 0.096 | 20 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.639 | 0.610 | -0.029 [-0.126, 0.065] | 0.5814 | -0.012 | 20 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.612 | 0.618 | 0.006 [-0.105, 0.109] | 0.8991 | 0.075 | 20 |
| vidore_v3_finance_en | d1-2b (text input) | page_image \| bm25/text | 0.537 | 0.511 | -0.026 [-0.139, 0.082] | 0.6553 | 0.049 | 20 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.371 | 0.443 | 0.072 [0.049, 0.096] | 0.0010 | 0.033 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.387 | 0.453 | 0.066 [0.045, 0.091] | 0.0010 | 0.035 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.428 | 0.470 | 0.042 [0.022, 0.061] | 0.0010 | 0.025 | 283 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.367 | 0.433 | 0.066 [0.022, 0.115] | 0.0100 | 0.053 | 50 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.294 | 0.387 | 0.094 [0.042, 0.146] | 0.0010 | 0.043 | 50 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.371 | 0.425 | 0.055 [0.011, 0.099] | 0.0190 | 0.037 | 50 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.304 | 0.416 | 0.111 [0.063, 0.160] | 0.0010 | 0.074 | 50 |
| vidore_v3_industrial | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.405 | 0.488 | 0.083 [0.041, 0.124] | 0.0010 | 0.039 | 50 |
| vidore_v3_industrial | d1-2b (image input) | page_image \| dense embeddinggemma-2/image/d768 | 0.357 | 0.430 | 0.073 [0.012, 0.139] | 0.0340 | 0.047 | 60 |
| vidore_v3_industrial | d1-2b (image input) | page_image \| bm25/text | 0.385 | 0.468 | 0.083 [0.037, 0.133] | 0.0020 | 0.042 | 60 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.302 | 0.411 | 0.109 [0.065, 0.153] | 0.0010 | 0.077 | 100 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.302 | 0.406 | 0.104 [0.063, 0.147] | 0.0010 | 0.061 | 100 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| bm25/text | 0.364 | 0.448 | 0.084 [0.050, 0.123] | 0.0010 | 0.050 | 100 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.382 | 0.461 | 0.079 [0.008, 0.147] | 0.0519 | 0.096 | 20 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.306 | 0.439 | 0.133 [0.057, 0.217] | 0.0020 | 0.074 | 20 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.393 | 0.461 | 0.068 [-0.021, 0.149] | 0.1299 | 0.035 | 20 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.290 | 0.414 | 0.124 [0.061, 0.199] | 0.0020 | 0.070 | 20 |
| vidore_v3_industrial | d1-2b (text input) | page_image \| bm25/text | 0.462 | 0.579 | 0.117 [0.037, 0.208] | 0.0140 | 0.038 | 20 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.529 | 0.593 | 0.064 [0.041, 0.086] | 0.0010 | 0.045 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.554 | 0.601 | 0.048 [0.027, 0.068] | 0.0010 | 0.023 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.543 | 0.591 | 0.048 [0.029, 0.066] | 0.0010 | 0.027 | 364 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.571 | 0.636 | 0.065 [0.004, 0.125] | 0.0280 | 0.028 | 50 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.535 | 0.643 | 0.109 [0.044, 0.177] | 0.0010 | 0.060 | 50 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.589 | 0.636 | 0.047 [0.004, 0.095] | 0.0310 | 0.003 | 50 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.565 | 0.639 | 0.074 [0.013, 0.137] | 0.0190 | 0.067 | 50 |
| vidore_v3_pharmaceuticals | bge-reranker-v2-m3 (text input) | page_image \| bm25/text | 0.579 | 0.646 | 0.067 [0.023, 0.113] | 0.0070 | 0.019 | 50 |
| vidore_v3_pharmaceuticals | d1-2b (image input) | page_image \| dense embeddinggemma-2/image/d768 | 0.586 | 0.644 | 0.058 [0.008, 0.109] | 0.0240 | 0.025 | 60 |
| vidore_v3_pharmaceuticals | d1-2b (image input) | page_image \| bm25/text | 0.571 | 0.632 | 0.061 [0.020, 0.103] | 0.0070 | 0.033 | 60 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.563 | 0.617 | 0.054 [0.018, 0.095] | 0.0060 | 0.046 | 100 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.556 | 0.596 | 0.039 [0.001, 0.082] | 0.0649 | 0.019 | 100 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| bm25/text | 0.541 | 0.611 | 0.070 [0.033, 0.109] | 0.0020 | 0.035 | 100 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d768 | 0.499 | 0.523 | 0.025 [-0.062, 0.106] | 0.5944 | 0.060 | 20 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/image/d256 | 0.454 | 0.501 | 0.048 [-0.041, 0.124] | 0.2877 | 0.041 | 20 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d768 | 0.427 | 0.488 | 0.062 [-0.006, 0.141] | 0.1409 | 0.020 | 20 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| dense embeddinggemma-2/text/d256 | 0.405 | 0.488 | 0.083 [0.013, 0.162] | 0.0330 | 0.058 | 20 |
| vidore_v3_pharmaceuticals | d1-2b (text input) | page_image \| bm25/text | 0.482 | 0.511 | 0.029 [-0.056, 0.107] | 0.5325 | 0.050 | 20 |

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

### LOCAL on Apple M3, mps (Apple GPU (Metal)), 24.0 GB (`704eccf50125`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 27 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 | 2942 | 35.87 / 51.17 | 12.08 / 17.60 | - | 47.49 / 67.77 | 2391 | no |
| 28 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 2942 | 133.58 / 211.20 | 20.53 / 32.93 | 12230.70 / 12941.61 | 12392.35 / 13105.55 | 5877 | no |
| 30 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 2942 | 137.69 / 221.28 | 19.51 / 30.89 | 61225.95 / 72119.88 | 61392.07 / 72273.06 | 17541 | no |
| 31 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d512 | 2942 | 37.89 / 68.69 | 11.81 / 16.89 | - | 49.05 / 84.28 | 6710 | no |
| 32 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d256 | 2942 | 35.90 / 58.59 | 4.91 / 8.42 | - | 41.04 / 66.08 | 6708 | no |
| 33 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d128 | 2942 | 36.37 / 68.61 | 4.28 / 7.68 | - | 40.64 / 76.00 | 6710 | no |
| 34 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 | 2942 | 46.90 / 92.74 | 14.26 / 22.13 | - | 60.29 / 113.79 | 6721 | no |
| 35 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 2942 | 89.49 / 107.29 | 15.08 / 18.04 | 15249.16 / 16499.73 | 15358.94 / 16606.33 | 10846 | no |
| 36 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 2942 | 231.06 / 518.01 | 14.39 / 22.61 | 68844.03 / 83418.38 | 69222.65 / 83658.20 | 21044 | no |
| 37 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d512 | 2942 | 35.19 / 43.83 | 11.54 / 12.88 | - | 46.11 / 55.71 | 6709 | no |
| 38 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d256 | 2942 | 33.98 / 41.75 | 4.87 / 5.55 | - | 38.61 / 47.13 | 6708 | no |
| 39 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/text/d128 | 2942 | 33.03 / 40.48 | 3.86 / 4.49 | - | 36.78 / 43.89 | 6708 | no |
| 40 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/caption/d512 | 2942 | 36.33 / 47.65 | 11.25 / 13.56 | - | 46.87 / 59.41 | 6715 | no |
| 41 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/caption/d256 | 2942 | 33.55 / 46.01 | 4.83 / 6.76 | - | 38.51 / 53.33 | 6708 | no |
| 42 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/caption/d128 | 2942 | 33.84 / 41.87 | 4.05 / 5.00 | - | 37.76 / 47.06 | 6708 | no |
| 43 | vidore_v3_finance_en \| page_image \| bm25/text | 2942 | - | 0.23 / 0.28 | - | 0.23 / 0.28 | 15 | no |
| 44 | vidore_v3_finance_en \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 2942 | - | 0.47 / 0.62 | 15548.18 / 18051.72 | 15548.75 / 18052.18 | 3326 | no |
| 45 | vidore_v3_finance_en \| page_image \| bm25/text + d1-2b (text) | 2942 | - | 0.57 / 1.07 | 820.52 / 73734.82 | 821.03 / 73735.28 | 12747 | no |
| 49 | vidore_v3_industrial \| page_image \| bm25/text | 5244 | - | 0.75 / 1.18 | - | 0.75 / 1.19 | 25 | no |
| 50 | vidore_v3_pharmaceuticals \| page_image \| bm25/text | 2313 | - | 0.57 / 1.01 | - | 0.57 / 1.02 | 20 | no |
| 51 | scifact \| page_image \| bm25/text | 5183 | - | 0.68 / 0.94 | - | 0.68 / 0.95 | 14 | no |

### LOCAL on unknown, cuda (NVIDIA L40S), 906.2 GB (`fdcee7b30bc9`)

| Run | Pipeline | Chunks | embed_query p50 / p95 | search p50 / p95 | rerank p50 / p95 | total p50 / p95 | Model load (ms) | Network |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/caption/d768 | 2942 | 28.01 / 28.92 | 8.26 / 8.69 | - | 36.28 / 37.50 | 9785 | no |
| 53 | vidore_v3_finance_en \| page_image \| bm25/caption | 2942 | - | 0.48 / 0.56 | - | 0.49 / 0.56 | 10 | no |
| 54 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/text/d768 | 6774 | 28.22 / 30.15 | 16.98 / 23.18 | - | 45.24 / 53.10 | 2933 | no |
| 55 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/text/d512 | 6774 | 28.96 / 31.35 | 17.67 / 19.63 | - | 46.81 / 50.73 | 2932 | no |
| 56 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/text/d256 | 6774 | 28.20 / 30.04 | 3.32 / 3.98 | - | 31.56 / 33.35 | 2932 | no |
| 57 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/text/d128 | 6774 | 28.10 / 29.74 | 2.92 / 3.89 | - | 31.01 / 33.18 | 2932 | no |
| 58 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 6774 | 28.19 / 29.53 | 17.44 / 20.62 | - | 45.61 / 49.67 | 2932 | no |
| 59 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 6774 | 28.18 / 29.37 | 16.02 / 17.59 | - | 44.21 / 46.86 | 2932 | no |
| 60 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 6774 | 28.10 / 29.24 | 3.11 / 3.31 | - | 31.23 / 32.59 | 2932 | no |
| 61 | vidore_v3_finance_en \| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 6774 | 28.15 / 28.42 | 2.77 / 2.92 | - | 30.93 / 31.29 | 2932 | no |
| 62 | vidore_v3_finance_en \| fixed_tokens \| bm25/text | 6774 | - | 0.74 / 0.86 | - | 0.74 / 0.86 | 13 | no |
| 63 | vidore_v3_finance_en \| fixed_tokens \| bm25/caption | 6774 | - | 0.67 / 0.77 | - | 0.67 / 0.77 | 10 | no |
| 64 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 | 5244 | 28.18 / 29.66 | 13.44 / 13.66 | - | 41.64 / 43.07 | 3048 | no |
| 65 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 5244 | 29.88 / 32.70 | 17.33 / 18.13 | 477.78 / 532.91 | 524.23 / 579.53 | 26699 | no |
| 66 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d512 | 5244 | 28.23 / 28.81 | 12.88 / 14.68 | - | 41.12 / 43.29 | 3048 | no |
| 67 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d256 | 5244 | 28.11 / 28.34 | 2.73 / 2.93 | - | 30.85 / 31.15 | 3047 | no |
| 68 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d128 | 5244 | 28.28 / 28.51 | 2.52 / 2.66 | - | 30.80 / 31.12 | 3047 | no |
| 69 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 | 5244 | 28.13 / 28.56 | 13.59 / 15.80 | - | 41.72 / 44.32 | 3047 | no |
| 70 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 5244 | 28.51 / 30.26 | 15.29 / 18.23 | 471.10 / 547.67 | 516.02 / 591.62 | 6688 | no |
| 71 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d512 | 5244 | 28.18 / 28.43 | 12.68 / 12.83 | - | 40.86 / 41.20 | 3048 | no |
| 72 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d256 | 5244 | 27.99 / 28.18 | 2.68 / 2.79 | - | 30.68 / 30.92 | 3047 | no |
| 73 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d128 | 5244 | 28.11 / 28.33 | 2.48 / 2.58 | - | 30.60 / 30.84 | 3047 | no |
| 74 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/caption/d768 | 5244 | 28.11 / 28.39 | 13.53 / 13.88 | - | 41.67 / 42.14 | 3047 | no |
| 75 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/caption/d512 | 5244 | 28.11 / 28.36 | 13.40 / 13.57 | - | 41.51 / 41.91 | 3047 | no |
| 76 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/caption/d256 | 5244 | 28.17 / 28.38 | 2.71 / 2.85 | - | 30.87 / 31.16 | 3047 | no |
| 77 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/caption/d128 | 5244 | 28.12 / 28.36 | 2.48 / 2.58 | - | 30.61 / 30.86 | 3047 | no |
| 78 | vidore_v3_industrial \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 5244 | - | 0.62 / 0.70 | 498.35 / 561.10 | 498.99 / 561.66 | 5834 | no |
| 79 | vidore_v3_industrial \| page_image \| bm25/caption | 5244 | - | 0.64 / 0.74 | - | 0.64 / 0.74 | 13 | no |
| 80 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/text/d768 | 8159 | 28.24 / 28.47 | 21.25 / 22.66 | - | 49.51 / 52.08 | 2901 | no |
| 81 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/text/d512 | 8159 | 28.10 / 28.48 | 20.11 / 21.63 | - | 48.23 / 50.43 | 2900 | no |
| 82 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/text/d256 | 8159 | 28.14 / 28.40 | 3.47 / 3.70 | - | 31.62 / 32.11 | 2900 | no |
| 83 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/text/d128 | 8159 | 28.11 / 28.35 | 3.21 / 3.33 | - | 31.31 / 31.62 | 2900 | no |
| 84 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 8159 | 28.18 / 28.43 | 21.25 / 21.69 | - | 49.45 / 50.08 | 2900 | no |
| 85 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 8159 | 28.22 / 29.70 | 20.57 / 24.06 | - | 48.78 / 53.50 | 2900 | no |
| 86 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 8159 | 28.23 / 28.53 | 3.52 / 4.02 | - | 31.78 / 32.55 | 2900 | no |
| 87 | vidore_v3_industrial \| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 8159 | 28.21 / 28.46 | 3.26 / 3.57 | - | 31.49 / 31.96 | 2900 | no |
| 88 | vidore_v3_industrial \| fixed_tokens \| bm25/text | 8159 | - | 0.78 / 0.90 | - | 0.78 / 0.91 | 14 | no |
| 89 | vidore_v3_industrial \| fixed_tokens \| bm25/caption | 8159 | - | 0.77 / 0.90 | - | 0.78 / 0.90 | 11 | no |
| 90 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 | 2313 | 28.29 / 28.54 | 7.29 / 7.46 | - | 35.58 / 36.12 | 4004 | no |
| 91 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 2313 | 28.53 / 30.43 | 7.71 / 9.67 | 263.67 / 496.32 | 302.37 / 532.24 | 7615 | no |
| 92 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d512 | 2313 | 28.20 / 28.44 | 6.91 / 7.04 | - | 35.11 / 35.42 | 4004 | no |
| 93 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d256 | 2313 | 28.15 / 29.20 | 1.94 / 2.13 | - | 30.09 / 32.07 | 4003 | no |
| 94 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d128 | 2313 | 28.24 / 29.28 | 1.87 / 2.20 | - | 30.12 / 31.47 | 4003 | no |
| 95 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 | 2313 | 28.26 / 28.59 | 7.21 / 8.21 | - | 35.48 / 36.91 | 4003 | no |
| 96 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 2313 | 28.48 / 29.26 | 7.48 / 8.59 | 174.60 / 491.66 | 210.55 / 527.74 | 6619 | no |
| 97 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d512 | 2313 | 28.24 / 29.05 | 6.80 / 7.87 | - | 35.06 / 37.08 | 4004 | no |
| 98 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d256 | 2313 | 28.24 / 28.50 | 1.96 / 2.09 | - | 30.22 / 30.50 | 4003 | no |
| 99 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d128 | 2313 | 28.22 / 28.49 | 1.82 / 1.95 | - | 30.05 / 30.37 | 4003 | no |
| 100 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/caption/d768 | 2313 | 28.33 / 29.42 | 7.42 / 8.56 | - | 35.75 / 38.14 | 4003 | no |
| 101 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/caption/d512 | 2313 | 28.32 / 29.79 | 6.90 / 7.53 | - | 35.23 / 37.75 | 4003 | no |
| 102 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/caption/d256 | 2313 | 28.19 / 28.48 | 1.95 / 2.06 | - | 30.14 / 30.50 | 4003 | no |
| 103 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/caption/d128 | 2313 | 28.22 / 28.46 | 1.83 / 1.93 | - | 30.04 / 30.33 | 4003 | no |
| 104 | vidore_v3_pharmaceuticals \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 2313 | - | 0.45 / 0.55 | 323.02 / 490.59 | 323.44 / 491.04 | 5480 | no |
| 105 | vidore_v3_pharmaceuticals \| page_image \| bm25/caption | 2313 | - | 0.44 / 0.51 | - | 0.44 / 0.51 | 11 | no |
| 106 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/text/d768 | 3119 | 28.07 / 28.42 | 9.13 / 9.29 | - | 37.21 / 37.82 | 2788 | no |
| 107 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/text/d512 | 3119 | 28.13 / 28.45 | 8.61 / 8.76 | - | 36.76 / 37.10 | 2787 | no |
| 108 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/text/d256 | 3119 | 28.09 / 28.44 | 2.17 / 2.28 | - | 30.25 / 30.68 | 2787 | no |
| 109 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/text/d128 | 3119 | 28.02 / 28.46 | 2.04 / 2.29 | - | 30.07 / 30.79 | 2787 | no |
| 110 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/caption/d768 | 3119 | 28.22 / 28.51 | 9.25 / 10.05 | - | 37.49 / 38.74 | 2787 | no |
| 111 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/caption/d512 | 3119 | 28.25 / 31.33 | 8.70 / 9.46 | - | 36.98 / 40.22 | 2787 | no |
| 112 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/caption/d256 | 3119 | 28.13 / 28.40 | 2.16 / 2.32 | - | 30.30 / 30.66 | 2787 | no |
| 113 | vidore_v3_pharmaceuticals \| fixed_tokens \| dense embeddinggemma-2/caption/d128 | 3119 | 28.19 / 28.52 | 2.03 / 2.30 | - | 30.23 / 30.89 | 2787 | no |
| 114 | vidore_v3_pharmaceuticals \| fixed_tokens \| bm25/text | 3119 | - | 0.48 / 0.56 | - | 0.48 / 0.56 | 11 | no |
| 115 | vidore_v3_pharmaceuticals \| fixed_tokens \| bm25/caption | 3119 | - | 0.48 / 0.55 | - | 0.49 / 0.56 | 8 | no |
| 116 | scifact \| page_image \| dense embeddinggemma-2/text/d768 | 5183 | 28.53 / 29.86 | 15.92 / 18.17 | - | 44.44 / 47.94 | 2815 | no |
| 117 | scifact \| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 5183 | 30.34 / 31.23 | 18.44 / 18.83 | 293.44 / 462.75 | 341.32 / 510.37 | 6544 | no |
| 118 | scifact \| page_image \| dense embeddinggemma-2/text/d512 | 5183 | 28.32 / 29.12 | 13.71 / 14.97 | - | 42.01 / 44.36 | 2815 | no |
| 119 | scifact \| page_image \| dense embeddinggemma-2/text/d256 | 5183 | 28.16 / 28.63 | 2.73 / 2.87 | - | 30.89 / 31.71 | 2814 | no |
| 120 | scifact \| page_image \| dense embeddinggemma-2/text/d128 | 5183 | 28.16 / 28.42 | 2.50 / 2.64 | - | 30.67 / 31.02 | 2814 | no |
| 121 | scifact \| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 5183 | - | 0.60 / 0.73 | 296.30 / 460.58 | 296.90 / 461.26 | 6318 | no |
| 122 | scifact \| fixed_tokens \| dense embeddinggemma-2/text/d768 | 5541 | 28.27 / 29.33 | 15.03 / 15.32 | - | 43.32 / 45.41 | 2853 | no |
| 123 | scifact \| fixed_tokens \| dense embeddinggemma-2/text/d512 | 5541 | 28.19 / 30.40 | 14.21 / 16.57 | - | 42.40 / 45.92 | 2850 | no |
| 124 | scifact \| fixed_tokens \| dense embeddinggemma-2/text/d256 | 5541 | 28.34 / 33.66 | 2.92 / 6.78 | - | 31.26 / 40.48 | 2850 | no |
| 125 | scifact \| fixed_tokens \| dense embeddinggemma-2/text/d128 | 5541 | 30.34 / 34.30 | 3.59 / 5.08 | - | 34.11 / 39.72 | 2851 | no |
| 126 | scifact \| fixed_tokens \| bm25/text | 5541 | - | 0.59 / 0.72 | - | 0.60 / 0.73 | 13 | no |
| 127 | scifact \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 5183 | 29.55 / 30.54 | 18.54 / 18.94 | 296.00 / 419.66 | 344.53 / 468.31 | 53665 | no |
| 128 | scifact \| page_image \| bm25/text + d1-2b (text) | 5183 | - | 0.64 / 0.77 | 292.76 / 397.79 | 293.41 / 398.32 | 49418 | no |
| 129 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 5244 | 29.48 / 30.29 | 18.67 / 19.28 | 508.85 / 642.88 | 557.61 / 690.82 | 11640 | no |
| 130 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 5244 | 29.79 / 30.56 | 18.78 / 19.31 | 507.31 / 642.84 | 555.92 / 692.33 | 11639 | no |
| 131 | vidore_v3_industrial \| page_image \| bm25/text + d1-2b (text) | 5244 | - | 0.70 / 0.79 | 515.26 / 643.86 | 516.02 / 644.70 | 4145 | no |
| 132 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 2313 | 29.95 / 30.49 | 9.11 / 9.30 | 248.41 / 467.78 | 286.65 / 506.87 | 7127 | no |
| 133 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 2313 | 29.59 / 30.56 | 9.21 / 9.56 | 222.08 / 450.58 | 260.99 / 488.35 | 7126 | no |
| 134 | vidore_v3_pharmaceuticals \| page_image \| bm25/text + d1-2b (text) | 2313 | - | 0.51 / 0.58 | 258.91 / 463.60 | 259.38 / 464.07 | 4133 | no |
| 135 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 | 2942 | 28.09 / 28.59 | 9.02 / 10.03 | - | 37.02 / 38.22 | 7484 | no |
| 136 | vidore_v3_finance_en \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 2942 | 30.38 / 33.90 | 11.10 / 12.38 | 8877.91 / 14990.11 | 8920.48 / 15031.54 | 15318 | no |
| 137 | vidore_v3_finance_en \| page_image \| bm25/text | 2942 | - | 0.51 / 0.58 | - | 0.51 / 0.58 | 20 | no |
| 138 | vidore_v3_finance_en \| page_image \| bm25/text + d1-2b (image) | 2942 | - | 0.65 / 0.77 | 5100.48 / 10548.29 | 5101.14 / 10548.95 | 5698 | no |
| 139 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 | 5244 | 28.76 / 30.72 | 15.44 / 18.08 | - | 44.23 / 48.17 | 3154 | no |
| 140 | vidore_v3_industrial \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 5244 | 30.94 / 31.93 | 18.86 / 19.34 | 2460.22 / 2565.60 | 2509.94 / 2615.75 | 8499 | no |
| 141 | vidore_v3_industrial \| page_image \| bm25/text | 5244 | - | 0.64 / 0.76 | - | 0.65 / 0.76 | 22 | no |
| 142 | vidore_v3_industrial \| page_image \| bm25/text + d1-2b (image) | 5244 | - | 0.79 / 0.89 | 2427.40 / 2522.95 | 2428.27 / 2523.61 | 5257 | no |
| 143 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 | 2313 | 28.65 / 30.86 | 7.39 / 8.50 | - | 36.09 / 38.65 | 2866 | no |
| 144 | vidore_v3_pharmaceuticals \| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (image) | 2313 | 30.74 / 31.10 | 9.35 / 9.55 | 2033.44 / 2291.29 | 2073.45 / 2331.42 | 7998 | no |
| 145 | vidore_v3_pharmaceuticals \| page_image \| bm25/text | 2313 | - | 0.45 / 0.52 | - | 0.45 / 0.52 | 36 | no |
| 146 | vidore_v3_pharmaceuticals \| page_image \| bm25/text + d1-2b (image) | 2313 | - | 0.56 / 0.63 | 1991.02 / 2214.65 | 1991.57 / 2215.21 | 6083 | no |

## Breakdown by query type

nDCG@10 by query tag `query_type:*` for the top 5 pipelines per dataset of the headline table (n = queries with the tag). Only runs that scored the dataset's largest query set are ranked, so query samples don't crowd out full runs.

### scifact

_No `query_type:*` tags on this dataset's queries._

### vidore_v3_finance_en

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 + d1-2b (text) | 0.614 | 0.743 (n=48) | 0.448 (n=52) | 0.682 (n=33) | 0.679 (n=136) | 0.413 (n=24) | 0.640 (n=101) | 0.528 (n=54) |
| page_image \| bm25/text + d1-2b (text) | 0.577 | 0.741 (n=48) | 0.378 (n=52) | 0.640 (n=33) | 0.647 (n=136) | 0.445 (n=24) | 0.623 (n=101) | 0.436 (n=54) |
| page_image \| dense embeddinggemma-2/image/d768 + d1-2b (text) | 0.566 | 0.696 (n=48) | 0.378 (n=52) | 0.619 (n=33) | 0.628 (n=136) | 0.441 (n=24) | 0.588 (n=101) | 0.484 (n=54) |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.548 | 0.683 (n=48) | 0.362 (n=52) | 0.635 (n=33) | 0.587 (n=136) | 0.386 (n=24) | 0.579 (n=101) | 0.486 (n=54) |
| page_image \| dense embeddinggemma-2/caption/d768 | 0.543 | 0.650 (n=48) | 0.410 (n=52) | 0.627 (n=33) | 0.608 (n=136) | 0.370 (n=24) | 0.582 (n=101) | 0.465 (n=54) |

### vidore_v3_industrial

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.470 | 0.546 (n=44) | 0.553 (n=29) | 0.378 (n=55) | 0.612 (n=125) | 0.416 (n=28) | 0.713 (n=29) | 0.186 (n=67) |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.453 | 0.551 (n=44) | 0.509 (n=29) | 0.381 (n=55) | 0.553 (n=125) | 0.423 (n=28) | 0.694 (n=29) | 0.220 (n=67) |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.443 | 0.520 (n=44) | 0.481 (n=29) | 0.384 (n=55) | 0.548 (n=125) | 0.442 (n=28) | 0.669 (n=29) | 0.192 (n=67) |
| page_image \| bm25/caption | 0.431 | 0.518 (n=44) | 0.479 (n=29) | 0.356 (n=55) | 0.555 (n=125) | 0.406 (n=28) | 0.690 (n=29) | 0.153 (n=67) |
| page_image \| bm25/text | 0.428 | 0.523 (n=44) | 0.473 (n=29) | 0.365 (n=55) | 0.559 (n=125) | 0.402 (n=28) | 0.671 (n=29) | 0.145 (n=67) |

### vidore_v3_pharmaceuticals

| Pipeline | All | boolean | compare-contrast | enumerative | extractive | multi-hop | numerical | open-ended |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_image \| dense embeddinggemma-2/text/d768 + bge-reranker-v2-m3 (text) | 0.601 | 0.686 (n=38) | 0.630 (n=59) | 0.652 (n=58) | 0.691 (n=102) | 0.613 (n=35) | 0.795 (n=50) | 0.478 (n=144) |
| page_image \| dense embeddinggemma-2/caption/d768 | 0.596 | 0.640 (n=38) | 0.648 (n=59) | 0.631 (n=58) | 0.645 (n=102) | 0.566 (n=35) | 0.738 (n=50) | 0.518 (n=144) |
| page_image \| dense embeddinggemma-2/image/d768 + bge-reranker-v2-m3 (text) | 0.593 | 0.674 (n=38) | 0.628 (n=59) | 0.628 (n=58) | 0.659 (n=102) | 0.602 (n=35) | 0.774 (n=50) | 0.489 (n=144) |
| page_image \| bm25/text + bge-reranker-v2-m3 (text) | 0.591 | 0.678 (n=38) | 0.613 (n=59) | 0.639 (n=58) | 0.680 (n=102) | 0.622 (n=35) | 0.787 (n=50) | 0.468 (n=144) |
| page_image \| dense embeddinggemma-2/caption/d512 | 0.587 | 0.642 (n=38) | 0.639 (n=59) | 0.607 (n=58) | 0.621 (n=102) | 0.563 (n=35) | 0.736 (n=50) | 0.514 (n=144) |

## Skipped configs

| Config | Reason |
| --- | --- |
| vidore_v3_finance_en \| page_image \| embeddinggemma-2/image/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_finance_en \| page_image \| embeddinggemma-2/text/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/text/d3072 \| jev/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/text/d3072 \| bge-reranker-v2-m3/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| page_image \| bm25/text \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_finance_en \| fixed_tokens \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| embeddinggemma-2/image/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_industrial \| page_image \| embeddinggemma-2/text/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_industrial \| page_image \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/text/d3072 \| jev/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/text/d3072 \| bge-reranker-v2-m3/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| page_image \| bm25/text \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_industrial \| fixed_tokens \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| embeddinggemma-2/image/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_pharmaceuticals \| page_image \| embeddinggemma-2/text/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/text/d3072 \| jev/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/text/d3072 \| bge-reranker-v2-m3/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| page_image \| bm25/text \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/caption/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/caption/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| vidore_v3_pharmaceuticals \| fixed_tokens \| openai-te3-large/caption/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| embeddinggemma-2/text/d768 \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| scifact \| page_image \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| openai-te3-large/text/d3072 \| jev/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| openai-te3-large/text/d3072 \| bge-reranker-v2-m3/text | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| page_image \| bm25/text \| jev/text | missing API key TYPESAFE_API_KEY (needed by jev) |
| scifact \| fixed_tokens \| openai-te3-large/text/d3072 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| fixed_tokens \| openai-te3-large/text/d1024 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |
| scifact \| fixed_tokens \| openai-te3-large/text/d256 \| none | missing API key OPENAI_API_KEY (needed by openai-te3-large) |

## Provenance

- Generated 2026-12-16 00:21 UTC by mmrag 0.1.0.dev0 from the database; 161 run(s); relevance policy `page`.
- Code version (exporter): `0.1.0.dev0+78b685699ccc.dirty`; runs were produced with: `0.0.0+unknown+nogit`, `0.1.0.dev0+nogit`.
- Bundle format version 1, dataset contract version 1.

**Datasets (pinned revisions)**

| Dataset | Revision | Source | Loader | Query language |
| --- | --- | --- | --- | --- |
| vidore_v3_finance_en | `7f432c176d82e27546501ad8064a713ac3071809` | https://huggingface.co/datasets/vidore/vidore_v3_finance_en | vidore_v3 1 | en |
| vidore_v3_pharmaceuticals | `3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c` | https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals | vidore_v3 1 | en |
| vidore_v3_industrial | `e26c864724f5dd71a3d7d739272d95637764cee9` | https://huggingface.co/datasets/vidore/vidore_v3_industrial | vidore_v3 1 | en |
| scifact | `b3b5335604bf5ee3c4447671af975ea25143d4f5+2938d17dc3b0` | https://huggingface.co/datasets/BeIR/scifact | beir 1 | - |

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
| `fdcee7b30bc9` | Linux 4.19.0-gvisor (x86_64) | unknown | 906.2 | cuda (NVIDIA L40S) | no |
| `6b32bbfc6661` | Linux 4.19.0-gvisor (x86_64) | unknown | 335.0 | cuda (NVIDIA L40S) | no |
