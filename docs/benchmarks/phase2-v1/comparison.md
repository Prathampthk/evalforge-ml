# Held-out retrieval comparison

Experiment `8d7d6dad8d55cfbc3e67`.

Latency covers warm pre-encoded candidate search and optional reranking. Text encoding, learned projection, HTTP and startup are excluded.

| Configuration | K | Recall | Precision | MRR | NDCG | MAP@K | Result coverage | Candidate recall | Mean candidates | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tfidf | 5 | 0.6722 | 0.1453 | 0.5476 | 0.5720 | 0.5333 | 1.0000 | 0.8573 | 50.0 | 2.634 |
| tfidf | 10 | 0.7319 | 0.0807 | 0.5548 | 0.5924 | 0.5423 | 1.0000 | 0.8573 | 50.0 | 2.634 |
| tfidf | 20 | 0.8153 | 0.0455 | 0.5600 | 0.6144 | 0.5491 | 1.0000 | 0.8573 | 50.0 | 2.634 |
| bm25 | 5 | 0.7159 | 0.1553 | 0.6167 | 0.6361 | 0.6035 | 1.0000 | 0.8232 | 20.0 | 0.933 |
| bm25 | 10 | 0.7843 | 0.0867 | 0.6258 | 0.6602 | 0.6153 | 1.0000 | 0.8232 | 20.0 | 0.933 |
| bm25 | 20 | 0.8232 | 0.0460 | 0.6284 | 0.6709 | 0.6186 | 1.0000 | 0.8232 | 20.0 | 0.933 |
| dense-flat | 5 | 0.7379 | 0.1640 | 0.5997 | 0.6293 | 0.5883 | 1.0000 | 0.8920 | 50.0 | 0.136 |
| dense-flat | 10 | 0.7833 | 0.0883 | 0.6047 | 0.6451 | 0.5959 | 1.0000 | 0.8920 | 50.0 | 0.136 |
| dense-flat | 20 | 0.8373 | 0.0475 | 0.6089 | 0.6599 | 0.6005 | 1.0000 | 0.8920 | 50.0 | 0.136 |
| two-tower-flat | 5 | 0.6306 | 0.1387 | 0.5751 | 0.5862 | 0.5688 | 1.0000 | 0.7877 | 50.0 | 0.065 |
| two-tower-flat | 10 | 0.6811 | 0.0757 | 0.5809 | 0.6030 | 0.5764 | 1.0000 | 0.7877 | 50.0 | 0.065 |
| two-tower-flat | 20 | 0.7330 | 0.0412 | 0.5851 | 0.6171 | 0.5805 | 1.0000 | 0.7877 | 50.0 | 0.065 |
| two-tower-hnsw | 5 | 0.6306 | 0.1387 | 0.5751 | 0.5862 | 0.5688 | 1.0000 | 0.7330 | 20.0 | 0.035 |
| two-tower-hnsw | 10 | 0.6811 | 0.0757 | 0.5809 | 0.6030 | 0.5764 | 1.0000 | 0.7330 | 20.0 | 0.035 |
| two-tower-hnsw | 20 | 0.7330 | 0.0412 | 0.5851 | 0.6172 | 0.5805 | 1.0000 | 0.7330 | 20.0 | 0.035 |
| tfidf+ranker | 5 | 0.7351 | 0.1627 | 0.6238 | 0.6475 | 0.6135 | 1.0000 | 0.8573 | 50.0 | 2.833 |
| tfidf+ranker | 10 | 0.8057 | 0.0900 | 0.6325 | 0.6711 | 0.6241 | 1.0000 | 0.8573 | 50.0 | 2.833 |
| tfidf+ranker | 20 | 0.8423 | 0.0473 | 0.6350 | 0.6808 | 0.6269 | 1.0000 | 0.8573 | 50.0 | 2.833 |
| dense-flat+ranker | 5 | 0.7271 | 0.1600 | 0.6113 | 0.6367 | 0.6033 | 1.0000 | 0.8920 | 50.0 | 0.221 |
| dense-flat+ranker | 10 | 0.7860 | 0.0880 | 0.6189 | 0.6570 | 0.6126 | 1.0000 | 0.8920 | 50.0 | 0.221 |
| dense-flat+ranker | 20 | 0.8583 | 0.0483 | 0.6235 | 0.6757 | 0.6177 | 1.0000 | 0.8920 | 50.0 | 0.221 |
| two-tower-flat+ranker | 5 | 0.6737 | 0.1493 | 0.5765 | 0.5974 | 0.5681 | 1.0000 | 0.7877 | 50.0 | 0.149 |
| two-tower-flat+ranker | 10 | 0.7247 | 0.0813 | 0.5827 | 0.6150 | 0.5763 | 1.0000 | 0.7877 | 50.0 | 0.149 |
| two-tower-flat+ranker | 20 | 0.7647 | 0.0428 | 0.5853 | 0.6253 | 0.5793 | 1.0000 | 0.7877 | 50.0 | 0.149 |

AP@K divides the sum of precision at relevant ranks by the total number of judged positives. MAP@K macro-averages AP@K across queries. Result coverage is the fraction with any returned result; hit rate records judged-positive coverage.

## Validation-only training configurations

| Name | Dimension | Learning rate | Batch | Negatives | Best epoch | Validation NDCG@10 | Train seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| base64 | 64 | 0.001 | 32 | 4 | 14 | 0.6377 | 17.70 |
| dim128 | 128 | 0.001 | 32 | 4 | 13 | 0.6477 | 16.33 |
| lr-small | 64 | 0.0003 | 32 | 4 | 13 | 0.6436 | 16.18 |
| batch64 | 64 | 0.001 | 64 | 4 | 14 | 0.6411 | 17.85 |
| negatives8 | 64 | 0.001 | 32 | 8 | 13 | 0.6430 | 17.76 |

## Validation-only ANN settings

| M | efConstruction | efSearch | Neighbor agreement@10 | Qrel NDCG@10 | P95 lookup ms | Index bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 16 | 0.8720 | 0.6482 | 0.0196 | 3070630 |
| 8 | 100 | 64 | 0.9832 | 0.6482 | 0.0290 | 3070630 |
| 16 | 100 | 16 | 0.9261 | 0.6415 | 0.0205 | 3401902 |
| 16 | 100 | 64 | 0.9925 | 0.6477 | 0.0338 | 3401902 |
