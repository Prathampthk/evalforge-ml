# Phase 2 resume evidence

- Implemented a reproducible PyTorch retrieval/ranking pipeline with independent two-tower projection models, pairwise reranking, and 24 configuration/cutoff comparisons over 5,183 SciFact documents and 300 held-out queries.
- Improved SciFact NDCG@10 from 0.5924 to 0.6711 and Recall@10 from 73.19% to 80.57% by applying a learned ranker to 50 TF-IDF candidates, with validation-selected training and a 300-query test evaluation.
- Measured 2.08× higher query-encoding throughput with batches of 16 versus sequential inference on a fixed 32-query CPU workload, retaining reproducible model/index artifacts and 184 passing local tests.

| Claim | Script / command | Dataset and result |
|---|---|---|
| 24 comparisons, 5,183 documents, 300 queries | `python -m neural.cli evaluate --config configs/neural/scifact.yaml --run evaluation/reports/phase2-training-v2 --output evaluation/reports/phase2-test-v2` after prepare/train/validate | SciFact official test; `test.json`, eight pipelines × K=5/10/20 |
| TF-IDF reranking quality improvement | Same evaluate command; `python -m neural.cli compare --report evaluation/reports/phase2-test-v2/report.json --output evaluation/reports/phase2-analysis-v2` | `test.json`, rows tfidf/tfidf+ranker at K=10; `queries.json.gz` and `paired-comparisons.json` |
| Batch throughput ratio | `python -m neural.cli benchmark --config configs/neural/scifact.yaml --run evaluation/reports/phase2-training-v2 --output evaluation/reports/phase2-inference-v3` | First 32 sorted SciFact test query IDs; `inference.json`, batch sizes 1/16 |
| 184 tests | `OMP_NUM_THREADS=1 python -m pytest tests/ -q` with documented macOS native-library configuration | Full local suite, including 15 new training/ranking/integration cases; `validation.json` in this bundle is the ML validation run, while engineering verification is in `verification.json` |

All result paths above refer to this frozen bundle or the named local experiment outputs. See ../../model-training.md for setup and fresh output directories. The transformer is frozen; the trainable parts are projection heads and the pairwise ranker. The two-tower alone regressed against pretrained dense retrieval, CPU batch measurements cover a short fixed workload, and Phase 2 remote CI/real GPU/learned-model HTTP performance remain unverified.
