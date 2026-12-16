# Phase 2 measured results and reproduction evidence

## Workload and protocol

Completed real SciFact training, validation, held-out evaluation and inference runs are frozen under [benchmarks/phase2-v1](benchmarks/phase2-v1/). Reports retain source hashes and compressed exact source snapshots for each stage. Model weights, downloaded text and feature/index binaries stay in ignored local artifact directories. The raw query artifact is compressed as `queries.json.gz`; analysis commands accept this form. Original report hashes and local artifact references are preserved.

All 5,183 documents are shared across query splits. Exact normalized-text overlap removes two original development queries, leaving **646 train / 161 validation / 300 test queries**. The official test split has 339 positive judgments. This is held-out-query evaluation with a previously published test split and potentially correlated topics. Features are pinned MiniLM, normalized float32, max sequence length 256. The feature cache records reuse of byte-identical arrays and their original encoding durations.

Five predeclared one-factor tower configurations compare dimension 64/128, learning rate 0.001/0.0003, batch 32/64 and explicit negatives 4/8. Epoch/checkpoint selection uses validation NDCG@10. ANN and pool selection are frozen before test evaluation. The selected tower is **384→128→128**, with independent query/document parameter tensors, learning rate 0.001, batch 32, four explicit negatives, and **epoch 13**. The selected pairwise residual ranker uses hidden width 64 and epoch 2. The transformer stays frozen.

The selected HNSW parameters are M=16, efConstruction=100 and efSearch=64. Pool size 50 wins the validation dense-plus-ranker comparison. BM25 defaults are k1=1.2 and b=0.75 with corpus-fitted unigram counts. TF-IDF uses corpus-fitted unigrams/bigrams.

## Held-out quality at K=10

| Pipeline | Recall | MRR | NDCG | MAP@10 | Hit Rate |
|---|---:|---:|---:|---:|---:|
| tfidf | 0.7319 | 0.5548 | 0.5924 | 0.5423 | 0.7500 |
| bm25 | 0.7843 | 0.6258 | 0.6602 | 0.6153 | 0.8033 |
| dense-flat | 0.7833 | 0.6047 | 0.6451 | 0.5959 | 0.7933 |
| two-tower-flat | 0.6811 | 0.5809 | 0.6030 | 0.5764 | 0.6867 |
| two-tower-hnsw | 0.6811 | 0.5809 | 0.6030 | 0.5764 | 0.6867 |
| tfidf+ranker | 0.8057 | 0.6325 | 0.6711 | 0.6241 | 0.8200 |
| dense-flat+ranker | 0.7860 | 0.6189 | 0.6570 | 0.6126 | 0.7967 |
| two-tower-flat+ranker | 0.7247 | 0.5827 | 0.6150 | 0.5763 | 0.7367 |

The [complete table](benchmarks/phase2-v1/comparison.md) contains all eight pipelines at K=5/10/20, for 24 configuration/cutoff results. Result coverage is 1.0 in these cases. MAP@K uses total judged positives as its AP denominator. Candidate recall is retained as the reranking ceiling.

**Negative result.** The trained tower falls from pretrained dense Recall@10 0.7833 to 0.6811 and NDCG@10 0.6451 to 0.6030. It improves NDCG over TF-IDF slightly while losing recall. Small-supervision overfitting, negative-label incompleteness and the frozen-feature bottleneck are plausible investigation directions. This run does not identify a unique cause. The loss/history plot and query-level comparisons provide the evidence for further development-only experiments.

**Reranking result.** TF-IDF plus the ranker increases NDCG@10 from 0.5924 to 0.6711 and Recall@10 from 0.7319 to 0.8057 on the same 300 queries. Its paired query bootstrap NDCG difference is +0.0786, exploratory 95% interval [+0.0423,+0.1174], 2,000 draws, seed 42. The point difference versus BM25 is +0.0109 with interval [-0.0194,+0.0425]. Multiple comparisons are unadjusted, labels are incomplete, and correlated claims limit generalization. [Paired evidence](benchmarks/phase2-v1/paired-comparisons.json).

## Training and optimization

| Setting | Output dimension | LR | Batch | Explicit negatives | Best epoch | Validation NDCG@10 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| base64 | 64 | 0.001 | 32 | 4 | 14 | 0.6377 | 17.70 |
| dim128 | 128 | 0.001 | 32 | 4 | 13 | 0.6477 | 16.33 |
| lr-small | 64 | 0.0003 | 32 | 4 | 13 | 0.6436 | 16.18 |
| batch64 | 64 | 0.001 | 64 | 4 | 14 | 0.6411 | 17.85 |
| negatives8 | 64 | 0.001 | 32 | 8 | 13 | 0.6430 | 17.76 |

Selected-epoch training loss **0.1350**, validation loss **1.3168**. The selected model has **131,584 trainable parameters**. All epoch histories, early-stop lengths and checkpoints are recorded in [training.json](benchmarks/phase2-v1/training.json). Training durations include candidate mining, validation and checkpoint work and were measured on a shared local host. They are approximate execution observations.

Dimension 128 achieved the best validation score in this small sweep. The lower learning rate stopped before reaching a better checkpoint. Increasing batch size or negatives raised the contrastive comparison burden and did not improve the selected validation metric. These are observed associations within this budget, with one seed. Their loss magnitudes are not directly comparable because the candidate sets differ.

![Training loss and validation NDCG](benchmarks/phase2-v1/training-history.png)

## ANN and index tradeoffs

| Validation M | efSearch | Neighbor agreement@10 | Qrel NDCG@10 | Warm lookup P95 ms | Index MiB |
|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 0.8720 | 0.6482 | 0.0196 | 2.928 |
| 8 | 64 | 0.9832 | 0.6482 | 0.0290 | 2.928 |
| 16 | 16 | 0.9261 | 0.6415 | 0.0205 | 3.244 |
| 16 | 64 | 0.9925 | 0.6477 | 0.0338 | 3.244 |

Selected HNSW test neighbor agreement@10 is **0.9963**. Eleven test queries miss at least one exact top-10 neighbor. Aggregate qrel metrics at K=10 equal the exact learned-space result in this run. Neighbor fidelity and judged relevance are separate measurements.

**Timing-label erratum from the pre-merge review:** the frozen warm-quality table includes BM25 query vectorization, whereas TF-IDF/dense queries are pre-encoded. Its blanket exclusion of text encoding is therefore too broad for BM25. Measurements and original artifact bytes are preserved; future reports label this exception. This does not affect the separate MiniLM text-inference measurements below.

## Actual text inference

This benchmark executes MiniLM text encoding, learned query projection, FAISS retrieval and optional pair reranking in one process. Document vectors/features are resident. There is one warm-up pass and three timed repetitions of the same 32 test queries, producing 96 per-query observations per pipeline. HTTP, request queueing, startup and document indexing are excluded. The first two inference runs were exploratory; v3 is the designated primary after adding explicit per-summary timing scopes and the CLI tracing switch. Configuration/checkpoint selection did not change. Held-out quality was repeated for report-scope clarification and reproduced identically.

| Pipeline | P50 ms | P95 ms | P99 ms | Serial timed-call rate/s |
|---|---:|---:|---:|---:|
| two-tower-flat | 2.822 | 3.458 | 3.577 | 348.9 |
| two-tower-hnsw | 2.834 | 3.449 | 3.589 | 347.3 |
| two-tower-flat+ranker | 2.924 | 3.504 | 3.650 | 336.9 |

The serial rate is the inverse of measured call durations and excludes surrounding loop overhead. All three actual-text profiles retrieve 50 candidates. The pre-encoded quality run requests 50 for most profiles and 20 for standalone BM25/HNSW, and reuses the same timing observations across metric cutoffs K=5/10/20. Candidate counts are exposed in the full table; use the matched 50-candidate actual-text profiles for exact/ANN inference comparisons. Stage quantiles are in [inference.json](benchmarks/phase2-v1/inference.json); quantiles of separate stages are not additive. The residual ranker/formatting stage includes candidate feature gathering and ordering. Existing Phase 1 HTTP results remain a separate measurement scope.

| Batch size | Fixed workload queries | Whole-workload P50 ms | Measured queries/s |
|---:|---:|---:|---:|
| 1 | 32 | 88.22 | 362.7 |
| 16 | 32 | 42.34 | 756.1 |
| 32 | 32 | 42.72 | 750.4 |

Batch 16 measured **2.08×** the sequential query-encoding throughput on this fixed workload. Batch 32 supplied no further gain in the designated run. Only three whole-workload repetitions are available, so these values have substantial timing uncertainty. Model output equivalence is checked across batch sizes within absolute tolerance 1e-4.

## Hardware, size and memory

Measured environment: macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.14.2, 10 logical CPUs, 16 GiB RAM, CPU execution with one torch/FAISS thread. Native runtime paths and actual package versions are recorded. [Environment freeze](benchmarks/phase2-v1/environment.lock.txt) is an environment record rather than a portable lockfile.

Selected tower checkpoint is 530,289 bytes; ranker checkpoint is 396,745 bytes. The cached frozen MiniLM weight file adds 90,868,376 bytes (86.66 MiB), with tokenizer/config assets and runtime overhead additional. Its hash is in `model-assets.json` in the frozen bundle. Inference process RSS snapshots are 592.9 MiB before and 668.1 MiB after the workload. These are process observations, with models, indexes, feature copies and runtime overhead included. No sampled peak, isolated native-memory or long-term stability claim is made.

FAISS index build time, serialized bytes, retained-vector bytes and noisy RSS deltas are retained per configuration. Dense raw vector payload scales with dimension. One 5,183×128 float32 copy is about 2.53 MiB versus 7.59 MiB at 384 dimensions. This reduction accompanies the measured relevance regression.

![Quality and warm index/rerank latency](benchmarks/phase2-v1/quality-latency.png)

## Error analysis

The [human-readable report](benchmarks/phase2-v1/errors.md) includes actual query examples, paired IDs and candidate rankings. The [machine-readable report](benchmarks/phase2-v1/errors.json) retains all affected query IDs. Observations include 94 learned-flat queries with no relevant top-10 result versus 62 for pretrained dense, 49 dense-rerank improvements and 41 degradations, and 11 ANN neighbor-miss queries. Hypotheses are labeled and require document-level review.

## Validation and limitations

The full local suite passes **184 tests**, zero skips, with three dependency warnings. This adds 15 meaningful cases over the recreated 169-test baseline. Black checks 80 Python files, flake8 and mypy pass (48 source files), Bandit reports zero findings and the unchanged deterministic retrieval gate passes. The complete synthetic-feature smoke test trains, exports/reloads FAISS, retrieves, scores, benchmarks and analyzes errors without model downloads. A real standalone CLI query against the learned HNSW artifact was also executed. These counts describe the frozen initial implementation. The subsequent [pre-merge review](phase-2-review.md) records 195 passing local tests, dependency-audit blockers and an explicit offline CI smoke job. The original branch has been pushed, but Phase 2 remote CI remains unverified; the workflow runs on pull requests or main pushes.

CPU is the measured device. CUDA absence/error behavior is tested, while actual GPU training is unverified. The frozen encoder and small development sample constrain model capacity. Negatives use incomplete labels, exact grouping leaves semantic correlations, and one seed does not establish robustness. Checkpoints are inference states without optimizer/RNG resume. Learned-model HTTP/container deployment and concurrent load remain additional integration work. Published artifacts preserve exact measured source versions, which can precede later documentation, tracing and analysis-only fixes. No claim of production capacity or independent test/pretraining contamination audit is supported.

## Reproduction and artifact map

Use [model-training.md](model-training.md) for prepare/train/validate/evaluate/benchmark/embed/index/query commands and the native-runtime setup. Use [learning-guide.md](learning-guide.md) for code-connected concepts and interview exercises. The public test report preserves its original raw-query filename; the CLI reads the compressed `queries.json.gz` alongside it. Source snapshots are gzip-compressed JSON maps of original file contents. Index/checkpoint paths refer to ignored local outputs and can be regenerated.

Primary paths are `evaluation/reports/phase2-training-v2`, `phase2-validation-v1`, `phase2-test-v2`, `phase2-inference-v3` and `phase2-analysis-v2`. Update output names together for a fresh run. The two quality runs have identical metrics. No result was selected by its held-out score or best observed runtime.

## Configuration tradeoffs and next experiments

For the measured quality objective, TF-IDF plus the ranker has the highest point NDCG@10, with an uncertain difference from strong BM25. BM25 remains a training-free baseline worth retaining. The selected trained tower is the strongest validation tower in this sweep, while pretrained dense retrieval remains better on the held-out queries. Reducing its vector dimension trades relevance for a smaller vector payload.

For ANN, M=8/efSearch=64 yields validation agreement 0.9832 with a smaller index and lower warm lookup latency than M=16/efSearch=64 at 0.9925. The latter wins the predeclared maximum-fidelity criterion. A deployment with a lower acceptable agreement target could choose differently. efConstruction was held fixed, so this run does not establish its optimal setting. Batch 16 has the highest point encoding throughput, with a small difference from batch 32 requiring more repeated trials.

Next improvements should use development data to test regularization, shared-weight or residual projection variants, negative-label quality and larger supervision. Full transformer adaptation, a pretrained cross-encoder comparison, additional datasets/seeds and dedicated-hardware workloads would broaden evidence. Learned-model HTTP lifecycle support should bind checkpoint/encoder/index identity before concurrent service benchmarks. Training-state resume would additionally save optimizer and RNG state.

## Created and modified files

| Area | Files and responsibilities |
|---|---|
| Models and data | `neural/config.py`, `data.py`, `models.py`, `training.py`, `metrics.py`, `__init__.py` |
| Retrieval/ranking | `neural/retrieval.py`, `lexical.py`; additive restore constructor in `evaluation/search_backends.py` |
| Experiments and diagnostics | `neural/cli.py`, `experiment.py`, `analysis.py`, `configs/neural/scifact.yaml` |
| Validation | `tests/test_neural_training.py`, `tests/test_neural_pipeline.py`, shared fixture in `tests/conftest.py`; neural mypy target in `pyproject.toml`; virtual-environment exclusion in `.flake8` |
| Dependencies | `requirements-training.txt` explicitly declares torch and plotting support while reusing existing experiment dependencies |
| Required new documentation | `docs/phase-2-plan.md`, `model-training.md`, `learning-guide.md`, `error-analysis.md`, `phase-2-results.md`, and two `docs/adr/` decisions |
| Existing documentation | `README.md`, `CHANGELOG.md`, `RESUME_EVIDENCE.md`, `docs/ARCHITECTURE.md`, `EXPERIMENTS.md`, `BENCHMARKS.md`, `DATASETS.md` |
| Frozen evidence | `docs/benchmarks/phase2-v1/` contains training/validation/test/inference reports, per-query gzip, exact source snapshots, features/split manifest, selection files, errors, tables/charts, environment freeze, verification and resume evidence |

## Interview questions tied to this implementation

- Why freeze MiniLM and train independent heads? What information can those heads recover or lose?
- Why start the two towers with equal values in separate tensors? How do you prove both receive gradients?
- Why does the loss use log-sum-exp over multiple positives? What goes wrong with diagonal-only labels?
- How are hard and uniform negatives chosen, and which unknown positives remain a risk?
- Why can a small training loss coexist with the measured dense-baseline regression?
- How is validation selection frozen before held-out evaluation, and what hashes are checked?
- Why can a ranker improve TF-IDF substantially while still degrading some individual queries?
- What distinguishes candidate recall, query coverage, MAP and ANN neighbor agreement?
- Why do the K=5/10/20 table rows share timings, and where are candidate budgets different?
- What is included in the 32-query batch workload and the 96-observation in-process benchmark?
- Why can HNSW's warm lookup gain have little effect on text-to-ranked-ID latency?
- What is measured by RSS snapshots, vector bytes, checkpoint bytes and serialized index bytes?
- What additional state is needed for training resume or a learned-model multi-worker HTTP rollout?
