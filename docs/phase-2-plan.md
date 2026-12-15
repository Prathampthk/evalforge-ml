# Phase 2 implementation plan and repository audit

## Audit baseline

Reviewed local main at `e707e94`, including Git history, the three entry points, dataset contracts, FAISS adapters, serving snapshots, metric definitions, HTTP load driver, test modules, dependency groups, telemetry and GitHub workflows. Historical evidence records 169 tests and eight passing CI jobs. Phase 2 validation will be recorded independently. Work is on local branch `phase-2-neural-ranking`.

## 1. Current architecture

- `evaluation.experiment` loads strict hashed BEIR datasets, builds TF-IDF or pinned MiniLM features, compares sparse/flat/HNSW/IVF/MMR search, and writes raw rankings, latency trials, source snapshots and paired bootstrap intervals.
- `serving.api:app` performs offline pinned MiniLM inference and exact FAISS retrieval against immutable filesystem snapshots. `evaluation.http_load` measures embedding-inclusive HTTP and encoder contention.
- The inherited `api:app` / `main.RAGPipeline` chunks input, retrieves, optionally filters, generates and evaluates answers. Shared-snapshot mode is opt-in for this path.
- Normal CI includes static checks, deterministic retrieval gates, provider-free tests and actual synthetic-encoder Docker snapshot integration. Extended public benchmarks are separate.

## 2. Existing capabilities

Recall/Precision/MRR/NDCG/Hit Rate, exact and approximate indexes, data hashing, reproducible configurations, pinned pretrained inference, dataset preparation, tracing, raw observations, multi-worker snapshot safety and published SciFact/ArguAna/FiQA results already exist. Reuse these implementations and retain their metric version and artifacts.

## 3. Technical limitations

No learned retrieval training loop or learned second-stage ranker exists. BM25, MAP, training-loss history and per-query model error analysis are absent. Published ANN times exclude encoding, whereas HTTP times include it. Training resources must be re-established because the historical temporary Python environment is gone. Cached model assets and real SciFact data remain available. Existing serving snapshots assume a specific encoder fingerprint. Retrofitting learned models into that persistence protocol without a complete lifecycle contract would risk compatibility.

## 4. Proposed improvements

Use the real SciFact development split for training and validation, with the official test split reserved for the final evaluation. Group identical normalized claim texts before splitting and reject cross-split overlap. Corpus documents remain shared, as in a query-held-out retrieval task. Original test scores are already public, which limits claims of an entirely unseen research benchmark.

Train independent PyTorch query/document projection towers on frozen pinned MiniLM text features. This is supervised representation learning with gradients through configurable MLP heads. Record explicitly which encoder is frozen. Cache features with exact corpus/query/model hashes to make local training affordable. Use multi-positive contrastive loss, in-batch candidates, explicit sampled negatives, AdamW, early stopping and safe state-dictionary checkpoints. Support CPU and explicit CUDA when available.

Train a lightweight pairwise ranker over frozen query/document features and their interactions. Mine candidates using a fixed pretrained first-stage retriever using development queries only. Treat unjudged sampled candidates as assumed negatives and document incomplete-label risk.

Integrate learned vectors with existing `SearchIndex` and its `RetrievalSpec` for exact/HNSW construction, persistence and ranking interfaces. Expose an encoder/retriever adapter plus command-line train/embed/index/evaluate/benchmark/compare/error-analysis operations. Add BM25 and versioned MAP/coverage by wrapping existing ranking metrics.

## 5. Independently reviewable milestones

1. Audit, plan and architecture decisions.
2. Strict configuration, leak-checked splits, hashed feature artifacts and model/loss contracts.
3. Training, validation, early stopping, checkpoint reload and a small complete training/retrieval test.
4. Existing FAISS integration, BM25, extended metrics and trained reranking.
5. Validation-only ablations, frozen selection, final test evaluation, stage and batch benchmarks, raw error analysis and comparison plots.
6. Full regression/static checks, CI smoke scope, documentation, learning guide and evidence-backed resume claims.

Each milestone receives relevant verification and a descriptive local commit after review. Remote pushes require new explicit approval for this phase.

## 6. Architectural changes

Add a small `neural` package for configuration, prepared feature data, PyTorch models, training, retrieval adapters and experiment commands. Existing evaluation and serving callers retain their current defaults. New model experiments have their own schema/version and output directories. Add a metric wrapper rather than modifying ranking-v2 or its baseline. Reuse existing telemetry, dataset loader, index adapter, provenance and atomic JSON writer.

## 7. Testing and benchmarking

Unit tests exercise shapes, unit normalization, multi-positive loss against a hand calculation, known-positive exclusion, split/group isolation, artifact hashes, checkpoint reload, early stopping, MAP, reranking order and invalid configuration. A tiny deterministic, explicitly synthetic feature fixture tests the full PyTorch → embedding → FAISS → metric path without downloads. Existing tests and the unchanged retrieval gate must pass.

Real experiments use all 5,183 SciFact documents. Predeclare a small validation sweep over output dimension, learning rate/batch size/negative count, HNSW search settings and candidate pool size. Select using validation NDCG@10 with deterministic tie handling. Evaluate selected trained models and fixed baselines at K=5/10/20 on the official test queries. Save selection conditions before accessing test metrics. Preserve raw losses, query rankings, ANN misses, stage trials, index/checkpoint sizes, RSS and environment/source hashes. Warm serial local model/index benchmarks and sequential/batched text encoding have explicit scopes. Existing HTTP performance evidence remains separately identified.

Use standard plotting tools to generate comparison charts from saved reports. Quality comparisons use matched query sets. Reports include zero-result coverage and candidate recall. Negative results receive equal documentation.

## 8. Risks and tradeoffs

- Small supervision can overfit independent towers and reduce relevance relative to pretrained cosine. Validation selects configurations, and the final report records actual outcomes.
- Frozen features constrain adaptation but reduce CPU training cost. Transformer fine-tuning is a future separately measured experiment.
- Same-corpus documents appear across query splits. This is a documented query-generalization protocol, with exact claim-text grouping and no test-label training or model selection.
- Unjudged documents can contain false negatives. Mask all known positives, record negative policy, and avoid treating absent labels as proven irrelevance.
- Local timings vary by host. Stage scopes, warmups, raw repetitions and actual memory definitions accompany every performance claim.
- Broad historical requirements can drift. Recreate an isolated environment and record actual dependency versions.
- Checkpoints/indexes must carry feature/model identity. Reject stale or mismatched artifacts and load tensors using `weights_only=True`.
- No full-training job belongs in ordinary CI. Keep its complete smoke test tiny and make extended runs explicit.

## Milestone status

Audit and design recorded before implementation. Results and completed validation will be appended as work proceeds.

- Recreated the isolated environment. Existing suite passed 169 tests with three dependency warnings.
- Prepared real pinned MiniLM features. Excluded two development queries matching normalized official test text; resulting query counts are 646 train, 161 validation and 300 test.
- Added configurable independent towers, multi-positive contrastive loss, explicit/in-batch negatives, AdamW, validation early stopping and hash-checked tensor checkpoints.
- Added pairwise residual ranking, BM25, ranking-v3 AP/coverage, source-snapshotted commands and existing FAISS restore integration. Fifteen focused tests pass, including a complete synthetic-feature training/index/query/metric experiment and core Retriever compatibility.
- Initial exploratory training is retained in ignored output. Final published runs will capture the final implementation and selection artifacts independently.

## Completed milestone evidence

- Trained five real SciFact configurations and a residual pairwise ranker on CPU, with 646/161/300 grouped query splits. Best tower is 128-dimensional, epoch 13. The transformer remained frozen.
- Froze validation-only model/ANN/pool selection and evaluated eight pipelines at K=5/10/20. Learned flat Recall@10 0.6811/NDCG@10 0.6030 regressed against pretrained dense 0.7833/0.6451. TF-IDF plus ranker achieved 0.8057/0.6711 versus TF-IDF 0.7319/0.5924.
- Measured actual text encoding/projection/search/reranking stages and batch sizes 1/16/32. The designated primary inference run is v3 after explicit scope/trace handling. Matching flat/HNSW inference candidate budgets are 50; cached quality profiles expose their distinct candidate counts.
- Ran the complete local suite with 184 passes, zero skips and three dependency warnings. Black, flake8, mypy (48 files), Bandit (zero findings), pip dependency consistency and the unchanged retrieval-v2 regression gate passed. Tiny CI tests include actual training, gradients, artifacts, exact/HNSW, core Retriever compatibility, benchmark math and compressed error-analysis input.
- Froze four completed reports, eight × 300 raw query records, exact source snapshots, grouped split IDs, losses, validation ablations, paired intervals, charts and human/machine error analysis. Source hashes were checked against captured bytes.
- Added the mandatory 20-topic code-connected learning guide, training/reproduction guide, architecture decisions, actual-results report and three resume bullets linked to scripts/datasets/results/commands.
- Remaining limits include frozen backbone/small supervision, one seed/domain, assumed negatives, inference-only checkpoints, actual CUDA execution, learned-model HTTP/container deployment and new remote CI execution. Local feature-branch commits are reviewable. No Phase 2 remote push is authorized by this brief.
