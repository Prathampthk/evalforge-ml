# Changelog

## 0.2.0 — 2026-12-16

- Complete Phase 2 through merge-commit PR #2, preserving development history and all historical benchmark artifacts.
- Add frozen MiniLM features with trainable two-tower projection heads, multi-positive contrastive training, hard/uniform negatives, validation-only checkpoint selection, checked checkpoints and learned flat/HNSW artifact reload.
- Add BM25, a pairwise residual reranker, MAP/coverage, matched evaluation and per-query error analysis. SciFact TF-IDF + ranker reaches Recall@10 0.8057 / NDCG@10 0.6711; the two-tower model regresses versus pretrained dense retrieval.
- Record actual-text, warm in-process CPU P95 of 3.458 ms (learned flat) and 3.504 ms (+ ranker), including encoding. Batch-16 encoding/projection throughput is 2.08× batch-1 on the fixed 32-query workload; these are not HTTP measurements.
- Include reproducible corpus/query/qrel manifests, ranking metrics, lexical/dense/ANN experiments, snapshot-aware retrieval serving, concurrent HTTP benchmarks, traces and deterministic regression gates from the retrieval infrastructure upgrade.
- Resolve dependency security blockers through optional RAGAS isolation, patched security constraints, auditable CPU torch, upgraded container installer tooling and strict fail-closed audits. Current validated profiles report zero findings; historical audit failures remain documented.
- Validate 197 tests in each fresh core/optional environment, offline learned-pipeline smoke tests, both supported CPU images, optional SDK compatibility and multi-worker Docker update/restart integration. All 12 approved-head CI jobs pass.
- Preserve upstream attribution. Learned HTTP serving, GPU training, production capacity and live provider scoring remain unverified. See [release notes](docs/releases/v0.2.0.md) for methodology and limitations.

## 0.1.0 — Initial EvalForge release preparation

- Establish EvalForge identity and maintainer metadata.
- Document inherited RAG capabilities, evaluation limits, and runtime configuration.
- Separate future retrieval, model evaluation, optimization, and production milestones.
- Preserve upstream MIT attribution and existing Python/API interfaces.
- Improve environment and Docker build-context hygiene.
- No major ML features, published benchmark results, or production-readiness claims.
