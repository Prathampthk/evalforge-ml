# Changelog

## Unreleased

- Validate actual legacy/retrieval CPU containers and optional judge profile. Pin auditable CPU torch, remove incompatible CUDA dependencies, upgrade vulnerable image/CI installer tooling and make audits strict with CPU-label coverage. Preserve model/results evidence; see `docs/phase-2-final-validation.md`.

- Remediate the Phase 2 security blocker with RAGAS 0.4.4/current patched adapters in an explicit optional profile, shared security floors and fresh core/optional audits. Preserve CLI behavior and historical benchmarks; add actionable optional-install errors and real offline SDK compatibility coverage. See `docs/phase-2-security-review.md` for resolved versions, tests and outstanding Docker/PR checks.

- Add supervised PyTorch query/document projection heads, multi-positive contrastive training, negative sampling, AdamW, early stopping and checked inference checkpoints over frozen pinned features.
- Add BM25, pairwise residual reranking, MAP/coverage, validation-only selection, reloadable learned flat/HNSW indexes, a reproducible neural CLI and paired-query error analysis.
- Record real SciFact training/quality/CPU stage-and-batch results, including the trained-tower regression and reranking improvement, with exact source snapshots and a technical learning guide.
- Record 184 initial local tests and the original deterministic retrieval gate. The subsequent pre-merge review passes 195 tests, adds explicit offline learned-pipeline CI coverage, hardens artifact/data validation and corrects BM25 timing labels.
- Replace the crashing Safety scan with fail-closed pip-audit. Dependency remediation remains a merge blocker; see `docs/phase-2-review.md`. Review fixes are local and have not been pushed.

- Bound LangChain integrations to the RAGAS 0.2-compatible family after a fresh Linux CI install exposed dependency drift; validate caches before imports and smoke-test actual judge integrations.

- Add strict versioned BEIR-compatible corpus/query/qrel manifests and bounded checksum-verified SciFact preparation.
- Implement graded Recall/Precision/MRR/NDCG/Hit Rate with documented semantics and independent reference checks.
- Add JSON/YAML experiments for sparse TF-IDF and pinned MiniLM exact/HNSW/IVF/MMR retrieval, real corpus subsets, index artifacts and performance measurements.
- Add paired query bootstrap intervals, frozen code snapshots, privacy-safe correlated traces, versioned CI quality gates, and separate public-benchmark workflow.
- Run API contract tests without external credentials; preserve RAGAS while adding prompt/token/cost provenance and cache integrity checks.

- Add a reproducible, corpus-backed TF-IDF/FAISS retrieval benchmark comparing similarity search and MMR.
- Report Recall@K, MRR@K, NDCG@K, warm-query latency, per-query rankings, and input/environment provenance.
- Add ranking-math, judgment-validation, and end-to-end benchmark tests; record initial sample results and limitations.

## 0.1.0 — Initial EvalForge release preparation

- Establish EvalForge identity and maintainer metadata.
- Document inherited RAG capabilities, evaluation limits, and runtime configuration.
- Separate future retrieval, model evaluation, optimization, and production milestones.
- Preserve upstream MIT attribution and existing Python/API interfaces.
- Improve environment and Docker build-context hygiene.
- No major ML features, published benchmark results, or production-readiness claims.
