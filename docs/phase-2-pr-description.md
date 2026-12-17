# Phase 2: reproducible neural retrieval and ranking with audited dependency profiles

EvalForge gains frozen-MiniLM PyTorch two-tower projection heads, a trainable pairwise reranker, BM25, MAP/coverage, validation-only selection, reloadable FAISS indexes, per-query diagnostics and explicitly scoped CPU inference benchmarks. Existing serving contracts and original SciFact evidence remain intact.

The pre-merge review hardened split/corpus/checkpoint/index validation and corrected BM25 timing labels. This follow-up resolves the legacy dependency blocker: RAGAS 0.4.4 and patched LangChain adapters are an explicit optional judge profile; core retrieval/training no longer installs them. Shared security floors, actionable installation errors, a real offline SDK regression and CI audits for core/judge/serving profiles preserve functionality without suppressing advisories.

## Evidence and validation

- Original fresh runtime audit: 13 advisory records across five packages (seven distinct package/advisory pairs). Updated core, optional RAGAS and serving resolutions: **zero**. Complete fresh installed environments also audit clean, including dev tooling and transitive dependencies.
- **197 tests pass** in each of three fresh macOS arm64 environments: core/optional on Python 3.14.2 and optional on Python 3.11.18. Black, flake8, mypy, Bandit, dependency consistency and deterministic retrieval gates pass; offline ML smoke passes 26 cases.
- Fixed-checkpoint rescoring under Python 3.14 and 3.11 reproduces all **168 quality values across 24 pipeline/cutoff rows**, candidate recall and ANN records exactly. Historical artifacts and resume claims are unchanged; no SciFact retraining or test-driven tuning.
- Historical SciFact TF-IDF plus ranker NDCG@10 **0.5924 → 0.6711**, Recall@10 **73.19% → 80.57%**. The trained tower still underperforms pretrained dense retrieval; no dense-quality improvement claim. Historical CPU timing claims retain their original scope and were not remeasured by this patch.
- Actual pinned-model re-encoding of 32 queries differs from cached features by at most **1.42e-7**, with identical learned HNSW top-10 rankings for all 32.

## Compatibility and limitations

Judge scoring/notebook users must install `requirements-ragas.txt`; current optional adapters require Python 3.11+. CLI flags, core API endpoints and retrieval benchmark commands remain. RAGAS 0.4's retained judge API is tested but deprecated upstream; migrate it before a future major upgrade. Live provider scoring, judge accuracy, real GPU training and learned-checkpoint HTTP deployment remain unverified.

Both supported CPU images pass actual HTTP, health, ingestion/retrieval and graceful shutdown checks; multi-worker snapshot updates/restart pass. Complete inventories of 75/89/136 packages in retrieval/legacy/optional containers audit clean with no skips, and optional SDK tests pass eight cases. Container validation additionally fixed unsupported CUDA dependencies and stale installer tooling; CPU torch is pinned to the validated release and strict OSV coverage handles CPU labels. All **12 configured CI jobs passed** on the validated code commit, including both 197-test suites and actual Docker integration. The summary-reporting quoting failure was fixed with a tested data-only writer. **GO for personal review**; no merge or release is authorized before maintainer approval. See the PR Checks tab for its final documentation head. See [final validation](phase-2-final-validation.md) and [security review](phase-2-security-review.md).

## Reproduce

From a fresh Python 3.11+ virtual environment, run from the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip_audit --strict --local -s osv
python -m pip check
OMP_NUM_THREADS=1 python -m pytest tests/
python -m pip install -r requirements-ragas.txt
python -m pip_audit --strict --local -s osv
EVALFORGE_REQUIRE_RAGAS=1 RAGAS_DO_NOT_TRACK=true OMP_NUM_THREADS=1 python -m pytest tests/
```

On macOS, configure the single compatible OpenMP runtime as documented in the training/security guides before model/FAISS operations. Full experiment reproduction remains in [model-training.md](model-training.md); raw security/check outputs and interpreter-specific version snapshots are linked from [phase-2-security-review.md](phase-2-security-review.md).
