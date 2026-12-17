# Phase 2 pre-merge engineering review

Review date: December 15, 2026 (America/Chicago). Reviewed `phase-2-neural-ranking` at `c108867` against local `main` at `e707e9442aac20f5f279853fa7106ffebd720947`. The review fixes are committed locally as `80d3793`; this document and its audit evidence accompany a separate documentation commit. No merge, push, history rewrite, model tuning or new held-out quality experiment was performed during this review.

> Follow-up, December 16: [dependency remediation and fresh-environment validation](phase-2-security-review.md) supersede this historical dependency blocker. Original findings and evidence below are preserved.

## Merge recommendation at this review: NO-GO

The retrieval implementation and published arithmetic are credible within their stated limits. The learned tower's negative result is reported honestly. However, the dependency vulnerability gate fails on the declared runtime requirements. A successful test suite or `pip check` does not override that failure. Resolve or explicitly disposition the dependency advisories with affected-path evidence and verify the resulting Python 3.11 PR checks before merging. This review does not approve an advisory suppression or a broad, untested dependency upgrade.

The existing Docker gate could not be rerun because the local Docker daemon is unavailable. Learned-model HTTP/container deployment and real GPU execution remain unverified. These are separate from the validated CPU experiment/CLI scope; the README now makes the distinction explicit.

## Findings by severity

Severity reflects this repository's merge risk, not an independently assigned CVSS score. No critical implementation defect was confirmed.

| ID | Severity | Finding | Resolution/status |
|---|---|---|---|
| R1 | High | Dependency audit fails; the existing Safety command crashes before scanning | **Open merge blocker.** Replaced the broken gate with fail-closed `pip-audit`; both installed-environment and freshly resolved runtime scans fail. No findings suppressed. |
| R2 | Medium | Lexical evaluation reloads a valid manifest without comparing its identity to the dataset behind cached dense features; a replaced manifest could make baselines incomparable | Fixed: require exact development dataset identity before loading corpus text; targeted mismatch test. |
| R3 | Medium | Feature loading checks split ID intersections but accepts repeated IDs inside a split, cross-split normalized text matches, and invalid relevance grades | Fixed: reject these cases, require complete nonempty query texts, and test duplicate entries, text leakage and invalid grades. Existing measured artifacts pass the stronger checks. |
| R4 | Medium | FAISS reload checks dimensions/count only; a same-shaped L2 or different index family could silently violate the declared retrieval contract | Fixed: require the declared index family, inner-product metric and trained state; negative tests for wrong metric/family. Caller hash verification remains required. |
| R5 | Medium | Blanket warm-quality timing labels incorrectly exclude encoding for BM25, whose timed call includes query vectorization | Fixed for future reports, comparison text and chart labels. Frozen bytes retained with the explicit erratum below. No measured number changed. |
| R6 | Low | Encoder initialization resets torch to one thread after benchmark context configured a different thread count | Fixed: restore configured seed/thread settings after encoder initialization; integration test simulates the reset and requests two threads. Published measurements used one thread and are unaffected. |
| R7 | Low | Checksum-valid checkpoints could contain nonfinite weights; contrastive loss accepts nonfinite temperature | Fixed: fail fast for nonfinite parameters and temperature; checksum-valid NaN checkpoint and NaN/infinite-temperature tests. |
| R8 | Low | Learned smoke coverage is implicit in the full suite; dev dependencies rely on transitive torch installation | Added explicit offline learned-retrieval CI smoke job and explicit training dependencies for development. Existing synthetic fixtures require no transformer download or expensive training. |
| R9 | Low | README preparation commands, current test count, BM25 roadmap entry and remote-CI status were stale or easy to misread; dataset docs denied all text redistribution despite query excerpts | Clarified purpose, learned data flow, setup commands, CLI versus HTTP scope, limitations and review status; acknowledged attributed excerpts. Frozen historical evidence remains unchanged. |

## ML evaluation methodology

### Dataset identities, duplicates and labels

- Independently checked the original corpus, queries and train/test qrels against all hashes in the frozen feature manifest. The full corpus contains **5,183** unique IDs, with no duplicate normalized title-plus-abstract text.
- The prepared cache contains 1,109 query rows, including excluded development queries. Active splits contain **646 training / 161 validation / 300 test** query IDs. The two excluded development IDs are `1291` and `871`, whose normalized text matches test queries.
- Training has **644 unique normalized texts among 646 IDs**: two extra duplicate-text rows remain together in training. Validation and test have 161 and 300 unique normalized texts respectively. This is a small within-training weighting issue, not cross-split leakage. The grouped split intentionally preserves original query IDs. It does not remove paraphrases, related topics or shared source documents.
- No split ID or case/whitespace-normalized text crosses train/validation/test boundaries. Document IDs are shared by design: this is held-out-query evaluation over one corpus, not unseen-document or unseen-topic generalization.
- Original test labels contain **339 positive judgments across 300 queries**. Independent recalculation uses original qrels, never inferred labels. Cached feature labels and texts also match the original dataset in the local audit. All known positives are protected in negative sampling and in-batch masks; unjudged positives can still become false negatives.
- Dataset file integrity establishes faithful use of published judgments, not that every scientific judgment is correct or exhaustive. Supporting/refuting a claim and generating a correct answer are outside these retrieval metrics.

### Selection and held-out discipline

Code inspection confirms that optimizer batches and negative mining use training queries, while validation controls early stopping and model selection. Mining also computes separate validation candidates for validation loss/quality, without applying their gradients. A new test rejects held-out query-feature/positive access through the training helpers for both towers and ranker. Test data exists in the cache and can be read by the process; there is no access-control claim.

All five tower configurations are recorded. The selected `dim128` checkpoint is the highest validation-NDCG configuration; its selected epoch 13 is the earliest epoch with the best score. The ranker includes a cosine-equivalent epoch-zero baseline and selects epoch 2 using validation dense-candidate NDCG. Candidate pool and ANN settings are selected on validation. Training, validation and selection report hashes match the published pre-test selection record; the local checkpoint/feature identities also pass current loaders.

The source/history audit found no test-score-driven selection path or configuration change between the frozen validation and test runs. That is evidence of the implemented protocol, not proof of the authors' unrecorded choices. Test scores were already public during Phase 1; pretraining contamination, prior benchmark familiarity and semantic near-duplicate independence cannot be certified. This review recomputed saved results and ran synthetic tests; it did not tune or select anything using held-out scores.

### Baselines, metrics and fairness

All eight profiles score the same test IDs, full corpus and original qrels at K=5/10/20. TF-IDF vocabulary/IDF and BM25 corpus statistics fit documents only. Pretrained dense and trainable heads use the same pinned, normalized 384-dimensional MiniLM features. The ranker uses original frozen features for candidate scoring, including when learned towers supply candidates; it is a separate model, not a transformer cross-encoder.

The independent stdlib verifier imports no EvalForge metric implementation. It recalculated **7,200 query/cutoff rows** from 2,400 saved pipeline/query records: Recall, fixed-K Precision, reciprocal rank, graded NDCG, hit rate, AP and result coverage all match. AP divides by the total judged-positive count; MAP is its macro average. This is an explicitly versioned convention, which can differ from tools dividing truncated AP by `min(K, positives)`. Missing results occupy precision denominator K; duplicate returned IDs are rejected. Candidate recall is a retrieval ceiling, while nonempty result coverage is not relevant-result hit rate. Original ranking-v2 semantics and baseline files are untouched.

The 24 rows mean **eight pipelines × three cutoffs**, not 24 trained models. Most candidate profiles request 50 documents; standalone BM25 and learned HNSW quality profiles request 20. First-stage quality metrics use identical final K, but their timed workloads differ. Reranking can find a relevant result at rank 10 from candidates originally below rank 10; it therefore must be understood as a 50-candidate two-stage system. The matched-budget actual-text flat/HNSW benchmarks request 50 each. No universal flat/HNSW latency speedup follows from the unmatched warm-quality table.

Paired query bootstrap intervals are exploratory, unadjusted and assume a query resampling unit despite correlated claims. The saved TF-IDF-reranker NDCG difference is +0.0786064 with 95% interval [0.0423069, 0.1173954]. Against BM25 it is +0.0108533 with interval [-0.0193927, 0.0425142]; superiority over BM25 is not established. The highest test point score is descriptive, not a new model-selection criterion.

## Two-tower implementation review

| Area | Finding |
|---|---|
| Frozen backbone | Text features come from pinned MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, normalized float32, max sequence length 256. Training consumes NumPy features; the transformer is outside the optimizer/gradient graph. Encoding has no per-query result cache. Model/tokenizer assets are locally cached. |
| Projection heads | Independent query/document MLPs initialize to equal values in distinct tensors, then both learn. Selected architecture is 384→128→128 with GELU and output L2 normalization, **131,584** trainable parameters. |
| Objective | Stable log-sum-exp denominator minus log-sum-exp known-positive numerator, averaged over queries. Candidate IDs are deduplicated. A positive mask includes every known relevant candidate, including another query's sampled document. This objective rewards positive probability mass; it does not require equal score for every positive. |
| Negatives | One sampled known positive per query; half the explicit budget (rounded down) from fixed MiniLM top-100 nonpositives, remainder uniform, plus in-batch candidates. Sampling is without replacement for each explicit set and excludes all known current-query positives. Unknown relevance remains unresolved. |
| Gradients | AdamW, zero-grad/backward/clip/step order is correct; both towers receive finite nonzero contrastive gradients in tests. Feature extraction is not fine-tuned. Ranker uses softplus pairwise loss and zero-initialized output residual over cosine. |
| Validation/early stop | Validation is gradient-disabled; tower selection uses full-corpus NDCG@10 with earliest ties and configured patience. Ranker uses fixed patience five. Loss magnitudes change with candidate/batch budgets and are not directly comparable across sweep settings. |
| Checkpoints | Checksums, metadata/feature identity, strict state-dict shape loading, `weights_only=True`, model kind and finite weights are checked. These are trusted local artifacts, not signed authenticated downloads. Temporary checkpoint replacement plus separate sidecar can fail closed after a crash; optimizer/RNG resume state is absent. |
| Integration | Learned embedding export, FAISS build/reload, standalone text query and existing Retriever/VectorStore composition are implemented. HTTP snapshot publication for learned models is not implemented. Existing serving contracts are preserved. |

### Regression investigation: observations versus hypotheses

**Verified observations:** pretrained dense Recall@10 **0.7833333** versus trained exact **0.6811111** (a 10.22 percentage-point drop), and NDCG@10 **0.6450817 → 0.6030315**. Both use exact search over all documents, so ANN approximation cannot explain this regression. Selected HNSW has identical aggregate learned-space K=10 relevance metrics despite 11 queries missing an exact neighbor. The selected tower's train loss is **0.1350406** versus validation sampled loss **1.3167666** at epoch 13. At epoch 18, train loss decreases to **0.1052928** while validation NDCG declines from **0.6476992** to **0.6393996**, and early stopping retains epoch 13. There are 94 learned-flat no-relevant-top-10 queries versus 62 pretrained-dense; learned exact improves NDCG on 81 queries and degrades 95 relative to pretrained dense, with the rest tied.

**Plausible hypotheses, not established causes:** small-supervision overfitting, loss of pretrained geometry through independently trained bottlenecks, incomplete-negative labels, truncation and mismatch between the sampled contrastive objective and full-corpus retrieval. The train/validation loss gap alone does not prove overfitting: the sampled tasks and query sets differ. The five-configuration, single-seed sweep provides no causal ablation or robust optimum. Finite gradients and deterministic synthetic training rule out some implementation mistakes, not all statistical or modeling failures.

Future experiments should be designed on development data only: shared/residual heads, stronger regularization, reviewed negatives, multiple seeds or more supervision. Reusing this public test set for iterative tuning would invalidate the current held-out interpretation. No such experiments were performed in this review.

## Benchmark audit

The independent verifier recalculated means, linear-interpolated P50/P95/P99, inverse-duration rates, batch rates and stage-sum arithmetic from raw trials. All match. It also verifies all **25** frozen bundle file hashes and each measured source snapshot against recorded source hashes. Source snapshots are the code actually measured, which can precede later analysis/tracing/review fixes.

| Measurement | Included | Excluded / interpretation |
|---|---|---|
| Warm quality-run TF-IDF/dense | Candidate search, optional ranker feature gathering/scoring/sorting, instrumentation overhead | Precomputed query features/projections, corpus fit/build, text encoding, HTTP, startup. Timings reused at all three K cutoffs. Configured warm-up plus a ranking reference call precede timing. |
| Warm quality-run BM25 | **CountVectorizer query transformation and BM25 scoring** | Transformer encoding, HTTP, startup. **Erratum:** frozen report/table blanket wording says pre-encoded/excludes text encoding; that wording is inaccurate for BM25. Original numbers/bytes are preserved and future labels corrected. |
| Actual text inference | Fresh MiniLM encoding, query projection, FAISS lookup, optional ranker and result ordering | In-process, serial, resident document features/index; no HTTP/network, queueing, startup, corpus encoding or indexing. Returned IDs are computed but response serialization is not timed. |
| Batch throughput | All 32 texts encoded plus query projection, including batching loop/concatenation | No index lookup, reranking or HTTP. Three whole-workload repetitions per batch size; workload latency quantiles are not per-query request quantiles. |
| Memory/size | Before/after process RSS, checkpoint bytes, index serialization and vector payload | RSS snapshots are not peak or isolated component memory. Learned checkpoint size excludes the frozen backbone. |

Actual-text workload: first 32 sorted test IDs, one untimed full pass, three timed passes, **96 observations per profile**. No text-result caching skips encoding. Repeated assets, allocator and OS caches are warm. Repeated query observations are correlated. Serial timed-call rate is `1000 / mean(total_ms)`, not concurrent server capacity. Stage timers partition each call; stage quantiles cannot be added.

Designated v3 CPU result: learned flat P50/P95/P99 **2.8219/3.4585/3.5770 ms**, approximately 348.9 inverse-duration calls/s; learned flat plus ranker P95 **3.5036 ms**. Batch 1 rate **362.7035** versus batch 16 **756.0975** encoded queries/s gives **2.0846159913×**, correctly rounded to **2.08×**. These are different scopes and should not be combined into an HTTP speedup claim.

Measured environment: macOS 27.2.1 arm64, Python 3.14.2, CPU, 10 logical CPUs, 16 GiB RAM, one configured torch/FAISS thread. Packages and native runtime paths are in the frozen environment/inference artifacts. CPU model name, power/thermal state, dedicated-core isolation and background-load control are not recorded. The project recommends Python 3.11 for Docker/CI; this local review does not establish an equivalent fresh Python 3.11 environment. No latency rerun was selected to improve a headline. Earlier exploratory timings remain documented; no production capacity/SLA or GPU speedup is supported.

## Independent verification of every resume-evidence number

The original [resume evidence](benchmarks/phase2-v1/resume-evidence.md) remains byte-identical. [Independent verification output](benchmarks/phase2-review/evidence-verification.json) and its [stdlib script](benchmarks/phase2-review/verify_evidence.py) provide an arithmetic audit against original data, not a new training claim.

| Claim | Independently checked evidence | Result |
|---|---|---|
| 24 configuration/cutoff comparisons | Eight saved pipeline names, K=5/10/20, 300 paired records each | PASS; not 24 training runs |
| 5,183 documents / 300 held-out queries | Original checksum-matched corpus and qrels; split IDs and raw rankings | PASS |
| NDCG@10 0.5924 → 0.6711 | Independent graded DCG/IDCG and macro averages: 0.5924462952 → 0.6710526863 | PASS |
| Recall@10 73.19% → 80.57% | Independent positive counts and macro recall: 0.7318888889 → 0.8056666667 | PASS |
| 50 TF-IDF candidates | All 300 saved `tfidf+ranker` candidate sets have size 50 | PASS; validation pool selected on dense candidates, then applied unchanged |
| 2.08× / batch 16 / 32-query CPU workload | Three raw duration trials per setting; rates above; same query IDs and output-equivalence check in benchmark code | PASS within this short encoding/projection scope |
| 184 local tests | Frozen original pytest output and verification record; independently reran the starting branch at 184 before fixes | PASS historical claim; review adds 11 cases for **195** total |

## Engineering checks and CI

| Check | Local review result |
|---|---|
| Full pytest suite | **195 passed, zero skips, three deprecation warnings**, 9.18 s |
| Explicit learned smoke | **26 passed**, 3.15 s, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`; synthetic features and tiny training only |
| Black | PASS, 81 Python files; existing notebook skipped because Jupyter formatter extras are absent |
| flake8 | PASS |
| mypy | PASS, 48 source files |
| Bandit, repository scan using pyproject configuration | PASS, zero findings/errors; configured test exclusions and B101 skip retained |
| `pip check` | PASS, no broken installed requirements; this is not a vulnerability scan |
| Versioned deterministic retrieval gate | PASS; original ranking-v2 baseline untouched |
| Offline evaluation quality gate | PASS; three annotation-based fixtures, **not** measured model/RAGAS quality |
| Installed dependency audit | **FAIL**, 63 advisory records, 52 distinct package/advisory pairs, seven packages |
| Fresh `requirements.txt` resolution audit | **FAIL**, 13 advisory records, seven distinct package/advisory pairs, five packages |
| Docker integration | NOT RUN; client exists, daemon connection fails |
| Python 3.11 GitHub CI | UNVERIFIED for Phase 2/review fixes; no remote mutation in this review |
| Diff hygiene / historical evidence | `git diff --check` PASS; original SciFact evidence, original Phase 2 evidence and ranking-v2 baseline unchanged |

Raw [pytest](benchmarks/phase2-review/pytest.txt), [offline smoke](benchmarks/phase2-review/smoke.txt), [check summary](benchmarks/phase2-review/checks.json), and dependency JSON reports are retained. The checked-in CI smoke runs the existing training/pipeline tests with offline flags and publishes JUnit; it validates mechanics, not real MiniLM quality, GPU or HTTP behavior. CI uses Python 3.11, and now explicitly installs training dependencies instead of relying on transitive torch. Workflow YAML was parsed locally, but no remote job is claimed.

### Dependency blocker details

[Fresh declared-runtime audit](benchmarks/phase2-review/dependencies-requirements.json) flags `ragas 0.2.15`, `langchain 0.3.30`, `langchain-core 0.3.86`, `langchain-openai 0.2.14`, and `langchain-text-splitters 0.3.11`. IDs include PYSEC-2026-3046/3047, 2192/2193/2562, 76 and 77. Some database records duplicate IDs; **13 is a record count, not 13 distinct vulnerabilities**. The [installed-environment audit](benchmarks/phase2-review/dependencies-installed.json) additionally flags local `filelock 3.32.7` and `pip 25.3`. Tool: pip-audit 2.10.1, PyPI vulnerability service, exit code 1, no skipped packages. Some advisories have no advertised fix version; scanner output needs triage rather than blind upgrading.

These runtime constraints are inherited unchanged from `main`; Phase 2's new training requirements include that existing stack. Impact/exploitability of individual paths was not established. Installed-package findings also include tools and optional adapters, not just learned inference. Nonetheless, a freshly resolved declared installation fails the advertised gate, so it cannot be called clean. The prior Safety CLI fails with an Authlib/httpx2 timeout-type error before any advisory assessment; replacing it fixes observability of the problem, not the dependencies.

Remediation should isolate or upgrade the optional legacy RAGAS/LangChain stack with compatibility/import tests, update supported dependency constraints and verify the resulting serving/training environments. Major-version migration and advisory disposition deserve a separately reviewed change. Do not silently add allowlists, disable the gate or rewrite the frozen environment record. The replacement CI command audits runtime requirements; installed dev tooling is checked separately here.

## Repository hygiene and reproducibility

- Inspected tracked files, including decompressed source/report archives, for common OpenAI/GitHub/AWS key formats and private-key markers: no matches. This is a bounded pattern audit, not a guarantee that all secret types or Git history are clean.
- No model weights, `.npy` vectors, FAISS binaries, full downloaded datasets or environments are tracked. `.env`, `artifacts/`, `data/`, `.venv*` and experiment report directories are ignored. `.env.example` intentionally remains tracked.
- Original Phase 2 evidence is **2,074,878 bytes**. The largest tracked file is the pre-existing serving request archive, **5,121,903 bytes**; the largest Phase 2 file is the **630,232-byte** compressed rankings. Generated evidence/source snapshots are intentional provenance, not runtime assets. New review evidence is separate; historical hashes remain intact.
- The MiniLM revision and measured feature/model hashes are pinned. Runtime requirements use ranges; the environment freeze is a historical macOS record, not a cross-platform hash-locked installation. Repeating an installation later can change transitive dependencies. Exact GPU/Linux/CI numeric reproduction is not promised.
- Seeded splits, grouped text, local checksums, deterministic CPU training, protected output paths and validation-selection hashes improve repeatability. Validation timing tie-breaking is host-sensitive. Regeneration requires the ignored original dataset/model download and fresh, coordinated output/config paths. Moving a run requires preserving or carefully relocating its absolute validation-report reference; published artifacts are analysis evidence rather than a portable deployment package.
- MIT code license, original Satyam Shivam copyright and upstream attribution remain unchanged. Dataset manifest/docs preserve SciFact/BEIR origins and differentiated claims/abstract/distribution terms. Limited query excerpts in error reports carry attribution; no full corpus/weights are redistributed. Third-party terms remain separate from the code license; this is a notice audit, not a legal determination.

## Reproduction of review checks

Run from the repository root using the isolated environment with training and development requirements installed. On this measured macOS host:

```bash
export DYLD_LIBRARY_PATH="$PWD/.venv-phase2/lib/python3.14/site-packages/torch/lib"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
.venv-phase2/bin/python -m pytest tests/ -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-phase2/bin/python -m pytest tests/test_neural_training.py tests/test_neural_pipeline.py -q
.venv-phase2/bin/python -m black --check .
.venv-phase2/bin/python -m flake8 .
.venv-phase2/bin/python -m mypy
.venv-phase2/bin/python -m bandit -r . -c pyproject.toml
.venv-phase2/bin/python -m pip check
.venv-phase2/bin/python -m pip_audit --local --format json --output /tmp/dependencies-installed.json
.venv-phase2/bin/python -m pip_audit -r requirements.txt --format json --output /tmp/dependencies-runtime.json
.venv-phase2/bin/python docs/benchmarks/phase2-review/verify_evidence.py --dataset data/scifact --output /tmp/phase2-evidence-check.json
# Choose a fresh output path for this immutable experiment:
.venv-phase2/bin/python -m evaluation.experiment --config configs/experiments/regression.json --output /tmp/phase2-review-regression-new
.venv-phase2/bin/python -m evaluation.retrieval_gate --report /tmp/phase2-review-regression-new/report.json --baseline evaluation/baselines/regression-v1.json
.venv-phase2/bin/python -m evaluation.run_eval --dataset evaluation/datasets/phase2_eval.jsonl --output /tmp/phase2-review-fixture.json
.venv-phase2/bin/python -m evaluation.quality_gates --report /tmp/phase2-review-fixture.json
```

Use the documented platform-specific environment setup rather than copying this macOS library path onto Linux. Vulnerability results are time-sensitive and resolution/platform-dependent; rerun the audit instead of treating these files as permanent certification. For a new full ML run, use [model-training.md](model-training.md); no held-out tuning is needed for the engineering smoke.

## Remaining limitations and merge exit criteria

Still unverified: actual CUDA training, learned-checkpoint HTTP/snapshot/container publication, concurrent learned inference, long-duration/peak-memory behavior, multi-domain/multi-seed learned-model generalization, exact interrupted-training resume, fresh Python 3.11 installation and Phase 2 remote checks. Legacy Docker behavior retains previous evidence but was not revalidated here. Live credentialed RAGAS/LLM judgments and notebook execution were not run.

The tower regression is not concealed and does not itself invalidate an experimental platform. It precludes a claim that training improved dense retrieval. Before merging, remediate/disposition the failing dependency advisories with explicit affected-path evidence, keep the fail-closed gate, and obtain successful Python 3.11 PR validation including the new smoke and existing Docker job. Until then: **NO-GO**. Nothing has been merged or pushed by this review.
