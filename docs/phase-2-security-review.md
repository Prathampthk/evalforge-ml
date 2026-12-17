# Phase 2 dependency security remediation and release readiness

Date: December 16, 2026, America/Chicago. Starting point: `phase-2-neural-ranking`, `c324c79` (review fixes `80d3793`). This work does not merge, push, rewrite history, retrain the SciFact models or replace historical evidence.

> Final validation follow-up: [both supported containers and the optional profile now pass](phase-2-final-validation.md), including strict complete-inventory audits. Earlier Docker-unavailable statements below record the security review at that time; all 12 configured remote CI jobs subsequently passed on the validated code commit. The final report and PR live checks carry current release status.

## Decision and scope

**CONDITIONAL GO:** the identified dependency blocker is resolved in fresh macOS core and optional-judge environments, with no ignored advisories. Final release still requires the existing Docker integration and remote PR checks. Docker is installed but its daemon is stopped; no container build or container success is claimed. The environment evidence and exact commands below define what was validated.

This assessment supersedes the dependency blocker in the historical [pre-merge review](phase-2-review.md). Its original audit files and NO-GO decision are retained as an accurate record of that earlier state. Zero known advisories means none were reported by the selected database for these resolved versions at this time; it is not a guarantee of vulnerability-free software.

## Investigation and authoritative sources

The earlier fresh runtime audit reported **13 advisory records across five packages**, representing **seven distinct package/advisory-ID pairs**. Some PYSEC/GHSA database entries repeat the same identifier; these counts do not mean 13 independent vulnerabilities. The earlier installed development environment also reported local filelock and pip findings: 63 records, 52 distinct package/advisory-ID pairs, seven affected packages. Both original JSON reports remain in `benchmarks/phase2-review/`.

The [machine-readable advisory snapshot](benchmarks/phase2-security-v1/advisories.json) records OSV/PyPA affected ranges, aliases, CVSS vectors, modification dates and upstream references. Severity below uses the published OSV CVSS-v3 vectors' qualitative bands; upstream CVSS-v4 scores can differ. These are package-advisory severities, not independent exploitability scores for EvalForge.

| Advisory / official record | Original package/version | Affected range in the advisory | Severity | Fixed version / remediation |
|---|---|---|---|---|
| [PYSEC-2026-3046](https://osv.dev/vulnerability/PYSEC-2026-3046), CVE-2026-6587 | ragas 0.2.15 | ≥0.2.3 through 0.4.3 | Medium under CVSS v3; Low under v4 | OSV uses `last_affected: 0.4.3`, not a fixed-version event. Supplier [0.4.4 release](https://github.com/vibrantlabsai/ragas/releases/tag/v0.4.4) explicitly fixes both multimodal APIs. Upgrade to 0.4.4; verified outside the affected range and clean in both fresh installed-environment audits. |
| [PYSEC-2026-3047](https://osv.dev/vulnerability/PYSEC-2026-3047), CVE-2025-45691 | ragas 0.2.15 | ≥0.2.3, <0.3.0rc1 | High | Advisory fixes at 0.3.0rc1; use stable 0.4.4. Description mentions up to 0.2.14, but the machine-readable affected range includes 0.2.15; no suppression based on that discrepancy. |
| [PYSEC-2026-2192](https://osv.dev/vulnerability/PYSEC-2026-2192), [GHSA-gr75-jv2w-4656](https://github.com/langchain-ai/langchain/security/advisories/GHSA-gr75-jv2w-4656) | langchain 0.3.30 | <1.3.9 | Medium | Require ≥1.3.9; optional environment resolves 1.7.0. |
| [PYSEC-2026-2193](https://osv.dev/vulnerability/PYSEC-2026-2193), [GHSA-qh6h-p6c9-ff54](https://github.com/langchain-ai/langchain/security/advisories/GHSA-qh6h-p6c9-ff54) | langchain-core 0.3.86 | <1.2.22 | High | Require ≥1.2.22; resolves 1.9.5. |
| [PYSEC-2026-2562](https://osv.dev/vulnerability/PYSEC-2026-2562), [GHSA-2g6r-c272-w58r](https://github.com/langchain-ai/langchain/security/advisories/GHSA-2g6r-c272-w58r) | langchain-core 0.3.86 in the audit | <1.2.11 | Low | The record describes image token counting in ChatOpenAI while attributing the affected package to core. Retain both core and OpenAI security floors rather than assuming one package fixes both records. |
| [PYSEC-2026-76](https://osv.dev/vulnerability/PYSEC-2026-76), [GHSA-r7w7-9xr2-qq2r](https://github.com/langchain-ai/langchain/security/advisories/GHSA-r7w7-9xr2-qq2r) | langchain-openai 0.2.14 | <1.1.14 | Low | Require ≥1.1.14; resolves 1.8.10. |
| [PYSEC-2026-77](https://osv.dev/vulnerability/PYSEC-2026-77), [GHSA-fv5p-p927-qmxr](https://github.com/langchain-ai/langchain/security/advisories/GHSA-fv5p-p927-qmxr) | langchain-text-splitters 0.3.11 | <1.1.2 | Medium | Require ≥1.1.2 when present; resolves 1.2.0. |

### Dependency relationships and exposure

| Dependency | Original relationship | Component requiring it | Affected functionality and observed EvalForge use |
|---|---|---|---|
| RAGAS | Direct in core requirements | `evaluation.run_ragas` judge scoring only | Advisories concern multimodal image-context file/URL loading. EvalForge selects four **text** metrics and does not select the vulnerable multimodal metrics. No confirmed exploit through current routes was identified; an expanded or caller-modified judge configuration would increase potential exposure. Upgrade instead of relying on nonuse. |
| langchain | Direct in core, also required by RAGAS | Judge SDK's parent dependency | Filesystem agents/search middleware and configuration loaders are affected. The application does not invoke those components or load user-supplied LangChain prompt configurations. Transitive availability remains a potential risk, not confirmed application exposure. |
| langchain-core | Direct in core and transitive through judge adapters | RAGAS/ChatOpenAI/HuggingFace adapters | Unsafe prompt deserialization and the image-token-counting record. EvalForge builds code-defined text prompts/metrics, not externally deserialized prompt configs. Image token counting is not called by project code; internal SDK behavior is not treated as an absolute nonreachability guarantee. |
| langchain-openai | Direct in core and optional adapter manifest | `_build_judge` via `ChatOpenAI` | The adapter is used for text judge requests. Image token counting/DNS rebinding are the affected path. EvalForge does not supply image message parts, but an unsafe version should not remain installed on that basis. |
| langchain-text-splitters | Transitive through legacy LangChain | Optional parent SDK; not EvalForge chunking | `HTMLHeaderTextSplitter.split_text_from_url` redirect handling is affected. EvalForge uses its own chunking module; it does not invoke this URL splitter. Require the patched transitive version anyway. |
| filelock | Transitive through ML/model-cache dependencies | Hugging Face/torch ecosystem | Earlier local version 3.32.7 had 40 advisory records involving native/soft/shared lock behavior. A model cache can use file locking, so this is not dismissed as unrelated. Security floor 4.3; fresh environments resolve 4.6.1, pass audits and run actual pinned-model loading. Shared hostile cache-directory exposure was not penetration-tested. |
| pip | Bootstrap tooling in the earlier environment | Package installation | Earlier version 25.3 had ten records covering package extraction/install paths and related installer issues. Fresh environments bootstrap upgraded pip 26.3.1 before installing the project. This tooling change does not alter a model or dataset. |

RAGAS/LangChain are absent from the fresh core installation. Imports in core API/retrieval/training code do not require them. Judge provenance can report an absent optional package as `null`; actual scoring requires the integrations first. No scientific-label, judge-accuracy or external exploit claim follows from this static call-path review.

## Remediation choices and alternatives

1. **Upgrade the vulnerable parent and compatible adapters.** Keeping RAGAS 0.2 and its old LangChain family cannot satisfy the listed patched floors. RAGAS 0.4.4 fixes the reported multimodal issue and the VertexAI import problem that originally motivated the old bounds. Its retained evaluation API works with current LangChain adapters in the tested environment.
2. **Remove unused core dependencies.** RAGAS and LangChain support judge scoring, not the inherited OpenAI-client RAG pipeline, snapshot service, TF-IDF/FAISS experiments or neural training. Move the upgraded judge stack into the existing `requirements-ragas.txt`. This is isolation of an optional CLI stage, not removal of evaluation functionality. Both profiles receive fresh installation, tests and security audits.
3. **Keep explicit security constraints.** `constraints/security.txt` constrains optional packages without installing them into core. It declares patched floors for the identified families, plus filelock. No advisory ignore list, arbitrary downgrade or disabled check was introduced.
4. **Preserve supported APIs and behavior.** Existing prepare/train/validate/evaluate/benchmark and RAGAS pipeline-only/resume commands remain. Missing judge packages produce a short installation instruction and exit 2 before CLI provider work. Invalid cache columns still fail before optional imports. Full judge scoring remains provider-credentialed. Current RAGAS wrappers/metric imports emit deprecations but still work in 0.4.4; the optional dependency is pinned below 0.5. A broader collections/factory migration is deferred to avoid changing metric/report semantics in a security patch. See the [official wrapper](https://docs.ragas.io/en/stable/references/llms/) and [embedding](https://docs.ragas.io/en/stable/references/embeddings/) APIs.

The obsolete test-only import of `langchain_community.chat_models.vertexai.ChatVertexAI` was removed: EvalForge does not use it, and patched RAGAS no longer requires it at import time. Tests still require all actual OpenAI/Hugging Face and four metric integrations. Dependency isolation does not justify leaving the optional stack vulnerable; that environment also audits clean.

### Dependency architecture and installation

```text
requirements.txt ─────────────── core RAG/API clients and local ML primitives
  └── constraints/security.txt  identified patched floors (no implicit installation)
requirements-experiments.txt ── core + lexical metrics/config/profiling tools
requirements-training.txt ───── experiments + explicit torch/matplotlib
requirements-dev.txt ────────── training + pytest/static/security tools
requirements-serving.txt ────── separate retrieval-only runtime, same security floors
requirements-ragas.txt ──────── core + RAGAS 0.4.4 and supported judge adapters
```

Run from the repository root. A core installation no longer installs optional judge packages. Users requiring RAGAS or the notebook must add the optional requirements. The current optional LangChain adapters require Python **3.11+**; this is a supported-installation change for older interpreters. The project already recommends 3.11 for CI/Docker. CLI flags and HTTP endpoints did not change.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
# Only for RAGAS judge scoring / its notebook:
python -m pip install -r requirements-ragas.txt
python -m pip check
python -m pip_audit --local
```

Validated exact-version snapshots are under `constraints/validated/`, separately for core/optional Python 3.14 and optional Python 3.11 installations. On the matching macOS arm64/Python version, add `-c constraints/validated/<profile>-py314-macos.txt` to the matching installation command. These are full environment version snapshots, including dev tools, **not portable hash locks** or promises of Linux-identical wheels. Do not apply the Python 3.14 snapshot to Python 3.11: NumPy/scikit-learn have interpreter-specific compatibility ranges. Fresh CI resolves the declared profiles and audits them rather than silently skipping incompatible pins. Historical benchmark environment files remain unchanged.

## Validation evidence

The [security evidence bundle](benchmarks/phase2-security-v1/README.md) contains actual raw audits, test output, version records and compatibility checks. Two clean venvs were created with no system-site-packages and installed from updated manifests: `.venv-security-core` and `.venv-security-ragas`. The original `.venv-phase2` was not used to establish passing final audits. Platform: macOS arm64, Python 3.14.2; native model checks use one compatible torch/FAISS OpenMP runtime.

| Check | Fresh core | Fresh optional RAGAS |
|---|---|---|
| Full installed-environment audit | **0 advisories**, 128 packages, no skips | **0 advisories**, 172 packages, no skips |
| Fresh runtime resolution audit | **0 advisories**, 85 packages | **0 advisories**, 132 packages |
| `pip check` | PASS | PASS |
| Complete suite | **197 passed**, zero skips, three deprecation warnings; 8.87 s | **197 passed**, zero skips, three deprecation warnings; 12.39 s |
| Judge contract coverage | Missing optional dependency gives actionable error; no skipped tests | Eight judge metadata/cache/SDK tests pass, including actual `evaluate()` with a deterministic local text judge and a network-connect guard |

**Python 3.11 cross-check:** a third fresh optional/dev installation on macOS arm64, Python **3.11.18**, audits **173 packages with zero advisories/skips**, passes `pip check`, and passes the complete **197-test suite** (zero skips, one warning, **11.74 s**). Black, flake8, mypy and Bandit also pass under that interpreter. Its fixed-checkpoint rescoring reproduces all 168 quality values, candidate recall and ANN records exactly. NumPy resolves **2.4.6** and scikit-learn **1.9.1**, the interpreter-compatible versions; other key patched/ML versions match the recorded Python 3.14 setup. This is macOS interpreter coverage, not a Linux container claim. Its exact optional profile snapshot is `constraints/validated/ragas-py311-macos.txt`.

The separate serving manifest resolves/audits **71 packages, zero advisories**. This is a resolution audit, not an installed Linux container test. No audit uses `--ignore-vuln`, no-exit-code options or a reduced advisory service allowlist. Installed environment audits include development tooling, pip and transitive dependencies; runtime resolution audits are separately identified.

Common checks run using the fresh core environment: Black PASS (81 Python files; existing notebook not formatted because Jupyter extras are absent), flake8 PASS, mypy PASS (48 source files), Bandit PASS (zero findings/errors), original ranking-v2 deterministic gate PASS, offline annotation-fixture quality gate PASS. The offline ML smoke passes **26 cases** with Hugging Face/Transformers offline flags; real torch gradients and tiny synthetic model training are exercised, not the SciFact training run. The API and multi-process snapshot tests are part of both complete suites.

RAGAS's real SDK test executes its dataset conversion, wrapper, faithfulness metric, output parsing and coverage using local canned model responses. It is compatibility evidence only: no paid provider, human-labeled judge evaluation or new measured RAGAS model-quality claim. The four configured legacy metrics instantiate and the adapter classes import successfully in the optional environment. The network-blocked factory test constructs the actual ChatOpenAI/RAGAS wrappers with a fake key and replaces the embedding model with a local deterministic fake; live provider generation and full BGE loading are not claimed. Prompt hashes/version provenance continue to distinguish future credentialed runs; the dependency upgrade can change judge behavior and must not be treated as identical old/new judge scores.

### Actual resolved versions

| Package | Original audited version | Fresh patched optional environment |
|---|---:|---:|
| RAGAS | 0.2.15 | **0.4.4**; absent in core |
| langchain | 0.3.30 | **1.7.0**; absent in core |
| langchain-core | 0.3.86 | **1.9.5**; absent in core |
| langchain-openai | 0.2.14 | **1.8.10**; absent in core |
| langchain-text-splitters | 0.3.11 | **1.2.0**; absent in core |
| langchain-community | 0.3 family | **0.4.2**; absent in core |
| langchain-huggingface | Old optional 0.0.x–0.1.x constraint | **1.3.0**; absent in core |
| filelock | 3.32.7 in old local environment | **4.6.1** in both fresh environments |
| pip | 25.3 in old local environment | **26.3.1** in both fresh environments |

The numerical ML dependencies in these Python 3.14 installations remain torch 2.15.0, NumPy 2.5.5, FAISS 1.16.1, scikit-learn 1.10.0 and sentence-transformers 6.3.0. Transformers resolves 5.27.1. Full transitive versions are captured, not inferred from declared ranges.

## Benchmark preservation and compatibility

- Git comparisons confirm no changes to original SciFact artifacts or ranking-v2 baseline against `main`, or to Phase 2 and original pre-merge evidence against `c324c79`. The independent historical verifier passes all 25 frozen hashes and all 7,200 per-query/cutoff metric rows.
- Existing selected checkpoints were loaded and rescored under the fresh core environment with the original config, split and qrels. **All 168 quality values across 24 pipeline/cutoff rows match exactly**, as do candidate recall and every ANN per-query agreement record. No test-score-based tuning or selection occurred. The [comparison](benchmarks/phase2-security-v1/quality-compatibility.json) and [separate new report](benchmarks/phase2-security-v1/quality-report.json.gz) preserve that check.
- Actual pinned MiniLM inference on the first 32 sorted test query texts differs from cached features by at most **1.4156103e-7** absolute, below the documented 1e-4 tolerance. **All 32 learned HNSW top-10 rankings match** after fixed checkpoint/index reload. Different batch padding/library paths can produce tiny floating-point variations; this check shows no ranking effect for those samples, not universal bitwise equivalence.
- No SciFact models were retrained. Original resume claims, model weights, datasets and benchmark files are untouched. The observed trained-tower quality regression remains. Compatibility-run timing samples are not new latency or throughput claims; prior scope/short-workload limitations remain.

## Docker status and commands

Probe: `docker info --format '{{.ServerVersion}}'` fails with `Cannot connect to the Docker daemon at unix:///Users/prathampthk/.docker/run/docker.sock`. No Docker daemon was started/reconfigured, no images built and no container assertions passed in this remediation. Both Dockerfiles now copy the shared constraints directory so pip can resolve its referenced path inside the build context. `.dockerignore` already excludes all `.venv*`, downloaded artifacts and datasets.

After starting Docker Desktop, run these from the repository root:

```bash
docker info --format '{{.ServerVersion}}'
# Builds the retrieval image and tests health/auth/ingestion/retrieval, concurrent writes,
# version conflicts and restart persistence; cleans up resources created by this command.
python -m evaluation.docker_check --output reports/security-remediation-docker.json

# Build and validate the inherited RAG application image without downloading model weights:
docker build -f Dockerfile -t evalforge-ml:phase2-security .
docker run --rm --entrypoint python evalforge-ml:phase2-security -m pip check
docker run --rm --entrypoint python evalforge-ml:phase2-security -c "import api; print('Legacy API import passed')"
# Test the retrieval image's installation separately:
docker build -f Dockerfile.retrieval -t evalforge-retrieval:phase2-security .
docker run --rm --entrypoint python evalforge-retrieval:phase2-security -m pip check
```

The legacy API import uses its module startup contract; live model-dependent requests need the documented model cache, environment and credentials. Container startup/shutdown and live API behavior must still be verified by the integration gate; successful import alone is not that evidence. The existing Docker gate uses an explicitly synthetic encoder, not semantic model-quality or learned-checkpoint HTTP evidence.

## CI changes and release conditions

The original retrieval gate and offline ML smoke remain. Security CI now audits a matrix of core, optional RAGAS and serving manifests after fresh resolution. A separate optional-RAGAS job installs the upgraded stack, audits its complete environment, checks consistency and runs the full suite with `EVALFORGE_REQUIRE_RAGAS=1`; missing optional packages cannot silently pass that job. It uses CPU torch wheels and no expensive SciFact training. Dependency-cache keys include optional manifests and security constraints. Both Docker build contexts include constraints. Workflow syntax is checked locally; remote GitHub execution is not claimed.

Remaining limitations: no Docker run while the daemon is stopped, no remote Phase 2 CI, no live credentialed LLM judge, no real GPU training, no learned-checkpoint HTTP/container deployment, no long-duration load/memory revalidation or proof against unknown supply-chain vulnerabilities. Python/platform-specific version snapshots are not signed/hash-locked distributions. Upstream deprecations require a future supported judge API migration before removing the current 0.4 pin.

**Merge condition:** obtain successful Docker integration and fresh remote PR checks, including all three security profiles and optional SDK coverage. The previous dependency blocker is resolved by upgrades plus justified isolation; it is not waived. Until the remaining checks run, the recommendation is **CONDITIONAL GO**, with no remote push or merge performed.
