# Phase 2 final release validation

Date: December 16, 2026 (America/Chicago). Branch: `phase-2-neural-ranking`. Release fixes: `83a9225` and CI reporting fix `b896416`, following security remediation `2e4beab` / `ab0602a`. No merge or release publication is authorized or performed.

## Current assessment

**GO for personal review.** Local validation passes and all **12 configured CI jobs passed** on code commit `b896416`. [PR #2](https://github.com/Prathampthk/evalforge-ml/pull/2) is open and unmerged. [Verified code-validation run](https://github.com/Prathampthk/evalforge-ml/actions/runs/49950786600); later documentation-only heads are assessed by the PR’s live Checks tab. Container dependency blockers were corrected and retested. [Raw evidence](benchmarks/phase2-release-v1/README.md) supplements the immutable previous benchmark, pre-merge and security bundles. This report supersedes the earlier statement that Docker was unavailable: Docker Desktop was started normally and Engine **29.9.2** responded successfully.

## Container results

Both supported Dockerfiles were built on Docker Desktop as **Linux arm64 / Python 3.11.18**. A disposable derivative of the legacy image additionally installed `requirements-ragas.txt` to verify its optional profile. The supported images run as the non-root `app` user. Exact image IDs, package inventories and sizes are in `local-validation.json` in the evidence bundle.

| Image/profile | Installed packages | Strict audit findings | Skipped packages | `pip check` |
|---|---:|---:|---:|---|
| Retrieval service | 75 | **0** | **0** | PASS |
| Legacy RAG API | 89 | **0** | **0** | PASS |
| Optional RAGAS validation derivative | 136 | **0** | **0** | PASS |

Auditing tooling ran in an isolated temporary venv and targeted the application site-package paths. Each returned dependency inventory was compared against the actual image inventory: every installed package/version was covered. Tooling was not added to the supported application images. Audits use strict OSV queries for local CPU-wheel version labels; they are Python-package advisory checks, not an OS/base-layer vulnerability certification.

The documented `python -m evaluation.docker_check` passed against the final retrieval image: authenticated ingestion, **12 concurrent additions**, **40 queries during writes**, version-pinned consistent results, **13 retained IDs**, reads from **both workers**, stale update **409**, and restart recovery preserving the committed version/count/query result. A separate check verified the Docker healthcheck, OpenAPI, unauthenticated **401**, and graceful two-worker shutdown with exit **0**.

The legacy image passed actual HTTP startup and its Docker healthcheck, schema, unauthenticated **401**, text ingestion, real pinned MiniLM embedding/FAISS retrieval, query, synchronous evaluation transport, NDJSON streaming, invalid-query **422**, and graceful application shutdown with exit **0**. This uses a validation-only `PipelineConfig` with the already cached pinned MiniLM weights and a deterministic local OpenAI-compatible HTTP fixture. The fixture exercises SDK/generation/evaluation plumbing; its canned judgments are not measured accuracy. Default BGE download and real provider requests were not exercised. No model or dataset was changed.

The core legacy image excludes RAGAS and gives the documented actionable installation error. The optional derivative passes **eight judge SDK/cache/accounting tests**, including real RAGAS evaluation and judge-factory construction with local fake models/network guarding. These are provider-free compatibility checks. The retrieval-only image does not offer judge scoring or learned-model HTTP publication.

All temporary validation containers and the disposable integration volume were removed by their owning test commands. No global container/volume/cache prune or unrelated resource deletion was performed. Supported local image tags remain available for inspection; no image was pushed to a registry.

## Confirmed blockers found and fixed

1. The unbounded CPU index selected **torch 2.16.0+cpu**, while the public PyPI metadata endpoint for 2.16.0 returned 404. A strict diagnostic failed to audit it. `constraints/cpu.txt` now pins the previously validated upstream **2.15.0** for CPU installs in both images and optional CI. This preserves the trained-model version rather than adopting an unauditable newer wheel.
2. The legacy image's default PyPI torch installation pulled CUDA dependencies. `pip check` rejected `nvidia-cusparselt-cu13 0.8.1` as unsupported on this platform. Installing the pinned CPU wheel before runtime requirements removes that incompatible dependency; the final image passes consistency and HTTP checks.
3. The retrieval base image retained **pip 24.0 / setuptools 79.0.1**; its first strict audit returned **15 advisory records across those two packages**. The image now upgrades pip to at least **26.2** and setuptools to at least **84.1**. CI bootstrap applies the same floors. Final installed inventories show patched versions and zero findings.
4. PyPI's version-specific service can skip vendor `+cpu` labels. Optional installed-environment CI now uses **strict OSV** auditing; runtime-resolution jobs also use strict collection. A diagnostic against known-vulnerable **torch 2.5.1+cpu** found **23 advisory records**, confirming coverage of CPU labels. This old version was queried only, never installed. No advisory suppression or dependency omission was used.

Two transient validation-harness assertions were corrected without changing application behavior: the API's established evaluation-status value is lowercase `completed`, and container logs must combine stdout/stderr when checking shutdown messages. The final HTTP checks pass with the existing API contract.

## Final local checks

- Full Python 3.11 optional-environment suite: **197 passed**, one deprecation warning, 11.72 s.
- Black: PASS, 81 Python files; notebook formatting extras remain absent. flake8: PASS. mypy: PASS, 48 source files. Bandit: zero findings/errors.
- Both Docker image dependency checks, all three complete installed-image audits, and the actual container workflows above: PASS.
- Historical bundle SHA-256 inventories remain intact for `phase2-v1`, `phase2-review` and `phase2-security-v1`. Original SciFact files and ranking-v2 baseline remain unchanged against `main`.
- The remote URL was verified as `https://github.com/Prathampthk/evalforge-ml.git`; current remote `main` matches the reviewed local base `e707e9442aac20f5f279853fa7106ffebd720947`.
- A bounded credential/private-key pattern scan, generated-file review and large-file review accompany publication. Runtime artifacts, model weights, downloaded datasets, venvs and image binaries remain ignored. Intentional small evidence reports/source snapshots remain tracked; the largest existing tracked artifact is the pre-existing 5.12 MB serving request archive.

No provider key was configured at the credential-presence check. Live provider scoring is therefore an **unverified optional capability**; no external judge requests or paid provider calls were made. Learned-model HTTP/container publication, real GPU execution, long-duration production behavior and unknown supply-chain risks remain outside the validated scope.

## Verified remote CI

The code-validation run on `b896416788ce9ed4ff94a076b622961c6e2cfa62` completed successfully: all **12 jobs**, including three strict runtime security profiles, optional installed-environment audit/full suite, core full suite, learned offline smoke, ranking regression, static checks and actual Docker integration. Core and optional suites each report **197 passed**, one warning. The CI Docker report verifies 12 concurrent additions, 40 reads during writes, both workers, stale CAS 409 and persistence of 13 IDs/version/query across restart. This adds Linux x64 CI coverage to local Linux arm64 container validation.

The initial run failed three summary-reporting steps after their dependency scans succeeded. Direct shell interpolation of the quoted `pip-audit>=2.7,<3` install command was misparsed. `b896416` passes summary fields through environment variables and writes them as text with Python. A local regression preserved quotes, multiple lines and command-substitution syntax without execution, and every corrected CI job passed. No security check was disabled or ignored.

The optional annotation-evaluation workflow was skipped by its existing label condition. It is separate from the twelve CI jobs and does not indicate skipped tests in the full suites. Branch-protection administration is not exposed by the connector; this report certifies the configured visible CI results, not unseen administration settings. [Machine-readable CI evidence](benchmarks/phase2-release-v1/remote-ci.json) retains exact head, run, job IDs and key log excerpts.

## Reproduce and review

Run the supported builds and the existing retrieval integration command from [the security review](phase-2-security-review.md#docker-status-and-commands). CPU installs now share `constraints/cpu.txt`. The additional fixture/auditor sources are preserved by filename in `validation-source.json.gz`; the image IDs, exact inventories, raw results and source hashes are in the release evidence bundle. Do not treat uncontrolled validation-call times as fresh performance benchmarks.

The [PR description](phase-2-pr-description.md) is prepared from actual results. The feature branch is pushed and PR #2 is open for review. Technical validation supports GO within the documented scope; check the PR’s live status for the final documentation head. **The PR must remain unmerged until the user personally reviews and approves it.**
