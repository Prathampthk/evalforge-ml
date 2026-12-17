# Final container and release evidence

See [final validation](../../phase-2-final-validation.md) for scope, failures fixed and current assessment. This bundle preserves local image inventories/audits, HTTP/restart/shutdown checks, optional SDK tests, local engineering checks and the CPU-wheel coverage diagnostic. It supplements earlier immutable evidence.

- `local-validation.json`: Docker version, immutable image IDs, platform, package counts and scopes.
- `*-inventory.json`, `*-audit.json`, `*-pip-check.txt`: complete actual runtime inventories, strict advisory results and dependency consistency for all three profiles.
- `legacy-api.json`, `retrieval-integration.json`, `retrieval-shutdown.json`: actual HTTP and lifecycle checks with explicit real-versus-fixture encoder/provider scope.
- `optional-judge-tests.txt`, `legacy-optional-absence.txt`: optional SDK compatibility and actionable absence behavior.
- `local-pytest.txt`, static-check files: current local checks.
- `torch-audit-diagnostic.txt`: strict rejection of the unlisted CPU-index release.
- `osv-positive-control.*`: a known-vulnerable CPU-label query detected 23 records; no old vulnerable wheel was installed.
- `legacy-pip-check-initial.txt`: original platform-incompatible CUDA package failure, fixed by CPU-only installation.
- `optional-osv-audit.json`: strict OSV cross-check against the previously validated fresh host optional environment.
- `validation-source.json.gz`: UTF-8 JSON mapping additional validation scripts/fixture Dockerfile to their exact source. Scripts use owned disposable resources and local fake LLMs; not production features.
- `source-sha256.json`: source integrity records. `SHA256SUMS.json` covers the other evidence files.

No model weights, full datasets, container binaries, provider credentials or live-judge accuracy results are included. New validation timing observations are not performance benchmarks. `remote-ci.json` records the actual successful twelve-job code-validation run, exact commit and log excerpts, plus the initial reporting failure and fix. Later documentation-only heads are covered by the PR live checks.
