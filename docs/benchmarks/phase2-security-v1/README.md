# Dependency remediation evidence

Read [the security review](../../phase-2-security-review.md) for the advisory analysis, methodology, commands and conditional merge assessment. The remediation code is `2e4beab`, following original review `c324c79`. No original benchmark or review bundle is replaced.

- `advisories.json`: selected fields from authoritative OSV/PyPA records, including original version ranges, vectors, aliases and upstream references.
- `core-audit.json`, `ragas-audit.json`, `py311-audit.json`: complete installed-environment audits, zero findings/skipped packages.
- `*-resolved-audit.json`: fresh core, RAGAS and serving requirement resolution audits, zero findings/skips. Resolution-only serving evidence does not establish container execution.
- `versions.json`: actual selected key versions for the three fresh installations. Full exact environment snapshots are under `constraints/validated/`; they are platform-specific version constraints, not portable hash locks.
- `*-pytest*.txt`, `ragas-judge-tests.txt`, `py311-judge-tests.txt`, `offline-ml-smoke.txt`: final full suites, actual optional SDK compatibility and offline learned tests. Tests use local fake judges, not provider scoring. Full optional suites include the judge factory with real client/wrapper construction and a fake local embedding backend, with socket connections forbidden.
- `quality-compatibility.json`, `py311-quality-compatibility.json`: fixed-checkpoint metric/ANN comparisons against historical results; all 168 quality values agree exactly under both interpreters.
- `quality-report.json.gz`, `py311-quality-report.json.gz`: separately retained complete compatibility reports. Raw-query paths refer to ignored local run outputs; original raw rankings remain in the frozen Phase 2 bundle. New timing samples are not published performance claims.
- `encoder-compatibility.json`: actual pinned-MiniLM encoding comparison and 32 identical top-10 learned HNSW rankings.
- `historical-evidence-check.json`: independent verification of the original bundle, original-label metrics and timing arithmetic.
- Remaining check outputs record formatting, static analysis, dependency consistency, ranking/fixture gates and the failed Docker availability probe.
- `checks.json`: consolidated actual outcomes, commands, limitations and recommendation.
- `SHA256SUMS.json`: integrity inventory for the other files in this bundle.

Full installation logs and generated model/index/report intermediates remain ignored under `artifacts/security-remediation/`. No credentials, model weights or downloaded datasets are included. Audit results are date/platform/database-specific observations and must be rerun as dependencies evolve. The earlier 13-record failure and original installed-environment failures remain preserved in `../phase2-review/`.
