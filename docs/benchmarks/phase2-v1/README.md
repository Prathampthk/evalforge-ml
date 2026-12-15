# Phase 2 evidence bundle

- `training.json` contains all five configuration histories and ranker training.
- `validation.json` contains held-out development ANN/pool comparisons.
- `test.json` contains eight pipelines × three metric cutoffs, with raw rankings in `queries.json.gz`.
- `inference.json` contains the designated v3 real-text stage/batch measurements, raw trials and memory observations.
- `features-manifest.json` records data/model identity, split IDs, exclusions and feature hashes.
- `selection.json` and `deployment-selection.json` preserve the pre-test choice and artifact hashes.
- `source-*.json.gz` preserve exact original source text by file path for each measured stage and the analysis code.
- `comparison.md`, `paired-comparisons.json`, `errors.md` and `errors.json` explain measured quality and individual-query behavior.
- PNGs visualize actual quality/latency and training history. `model-assets.json` records additional frozen-backbone weights.
- `verification.json`, `pytest.txt` and `environment.lock.txt` document local checks and actual dependencies.
- `resume-evidence.md` maps three proposed bullets and every metric to data, scripts, results and commands.

Original report bytes, hashes and local index/checkpoint references are preserved. The analysis CLI resolves an adjacent `queries.json.gz` when the report's `queries.json` is compressed. Source snapshots are UTF-8 JSON maps compressed with gzip. Downloaded dataset text/weights and generated index/model binaries remain in ignored local artifact directories. See `../../model-training.md` to reproduce them and `../../phase-2-results.md` for interpretation and limits. Phase 2 remote CI is unexecuted because pushing requires explicit approval.
