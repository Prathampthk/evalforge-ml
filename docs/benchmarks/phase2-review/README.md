# Pre-merge review evidence

This bundle audits `c108867` and local fixes `80d3793`; it does not replace the immutable `../phase2-v1/` experiment bundle. See [the review](../../phase-2-review.md) for the NO-GO recommendation and open dependency blocker.

- `checks.json`: check outcomes and scope, including failed/unavailable checks.
- `pytest.txt`, `smoke.txt`: complete suite and offline synthetic learned-pipeline output.
- `bandit.json`: local repository source security scan using existing configured exclusions.
- `dependencies-installed.json`: unmodified pip-audit JSON for the installed environment, exit 1.
- `dependencies-requirements.json`: unmodified pip-audit JSON for fresh runtime requirement resolution, exit 1. Duplicate advisory records are preserved; package/advisory counts are deduplicated separately in `checks.json`.
- `verify_evidence.py`: independent stdlib hash, split, original-label metric and timing arithmetic checks. Run with the normal Python interpreter (assertions enabled), after preparing the original SciFact data. It imports no project metric or training code and performs no model inference/training.
- `evidence-verification.json`: output of that independent check against the frozen bundle and original SciFact files.
- `SHA256SUMS.json`: checksums of the other files in this review bundle.

```bash
python docs/benchmarks/phase2-review/verify_evidence.py \
  --dataset data/scifact --output /tmp/phase2-evidence-check.json
```

Vulnerability databases and dependency resolution change over time. Audit JSON is an observation, not permanent certification or proof that every reported affected path is reachable. No secrets, model weights, full datasets or trained index binaries are included. The local model/cache identity checks are summarized in `checks.json`; regenerating those ignored assets requires the training guide.
