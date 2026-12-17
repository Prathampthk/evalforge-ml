"""Pytest configuration for tests directory."""

import os
import sys
from pathlib import Path
import pytest

# Add parent directory to path so tests can import modules
parent_dir = Path(__file__).parent.parent

# TrustedHostMiddleware permits TestClient's host only in test/development mode.
os.environ.setdefault("ENVIRONMENT", "test")
# Unit tests use explicit in-memory telemetry exporters when validating traces.
# Avoid live console/background exporters attached to pytest capture streams.
os.environ.setdefault("TELEMETRY_EXPORTER", "none")
os.environ.setdefault("STRUCTURED_LOGS_ENABLED", "false")
sys.path.insert(0, str(parent_dir))


@pytest.fixture
def feature_data(tmp_path):
    import numpy as np
    from neural.data import save_features

    rng = np.random.default_rng(42)
    documents = rng.normal(size=(32, 16)).astype(np.float32)
    documents /= np.linalg.norm(documents, axis=1, keepdims=True)
    ids = [f"d{i}" for i in range(32)]
    queries = documents[:10].copy()
    qids = [f"q{i}" for i in range(10)]
    metadata = {
        "schema_version": 1,
        "encoder": {"name": "synthetic-fixture", "dimension": 16},
        "document_ids": ids,
        "query_ids": qids,
        "document_texts": {d: f"word{i} shared corpus" for i, d in enumerate(ids)},
        "query_texts": {q: f"word{i}" for i, q in enumerate(qids)},
        "qrels": {q: {ids[i]: 1} for i, q in enumerate(qids)},
        "splits": {"train": qids[:6], "validation": qids[6:8], "test": qids[8:]},
    }
    return save_features(tmp_path / "features", documents, queries, metadata)
