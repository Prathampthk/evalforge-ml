"""Learned encoder adapter and persistent indexes using EvalForge SearchIndex."""

import json
from pathlib import Path

import numpy as np

from evaluation.experiment import write_json
from evaluation.experiment_config import RetrievalSpec
from evaluation.retrieval_data import sha256
from evaluation.search_backends import SearchIndex, finite_vectors
from neural.data import FeatureData
from neural.models import TwoTower
from neural.training import load_checkpoint, project


class NeuralEncoder:
    """EmbeddingModel-compatible document/query operations with independent trained towers."""

    def __init__(self, checkpoint: Path, feature_identity: str, cache: str = "artifacts/model-cache", base=None):
        from serving.embedding import Encoder

        model, self.metadata = load_checkpoint(checkpoint, feature_identity)
        if not isinstance(model, TwoTower):
            raise ValueError("A two-tower checkpoint is required")
        self.model = model
        self.base = base if base is not None else Encoder("minilm", cache)
        if self.base.identity != self.metadata["encoder"]:
            raise ValueError("Frozen text encoder differs from checkpoint")
        self.dimension = self.metadata["config"]["dimension"]
        self.identity = {
            "checkpoint_sha256": sha256(checkpoint),
            "encoder": self.base.identity,
            "config": self.metadata["config"],
        }

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return project(self.model.document, self.base.encode(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return project(self.model.query, self.base.encode([text]))[0]


def export_embeddings(data: FeatureData, checkpoint: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("Embedding output already exists")
    model, metadata = load_checkpoint(checkpoint, data.identity)
    if not isinstance(model, TwoTower):
        raise ValueError("A two-tower checkpoint is required")
    output.mkdir(parents=True)
    vectors = project(model.document, data.documents)
    np.save(output / "documents.npy", vectors, allow_pickle=False)
    meta = {
        "schema_version": 1,
        "feature_identity": data.identity,
        "checkpoint_sha256": sha256(checkpoint),
        "encoder": metadata["encoder"],
        "document_ids": data.document_ids,
        "dimension": vectors.shape[1],
        "vectors_sha256": sha256(output / "documents.npy"),
    }
    write_json(output / "embeddings.json", meta)
    return meta


def build_index(embeddings: Path, output: Path, spec: RetrievalSpec, seed: int = 42) -> dict:
    if output.exists():
        raise ValueError("Index output already exists")
    meta = json.loads((embeddings / "embeddings.json").read_text())
    if sha256(embeddings / "documents.npy") != meta["vectors_sha256"]:
        raise ValueError("Embedding integrity mismatch")
    vectors = np.load(embeddings / "documents.npy", allow_pickle=False)
    finite_vectors(vectors, len(meta["document_ids"]))
    output.mkdir(parents=True)
    index = SearchIndex(vectors, meta["document_ids"], spec, seed, output / "index.faiss")
    np.save(output / "documents.npy", vectors, allow_pickle=False)
    report = {
        **meta,
        "spec": spec.model_dump(),
        "performance": index.performance,
        "sha256": {name: sha256(output / name) for name in ("documents.npy", "index.faiss")},
    }
    write_json(output / "index.json", report)
    return report


def load_index(root: Path, checkpoint: Path) -> tuple[SearchIndex, dict]:
    meta = json.loads((root / "index.json").read_text())
    if meta["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Index/checkpoint identity mismatch")
    for name in ("documents.npy", "index.faiss"):
        if sha256(root / name) != meta["sha256"][name]:
            raise ValueError("Index integrity mismatch")
    vectors = np.load(root / "documents.npy", allow_pickle=False)
    spec = RetrievalSpec.model_validate(meta["spec"])
    return SearchIndex.from_artifact(vectors, meta["document_ids"], spec, root / "index.faiss"), meta
