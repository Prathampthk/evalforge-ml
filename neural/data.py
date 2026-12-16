"""Hashed frozen features, grouped query splits and reproducible candidate sampling."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from evaluation.experiment import write_json
from evaluation.retrieval_data import load_dataset, sha256
from evaluation.search_backends import finite_vectors


def query_group(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def split_queries(queries: dict[str, str], test_queries: dict[str, str], seed: int, fraction: float = 0.2) -> dict:
    if not 0 < fraction < 1 or set(queries) & set(test_queries):
        raise ValueError("Require disjoint development/test query IDs and an interior validation fraction")
    test_groups = {query_group(text) for text in test_queries.values()}
    groups: dict[str, list[str]] = {}
    excluded = []
    for qid, text in sorted(queries.items()):
        group = query_group(text)
        if group in test_groups:
            excluded.append(qid)
        else:
            groups.setdefault(group, []).append(qid)
    if len(groups) < 2:
        raise ValueError("Need at least two independent development query groups")
    shuffled = np.random.default_rng(seed).permutation(sorted(groups)).tolist()
    count = min(len(shuffled) - 1, max(1, round(len(shuffled) * fraction)))
    validation = set(shuffled[:count])
    return {
        "train": sorted(q for group, ids in groups.items() if group not in validation for q in ids),
        "validation": sorted(q for group, ids in groups.items() if group in validation for q in ids),
        "test": sorted(test_queries),
        "excluded_development_text_overlap": excluded,
        "seed": seed,
        "validation_fraction": fraction,
        "policy": "query-held-out; identical whitespace/case-normalized claims grouped; shared document corpus",
    }


@dataclass
class FeatureData:
    metadata: dict
    documents: np.ndarray
    queries: np.ndarray

    def __post_init__(self):
        self.document_ids = self.metadata["document_ids"]
        self.query_ids = self.metadata["query_ids"]
        self.doc_rows = {identifier: i for i, identifier in enumerate(self.document_ids)}
        self.query_rows = {identifier: i for i, identifier in enumerate(self.query_ids)}
        finite_vectors(self.documents, len(self.document_ids))
        finite_vectors(self.queries, len(self.query_ids))
        if self.documents.shape[1] != self.queries.shape[1]:
            raise ValueError("Document/query feature dimension mismatch")
        if len(self.doc_rows) != len(self.document_ids) or len(self.query_rows) != len(self.query_ids):
            raise ValueError("Duplicate feature IDs")
        if set(self.metadata["qrels"]) != set(self.query_ids):
            raise ValueError("Feature queries and judgments differ")
        for qid in self.query_ids:
            if any(type(g) is not int or not 0 <= g <= 30 for g in self.metadata["qrels"][qid].values()):
                raise ValueError("Feature relevance grades must be integers in [0, 30]")
            if not self.positives(qid) or set(self.metadata["qrels"][qid]) - set(self.doc_rows):
                raise ValueError("Prepared queries require a known positive and valid document references")
        splits = self.metadata["splits"]
        for name in ("train", "validation", "test"):
            if (
                not splits[name]
                or len(splits[name]) != len(set(splits[name]))
                or set(splits[name]) - set(self.query_ids)
            ):
                raise ValueError("Invalid or empty feature split")
        if any(
            set(splits[a]) & set(splits[b])
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
        ):
            raise ValueError("Feature splits overlap")
        texts = self.metadata["query_texts"]
        if set(texts) != set(self.query_ids) or any(not isinstance(t, str) or not t.strip() for t in texts.values()):
            raise ValueError("Feature query texts must match query IDs and be nonempty strings")
        groups = {name: {query_group(texts[q]) for q in splits[name]} for name in ("train", "validation", "test")}
        if any(groups[a] & groups[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
            raise ValueError("Feature split query texts overlap")

    @property
    def identity(self) -> str:
        return hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()

    def query_features(self, ids: list[str]) -> np.ndarray:
        return self.queries[[self.query_rows[q] for q in ids]]

    def positives(self, qid: str) -> set[str]:
        return {doc for doc, grade in self.metadata["qrels"][qid].items() if grade > 0}


def save_features(output: Path, documents: np.ndarray, queries: np.ndarray, metadata: dict) -> FeatureData:
    if output.exists():
        raise ValueError("Choose a new feature output directory")
    FeatureData(metadata, documents, queries)
    output.mkdir(parents=True)
    np.save(output / "documents.npy", documents.astype(np.float32), allow_pickle=False)
    np.save(output / "queries.npy", queries.astype(np.float32), allow_pickle=False)
    metadata = {**metadata, "sha256": {name: sha256(output / name) for name in ("documents.npy", "queries.npy")}}
    write_json(output / "features.json", metadata)
    return load_features(output)


def load_features(root: Path) -> FeatureData:
    metadata = json.loads((root / "features.json").read_text())
    if metadata["schema_version"] != 1 or set(metadata["sha256"]) != {"documents.npy", "queries.npy"}:
        raise ValueError("Unsupported feature artifact")
    for name, checksum in metadata["sha256"].items():
        if sha256(root / name) != checksum:
            raise ValueError("Feature integrity mismatch")
    return FeatureData(
        metadata, np.load(root / "documents.npy", allow_pickle=False), np.load(root / "queries.npy", allow_pickle=False)
    )


def prepare_features(train_manifest: Path, test_manifest: Path, output: Path, seed: int = 42) -> FeatureData:
    from serving.embedding import Encoder

    train, test = load_dataset(train_manifest), load_dataset(test_manifest)
    if train.metadata["role"] != "development" or test.metadata["role"] != "benchmark":
        raise ValueError("Require development and benchmark manifests")
    if train.corpus != test.corpus:
        raise ValueError("Training and evaluation must use the identical document corpus")
    splits = split_queries(train.queries, test.queries, seed)
    query_texts = {**train.queries, **test.queries}
    doc_ids, query_ids = sorted(train.corpus), sorted(query_texts)
    encoder = Encoder()
    started = time.perf_counter()
    documents = encoder.encode([train.corpus[d] for d in doc_ids])
    document_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    queries = encoder.encode([query_texts[q] for q in query_ids])
    query_ms = (time.perf_counter() - started) * 1000
    return save_features(
        output,
        documents,
        queries,
        {
            "schema_version": 1,
            "encoder": encoder.identity,
            "frozen_encoder": True,
            "dataset": {"development": train.identity(), "test": test.identity()},
            "corpus_manifest": str(train_manifest.resolve()),
            "document_ids": doc_ids,
            "query_ids": query_ids,
            "query_texts": query_texts,
            "qrels": {**train.qrels, **test.qrels},
            "splits": splits,
            "encoding": {"document_ms": document_ms, "all_queries_batch_ms": query_ms},
            "native_runtime": encoder.native_runtime,
        },
    )


def sample_negatives(data: FeatureData, qid: str, count: int, rng: np.random.Generator, hard: list[str]) -> list[str]:
    positive = data.positives(qid)
    available = sorted(set(data.document_ids) - positive)
    if len(available) < count:
        raise ValueError("Insufficient distinct nonpositive documents for requested negatives")
    hard = sorted(set(hard) - positive)
    take = min(count // 2, len(hard))
    selected = rng.choice(hard, take, replace=False).tolist() if take else []
    remaining = [d for d in available if d not in selected]
    selected.extend(rng.choice(remaining, count - take, replace=False).tolist())
    return selected
