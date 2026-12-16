"""Validation-selected supervised training and integrity-checked state dictionaries."""

import json
import logging
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluation.experiment import write_json
from evaluation.retrieval_data import sha256
from neural.config import TrainSpec
from neural.data import FeatureData, sample_negatives
from neural.metrics import score_ranking
from neural.models import PairRanker, TwoTower, contrastive_loss

logger = logging.getLogger("evalforge.neural")


def seed_training(seed: int, threads: int, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def project(module: nn.Module, features: np.ndarray, device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    if batch_size < 1 or not len(features):
        raise ValueError("Nonempty features and positive batch size required")
    module.eval()
    output = [
        module(torch.as_tensor(features[start : start + batch_size], device=device)).cpu().numpy()
        for start in range(0, len(features), batch_size)
    ]
    return np.concatenate(output).astype(np.float32)


def hard_candidates(data: FeatureData, ids: list[str], count: int = 100) -> dict[str, list[str]]:
    scores = data.query_features(ids) @ data.documents.T
    return {
        qid: [data.document_ids[i] for i in np.argsort(-row, kind="stable")[:count]] for qid, row in zip(ids, scores)
    }


def training_batch(data: FeatureData, ids: list[str], negatives: int, rng: np.random.Generator, hard: dict) -> tuple:
    candidates = []
    for qid in ids:
        positive = sorted(data.positives(qid))
        if not positive:
            raise ValueError("Training requires a known positive for every query")
        candidates.append(str(rng.choice(positive)))
        candidates.extend(sample_negatives(data, qid, negatives, rng, hard[qid]))
    candidates = list(dict.fromkeys(candidates))
    mask = np.array([[doc in data.positives(qid) for doc in candidates] for qid in ids], dtype=bool)
    return data.query_features(ids), data.documents[[data.doc_rows[d] for d in candidates]], mask


def tower_epoch(
    model: TwoTower,
    data: FeatureData,
    ids: list[str],
    spec: TrainSpec,
    hard: dict,
    device: str,
    seed: int,
    optimizer=None,
) -> float:
    model.train(optimizer is not None)
    rng = np.random.default_rng(seed)
    order = rng.permutation(ids).tolist() if optimizer is not None else list(ids)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), spec.batch_size):
            selected = order[start : start + spec.batch_size]
            q, d, mask = training_batch(data, selected, spec.negatives, rng, hard)
            scores = model(torch.as_tensor(q, device=device), torch.as_tensor(d, device=device))
            loss = contrastive_loss(scores, torch.as_tensor(mask, device=device), spec.temperature)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += float(loss.detach()) * len(selected)
    return total / len(ids)


def quality(data: FeatureData, ids: list[str], documents: np.ndarray, queries: np.ndarray, k: int = 10) -> dict:
    rows = []
    for qid, scores in zip(ids, queries @ documents.T):
        positions = np.lexsort((np.asarray(data.document_ids), -scores))[:k]
        ranked = [data.document_ids[i] for i in positions]
        rows.append(score_ranking(ranked, data.metadata["qrels"][qid], k))
    valid = [row for row in rows if row is not None]
    if not valid:
        raise ValueError("No positive validation queries")
    return {metric: float(np.mean([row[metric] for row in valid])) for metric in valid[0]}


def save_checkpoint(path: Path, model: nn.Module, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, temporary)
    os.replace(temporary, path)
    write_json(path.with_suffix(".json"), {"sha256": sha256(path), "metadata": metadata})


def load_checkpoint(path: Path, feature_identity: str, device: str = "cpu") -> tuple[TwoTower | PairRanker, dict]:
    inventory = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != inventory["sha256"]:
        raise ValueError("Checkpoint integrity failure")
    payload = torch.load(path, map_location=device, weights_only=True)
    meta = payload["metadata"]
    if meta != inventory["metadata"] or meta["feature_identity"] != feature_identity:
        raise ValueError("Checkpoint feature identity mismatch")
    if meta["kind"] == "two-tower":
        spec = TrainSpec.model_validate(meta["config"])
        model: TwoTower | PairRanker = TwoTower(meta["input_dim"], spec.dimension, spec.hidden, spec.normalize)
    elif meta["kind"] == "pair-ranker":
        model = PairRanker(meta["input_dim"], meta["hidden"])
    else:
        raise ValueError("Unknown checkpoint kind")
    model.load_state_dict(payload["state_dict"], strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Checkpoint parameters must be finite")
    model.to(device).eval()
    return model, meta


def train_towers(
    data: FeatureData, spec: TrainSpec, output: Path, seed: int = 42, device: str = "cpu", threads: int = 1
) -> dict:
    if output.exists():
        raise ValueError("Training output already exists")
    output.mkdir(parents=True)
    seed_training(seed, threads, device)
    started = time.perf_counter()
    model = TwoTower(data.documents.shape[1], spec.dimension, spec.hidden, spec.normalize).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    train_ids, val_ids = [data.metadata["splits"][name] for name in ("train", "validation")]
    hard = hard_candidates(data, train_ids + val_ids)
    history = []
    best = -float("inf")
    stale = 0
    best_epoch = 0
    metadata = {
        "kind": "two-tower",
        "input_dim": data.documents.shape[1],
        "config": spec.model_dump(),
        "feature_identity": data.identity,
        "seed": seed,
        "encoder": data.metadata["encoder"],
    }
    for epoch in range(1, spec.epochs + 1):
        train_loss = tower_epoch(model, data, train_ids, spec, hard, device, seed + epoch, optimizer)
        val_loss = tower_epoch(model, data, val_ids, spec, hard, device, seed + 10000)
        metrics = quality(
            data,
            val_ids,
            project(model.document, data.documents, device),
            project(model.query, data.query_features(val_ids), device),
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, "validation": metrics})
        logger.info(
            "train.epoch configuration=%s epoch=%s train_loss=%.6f validation_loss=%.6f ndcg10=%.6f",
            spec.name,
            epoch,
            train_loss,
            val_loss,
            metrics["ndcg"],
        )
        if metrics["ndcg"] > best:
            best, stale, best_epoch = metrics["ndcg"], 0, epoch
            save_checkpoint(output / "model.pt", model, {**metadata, "best_epoch": epoch})
        else:
            stale += 1
        if stale >= spec.patience:
            break
    result = {
        **metadata,
        "best_epoch": best_epoch,
        "best_validation_ndcg10": best,
        "history": history,
        "duration_seconds": time.perf_counter() - started,
        "checkpoint_bytes": (output / "model.pt").stat().st_size,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "selection": "highest validation NDCG@10; earliest epoch wins ties",
        "negative_policy": (
            "deduplicated in-batch candidates plus half hard/remaining uniform explicit "
            "negatives; all known positives masked"
        ),
    }
    write_json(output / "training.json", result)
    return result


def ranker_examples(data: FeatureData, ids: list[str], hard: dict, seed: int, negatives: int = 4) -> tuple:
    rng = np.random.default_rng(seed)
    qrows, positive, negative = [], [], []
    for qid in ids:
        pos = str(rng.choice(sorted(data.positives(qid))))
        for neg in sample_negatives(data, qid, negatives, rng, hard[qid]):
            qrows.append(data.query_rows[qid])
            positive.append(data.doc_rows[pos])
            negative.append(data.doc_rows[neg])
    return data.queries[qrows], data.documents[positive], data.documents[negative]


def ranker_epoch(model: PairRanker, examples: tuple, device: str, seed: int, optimizer=None) -> float:
    model.train(optimizer is not None)
    q, pos, neg = examples
    order = np.random.default_rng(seed).permutation(len(q))
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), 64):
            batch = order[start : start + 64]
            query, positive, negative = [torch.as_tensor(x[batch], device=device) for x in examples]
            loss = F.softplus(model(query, negative) - model(query, positive)).mean()
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += float(loss.detach()) * len(batch)
    return total / len(q)


@torch.inference_mode()
def rerank(model: PairRanker, query: np.ndarray, documents: np.ndarray, device: str = "cpu") -> np.ndarray:
    if not len(documents):
        return np.empty(0, dtype=np.float32)
    model.eval()
    queries = np.repeat(query.reshape(1, -1), len(documents), axis=0)
    return model(torch.as_tensor(queries, device=device), torch.as_tensor(documents, device=device)).cpu().numpy()


def ranker_quality(model: PairRanker, data: FeatureData, ids: list[str], hard: dict, pool: int, device: str) -> float:
    values = []
    for qid in ids:
        candidates = hard[qid][:pool]
        scores = rerank(
            model, data.queries[data.query_rows[qid]], data.documents[[data.doc_rows[d] for d in candidates]], device
        )
        order = np.lexsort((np.asarray(candidates), -scores))
        metrics = score_ranking([candidates[i] for i in order[:10]], data.metadata["qrels"][qid], 10)
        if metrics is not None:
            values.append(metrics["ndcg"])
    return float(np.mean(values))


def train_ranker(
    data: FeatureData,
    output: Path,
    epochs: int,
    hidden: int,
    learning_rate: float,
    pool: int,
    seed: int = 42,
    device: str = "cpu",
    threads: int = 1,
) -> dict:
    if output.exists():
        raise ValueError("Ranker output already exists")
    output.mkdir(parents=True)
    seed_training(seed, threads, device)
    started = time.perf_counter()
    model = PairRanker(data.documents.shape[1], hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    train_ids, val_ids = [data.metadata["splits"][name] for name in ("train", "validation")]
    hard = hard_candidates(data, train_ids + val_ids, max(100, pool))
    validation = ranker_examples(data, val_ids, hard, seed + 10000)
    metadata = {
        "kind": "pair-ranker",
        "input_dim": data.documents.shape[1],
        "hidden": hidden,
        "learning_rate": learning_rate,
        "feature_identity": data.identity,
        "seed": seed,
        "encoder": data.metadata["encoder"],
        "selection_pool": pool,
    }
    best = ranker_quality(model, data, val_ids, hard, pool, device)
    save_checkpoint(output / "model.pt", model, {**metadata, "best_epoch": 0})
    history = [{"epoch": 0, "validation_ndcg10": best}]
    best_epoch, stale = 0, 0
    for epoch in range(1, epochs + 1):
        examples = ranker_examples(data, train_ids, hard, seed + epoch)
        train_loss = ranker_epoch(model, examples, device, seed + epoch, optimizer)
        validation_loss = ranker_epoch(model, validation, device, seed)
        score = ranker_quality(model, data, val_ids, hard, pool, device)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss, "validation_ndcg10": score}
        )
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            save_checkpoint(output / "model.pt", model, {**metadata, "best_epoch": epoch})
        else:
            stale += 1
        if stale >= 5:
            break
    result = {
        **metadata,
        "best_epoch": best_epoch,
        "best_validation_ndcg10": best,
        "history": history,
        "duration_seconds": time.perf_counter() - started,
        "checkpoint_bytes": (output / "model.pt").stat().st_size,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    write_json(output / "training.json", result)
    return result
