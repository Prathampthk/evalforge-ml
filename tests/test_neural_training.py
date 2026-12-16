import math

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from neural.config import NeuralConfig, TrainSpec
from neural.data import load_features, split_queries, sample_negatives
from neural.metrics import score_ranking
from neural.models import PairRanker, TwoTower, contrastive_loss
from neural.training import load_checkpoint, save_checkpoint, train_towers, training_batch, project


def test_tower_independent_parameters_normalization_and_gradients():
    model = TwoTower(8, 4, [12])
    features = torch.randn(5, 8)
    result = model(features, features)
    assert result.shape == (5, 5)
    assert torch.allclose(model.query(features).norm(dim=1), torch.ones(5), atol=1e-6)
    assert model.query.network[0].weight is not model.document.network[0].weight
    contrastive_loss(result, torch.eye(5, dtype=torch.bool), 0.1).backward()
    for tower in (model.query, model.document):
        gradient = tower.network[0].weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0
    assert TwoTower(8, 3, [], normalize=False).query(features).shape == (5, 3)


def test_multi_positive_loss_hand_calculation_and_invalid_masks():
    scores = torch.zeros((2, 3), requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, True]])
    loss = contrastive_loss(scores, mask, 1.0)
    assert loss.item() == pytest.approx((math.log(3 / 2) + math.log(3)) / 2)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    with pytest.raises(ValueError):
        contrastive_loss(scores, torch.zeros_like(mask), 1.0)


def test_group_split_and_test_text_overlap():
    result = split_queries(
        {"a": "Same Claim", "b": " same   claim ", "c": "Different", "x": "heldout"}, {"t": "HELDOUT"}, 42
    )
    assert ("a" in result["train"]) == ("b" in result["train"])
    assert result["excluded_development_text_overlap"] == ["x"]
    assert set(result["train"]).isdisjoint(result["validation"])
    assert result == split_queries(
        {"x": "heldout", "c": "Different", "b": "same claim", "a": "Same Claim"}, {"t": "HELDOUT"}, 42
    )


def test_negatives_exclude_all_known_positives_and_inbatch_mask(feature_data):
    data = feature_data
    data.metadata["qrels"]["q0"]["d1"] = 1
    negatives = sample_negatives(data, "q0", 4, np.random.default_rng(42), ["d0", "d1", "d2"])
    assert len(set(negatives)) == 4 and not set(negatives) & {"d0", "d1"}
    q, docs, mask = training_batch(data, ["q0", "q1"], 4, np.random.default_rng(42), {"q0": [], "q1": []})
    assert mask.any(axis=1).all() and docs.shape[0] == len(np.unique(docs, axis=0))
    for column, vector in enumerate(docs):
        if any(np.array_equal(vector, data.documents[data.doc_rows[d]]) for d in ("d0", "d1")):
            assert mask[0, column]
    assert q.shape == (2, 16)
    with pytest.raises(ValueError):
        sample_negatives(data, "q0", 32, np.random.default_rng(42), [])


def test_map_metric_and_coverage_contract():
    result = score_ranking(["x", "a", "b"], {"a": 1, "b": 1}, 3)
    assert result["average_precision"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert result["recall"] == 1 and result["result_coverage"] == 1
    assert score_ranking([], {"a": 1}, 5)["result_coverage"] == 0
    assert score_ranking(["a"], {"a": 1, "b": 1}, 1)["average_precision"] == 0.5


def test_checkpoint_identity_and_corruption(feature_data, tmp_path):
    model = PairRanker(16)
    path = tmp_path / "ranker.pt"
    save_checkpoint(
        path, model, {"kind": "pair-ranker", "input_dim": 16, "hidden": 64, "feature_identity": feature_data.identity}
    )
    loaded, _ = load_checkpoint(path, feature_data.identity)
    q = torch.randn(3, 16)
    assert torch.equal(model(q, q), loaded(q, q))
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(path, "wrong")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(path, feature_data.identity)


def test_feature_integrity(feature_data, tmp_path):
    path = tmp_path / "features/documents.npy"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="integrity"):
        load_features(path.parent)


def test_training_reproducibility_and_checkpoint(feature_data, tmp_path):
    spec = TrainSpec(name="tiny", dimension=4, hidden=[8], epochs=3, patience=1, batch_size=2, negatives=2)
    a = train_towers(feature_data, spec, tmp_path / "one")
    b = train_towers(feature_data, spec, tmp_path / "two")
    assert a["history"] == b["history"]
    assert a["best_epoch"] <= len(a["history"]) <= 3
    model, _ = load_checkpoint(tmp_path / "one/model.pt", feature_data.identity)
    assert project(model.document, feature_data.documents).shape == (32, 4)


def test_configuration_rejects_invalid_combinations():
    with pytest.raises(ValidationError):
        NeuralConfig(training=[TrainSpec(name="x")], ks=[20], candidate_pools=[10])
    with pytest.raises(ValidationError):
        TrainSpec(name="bad", hidden=[0])


def test_early_stopping_uses_validation(feature_data, tmp_path, monkeypatch):
    import neural.training as training

    monkeypatch.setattr(training, "quality", lambda *args, **kwargs: {"ndcg": 0.25})
    result = train_towers(
        feature_data,
        TrainSpec(name="stop", hidden=[8], dimension=4, batch_size=2, negatives=2, epochs=10, patience=1),
        tmp_path / "stop",
    )
    assert result["best_epoch"] == 1 and len(result["history"]) == 2


def test_explicit_unavailable_cuda_rejected(monkeypatch):
    from neural.training import seed_training

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        seed_training(42, 1, "cuda")


@pytest.mark.parametrize("case", ["duplicate_split", "text_overlap", "negative_grade", "boolean_grade"])
def test_feature_metadata_rejects_invalid_split_and_judgments(feature_data, case):
    from copy import deepcopy
    from neural.data import FeatureData

    metadata = deepcopy(feature_data.metadata)
    if case == "duplicate_split":
        metadata["splits"]["train"].append("q0")
    elif case == "text_overlap":
        metadata["query_texts"]["q8"] = "  WORD0  "
    else:
        metadata["qrels"]["q0"]["d0"] = -1 if case == "negative_grade" else True
    with pytest.raises(ValueError):
        FeatureData(metadata, feature_data.documents, feature_data.queries)


@pytest.mark.parametrize("temperature", [float("nan"), float("inf")])
def test_contrastive_loss_rejects_nonfinite_temperature(temperature):
    with pytest.raises(ValueError):
        contrastive_loss(torch.zeros(2, 2), torch.eye(2, dtype=torch.bool), temperature)


def test_checkpoint_rejects_nonfinite_weights_with_valid_checksum(feature_data, tmp_path):
    model = PairRanker(16)
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))
    path = tmp_path / "nonfinite.pt"
    save_checkpoint(
        path, model, {"kind": "pair-ranker", "input_dim": 16, "hidden": 64, "feature_identity": feature_data.identity}
    )
    with pytest.raises(ValueError, match="finite"):
        load_checkpoint(path, feature_data.identity)


def test_training_does_not_read_test_queries_or_judgments(feature_data, tmp_path, monkeypatch):
    from neural.training import train_ranker

    original_features, original_positives = feature_data.query_features, feature_data.positives
    held_out = set(feature_data.metadata["splits"]["test"])

    def development_features(ids):
        assert not held_out.intersection(ids)
        return original_features(ids)

    def development_positives(qid):
        assert qid not in held_out
        return original_positives(qid)

    monkeypatch.setattr(feature_data, "query_features", development_features)
    monkeypatch.setattr(feature_data, "positives", development_positives)
    spec = TrainSpec(name="tiny", dimension=4, hidden=[8], epochs=1, batch_size=2, negatives=2)
    train_towers(feature_data, spec, tmp_path / "tower")
    train_ranker(feature_data, tmp_path / "ranker", epochs=1, hidden=4, learning_rate=0.001, pool=20)
