import numpy as np
import pytest

from neural.cli import train
from neural.config import NeuralConfig, TrainSpec
from neural.experiment import validate, evaluate, benchmark
from neural.lexical import BM25
from neural.models import PairRanker
from neural.retrieval import NeuralEncoder, export_embeddings, build_index, load_index
from neural.training import train_towers, load_checkpoint, project
from evaluation.experiment_config import RetrievalSpec


def test_bm25_exact_term_evidence_and_oov():
    index = BM25(["alpha alpha", "beta beta", "alpha beta"], ["a", "b", "c"])
    assert index.retrieve("alpha", 1) == ["a"]
    assert index.retrieve("unseen", 5) == []
    assert index.retrieve("beta", 1) == ["b"]


def test_residual_ranker_base_and_empty_rerank():
    from neural.training import rerank

    model = PairRanker(2, 4)
    query = np.array([1, 0], dtype=np.float32)
    documents = np.eye(2, dtype=np.float32)
    assert np.allclose(rerank(model, query, documents), [1, 0])
    assert rerank(model, query, documents[:0]).size == 0


def test_end_to_end_training_index_query_metrics_and_selection(feature_data, tmp_path, monkeypatch):
    config = NeuralConfig(
        threads=2,
        features=str(tmp_path / "features"),
        training=[TrainSpec(name="tiny", dimension=4, hidden=[8], epochs=2, patience=1, batch_size=2, negatives=2)],
        repeats=1,
        warmup=0,
        hnsw_m=[8],
        ef_search=[32],
        candidate_pools=[20],
        ranker_epochs=1,
        ranker_hidden=4,
    )
    run = tmp_path / "run"
    trained = train(config, run)
    assert trained["status"] == "COMPLETE"
    selected = validate(config, run, tmp_path / "validation")
    assert selected["test_metrics_accessed"] is False
    result = evaluate(config, run, tmp_path / "evaluation")
    assert result["status"] == "COMPLETE" and len(result["results"]) == 24
    assert all(0 <= row["quality"]["ndcg"] <= 1 for row in result["results"])
    assert result["ann"]["10"]["mean_neighbor_agreement"] == 1
    assert all("query vectorization" in r["performance"]["scope"] for r in result["results"] if r["name"] == "bm25")
    from neural.analysis import error_analysis

    errors = error_analysis(tmp_path / "evaluation/report.json", tmp_path / "errors")
    assert errors["approximate_search_misses"] == []
    import gzip

    raw_path = tmp_path / "evaluation/queries.json"
    raw_path.with_suffix(".json.gz").write_bytes(gzip.compress(raw_path.read_bytes()))
    raw_path.unlink()
    assert error_analysis(tmp_path / "evaluation/report.json", tmp_path / "compressed-errors") == errors

    class FixtureEncoder:
        identity = feature_data.metadata["encoder"]
        native_runtime = []

        def __init__(self):
            import torch

            torch.set_num_threads(1)

        def encode(self, texts):
            mapping = {text: qid for qid, text in feature_data.metadata["query_texts"].items()}
            return feature_data.query_features([mapping[t] for t in texts])

    monkeypatch.setattr("serving.embedding.Encoder", FixtureEncoder)
    timed = benchmark(config, run, tmp_path / "benchmark")
    import torch

    assert torch.get_num_threads() == config.threads
    assert timed["status"] == "COMPLETE" and len(timed["results"]) == 3
    for item in timed["results"]:
        assert item["latency"]["calls"] == 2
        assert item["latency"]["p99_ms"] >= item["latency"]["p50_ms"] >= 0
        for trial in item["trials"]:
            assert trial["total_ms"] == pytest.approx(
                sum(trial[k] for k in ("embedding_ms", "projection_ms", "lookup_ms", "rerank_processing_ms"))
            )
    assert all(row["queries_per_second"] > 0 for row in timed["batch_inference"])
    checkpoint = run / "tiny/model.pt"
    export_embeddings(feature_data, checkpoint, tmp_path / "embeddings")
    build_index(
        tmp_path / "embeddings",
        tmp_path / "index",
        RetrievalSpec(name="tiny", representation="dense", index="hnsw", k=5, fetch_k=5, hnsw_m=8, ef_search=64),
    )
    restored, metadata = load_index(tmp_path / "index", checkpoint)
    model, _ = load_checkpoint(checkpoint, feature_data.identity)
    query = project(model.query, feature_data.queries[8:9])[0]
    assert len(restored.retrieve(query, "test")) == 5
    assert metadata["feature_identity"] == feature_data.identity
    with pytest.raises(ValueError, match="frozen"):
        validate(config, run, tmp_path / "validation-again")


def test_neural_encoder_works_with_core_retriever(feature_data, tmp_path):
    from config import RetrieverConfig, VectorStoreConfig
    from models import Chunk
    from retriever import Retriever
    from vector_store import VectorStore
    from typing import Any, cast

    spec = TrainSpec(name="tiny", dimension=4, hidden=[], epochs=1, batch_size=2, negatives=2)
    train_towers(feature_data, spec, tmp_path / "trained")

    class FrozenFixture:
        identity = feature_data.metadata["encoder"]

        def encode(self, texts):
            return np.stack(
                [
                    (
                        feature_data.documents[feature_data.doc_rows[t]]
                        if t.startswith("d")
                        else feature_data.queries[feature_data.query_rows[t]]
                    )
                    for t in texts
                ]
            )

    encoder = NeuralEncoder(tmp_path / "trained/model.pt", feature_data.identity, base=FrozenFixture())
    vectors = encoder.embed(feature_data.document_ids)
    store = VectorStore(VectorStoreConfig(), encoder.dimension)
    store.add([Chunk(id=d, document_id=d, content=d) for d in feature_data.document_ids], vectors)
    retriever = Retriever(RetrieverConfig(use_mmr=False, similarity_threshold=0), cast(Any, encoder), store)
    results = retriever.retrieve("q8", top_k=5)
    assert len(results) == 5 and len({r.chunk.id for r in results}) == 5
    assert encoder.embed([]).shape == (0, 4)


def test_lexical_evaluation_rejects_changed_dataset(feature_data, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from neural.experiment import evaluation_indexes

    feature_data.metadata.pop("document_texts")
    feature_data.metadata["corpus_manifest"] = "changed.manifest.json"
    feature_data.metadata["dataset"] = {"development": {"corpus_hash": "original"}}
    monkeypatch.setattr(
        "evaluation.retrieval_data.load_dataset", lambda _: SimpleNamespace(identity=lambda: {"corpus_hash": "changed"})
    )
    with pytest.raises(ValueError, match="provenance"):
        evaluation_indexes(SimpleNamespace(ks=[5]), feature_data, None, tmp_path, ["q8"], {"candidate_pool": 20})


@pytest.mark.parametrize("kind", ["wrong_metric", "wrong_family"])
def test_persisted_index_rejects_incompatible_faiss_artifact(tmp_path, kind):
    import faiss
    from evaluation.search_backends import SearchIndex

    vectors = np.eye(4, dtype=np.float32)
    index = faiss.IndexFlatL2(4) if kind == "wrong_metric" else faiss.IndexHNSWFlat(4, 8, faiss.METRIC_INNER_PRODUCT)
    index.add(vectors)
    path = tmp_path / "incompatible.faiss"
    faiss.write_index(index, str(path))
    spec = RetrievalSpec(name="flat", representation="dense", index="flat", k=2, fetch_k=2)
    with pytest.raises(ValueError, match="kind/metric"):
        SearchIndex.from_artifact(vectors, ["a", "b", "c", "d"], spec, path)
