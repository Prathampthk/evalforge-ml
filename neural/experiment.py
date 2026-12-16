"""Validation-only selection, held-out comparisons and stage-aware inference benchmarks."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
from typing import Literal

import faiss
import numpy as np
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluation.experiment import latency_summary, provenance, timestamp, write_json
from evaluation.experiment_config import RetrievalSpec
from evaluation.retrieval_data import sha256
from evaluation.search_backends import SearchIndex
from evaluation.statistics import paired_bootstrap
from neural.data import load_features
from neural.lexical import BM25
from neural.metrics import METRIC_VERSION, score_ranking
from neural.training import load_checkpoint, project, ranker_quality, hard_candidates, rerank, seed_training
from telemetry import start_span


def phase_provenance() -> dict:
    result = provenance()
    result["source_sha256"].update({str(p): sha256(p) for p in sorted(Path("neural").glob("*.py"))})
    return result


def timing_summary(samples: list[float], scope: str) -> dict:
    return {**latency_summary(samples), "scope": scope}


def start_report(config, data, output: Path, stage: str) -> dict:
    if output.exists():
        raise ValueError("Choose a new experiment output directory")
    output.mkdir(parents=True)
    code = phase_provenance()
    identity = {
        "config": config.model_dump(),
        "features": data.identity,
        "code": code,
        "stage": stage,
        "metric_version": METRIC_VERSION,
    }
    report = {
        "schema_version": 1,
        "status": "RUNNING",
        "started_at": timestamp(),
        "stage": stage,
        "experiment_id": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20],
        **identity,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "device": config.device,
            "threads": config.threads,
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in ["torch", "numpy", "faiss-cpu", "scikit-learn", "sentence-transformers", "psutil"]
            },
        },
        "splits": data.metadata["splits"],
        "dataset": data.metadata.get("dataset"),
        "encoder": data.metadata["encoder"],
        "metric_version": METRIC_VERSION,
    }
    for name, checksum in code["source_sha256"].items():
        if sha256(Path(name)) != checksum:
            raise ValueError("Source changed while snapshotting")
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(name).read_bytes())
    write_json(output / "report.json", report)
    return report


def context(config, run: Path):
    data = load_features(Path(config.features))
    training = json.loads((run / "report.json").read_text())
    selection = json.loads((run / "selection.json").read_text())
    if training["status"] != "COMPLETE" or training["config"] != config.model_dump():
        raise ValueError("Incomplete or differently configured training run")
    if training["feature_identity"] != data.identity or selection["feature_identity"] != data.identity:
        raise ValueError("Training/selection feature identity mismatch")
    checkpoint = run / selection["tower"] / "model.pt"
    if selection["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Selected checkpoint changed")
    model, _ = load_checkpoint(checkpoint, data.identity, config.device)
    ranker, _ = load_checkpoint(run / "ranker/model.pt", data.identity, config.device)
    seed_training(config.seed, config.threads, config.device)
    faiss.omp_set_num_threads(config.threads)
    return data, training, selection, model, ranker


def make_index(
    vectors,
    ids,
    path: Path,
    k: int,
    kind: Literal["flat", "hnsw", "sparse"] = "flat",
    m: int = 16,
    ef: int = 32,
    construction: int = 100,
    seed: int = 42,
):
    spec = RetrievalSpec(
        name=path.stem,
        representation="tfidf" if kind == "sparse" else "dense",
        index=kind,
        k=k,
        fetch_k=k,
        hnsw_m=m,
        ef_search=ef,
        ef_construction=construction,
    )
    index = SearchIndex(vectors, ids, spec, seed, path)
    # Exercise the same artifact restoration used by the standalone query command.
    restored = SearchIndex.from_artifact(vectors, ids, spec, index.path)
    restored.performance = index.performance
    return restored


def validate(config, run: Path, output: Path) -> dict:
    data, training, selection, model, ranker = context(config, run)
    if (run / "deployment-selection.json").exists():
        raise ValueError("Validation selection is frozen; use a new training run to change it")
    report = start_report(config, data, output, "validation")
    try:
        qids = data.metadata["splits"]["validation"]
        docs = project(model.document, data.documents, config.device)
        queries = project(model.query, data.query_features(qids), config.device)
        exact = make_index(docs, data.document_ids, output / "indexes/exact.faiss", 20, seed=config.seed)
        reference = [exact.retrieve(q, report["experiment_id"]) for q in queries]
        report["hnsw"] = []
        for m in config.hnsw_m:
            for ef in config.ef_search:
                index = make_index(
                    docs,
                    data.document_ids,
                    output / f"indexes/hnsw-m{m}-ef{ef}.faiss",
                    20,
                    "hnsw",
                    m,
                    ef,
                    config.ef_construction,
                    seed=config.seed,
                )
                times, agreements, scores = [], [], []
                for qid, vector, ref in zip(qids, queries, reference):
                    index.retrieve(vector, report["experiment_id"])
                    start = time.perf_counter()
                    ranked = index.retrieve(vector, report["experiment_id"])
                    times.append((time.perf_counter() - start) * 1000)
                    agreements.append(len(set(ranked[:10]) & set(ref[:10])) / min(10, len(ref)))
                    metrics = score_ranking(ranked, data.metadata["qrels"][qid], 10)
                    if metrics is None:
                        raise ValueError("Validation requires positive relevance judgments")
                    scores.append(metrics["ndcg"])
                report["hnsw"].append(
                    {
                        "m": m,
                        "ef_search": ef,
                        "ef_construction": config.ef_construction,
                        "neighbor_agreement10": float(np.mean(agreements)),
                        "ndcg10": float(np.mean(scores)),
                        "performance": index.performance,
                        "latency": latency_summary(times),
                        "latency_ms_trials": times,
                    }
                )
        best_ann = max(report["hnsw"], key=lambda row: (row["neighbor_agreement10"], -row["latency"]["p50_ms"]))
        hard = hard_candidates(data, qids, max(config.candidate_pools))
        report["ranker_pools"] = [
            {"pool": pool, "ndcg10": ranker_quality(ranker, data, qids, hard, pool, config.device)}
            for pool in config.candidate_pools
        ]
        best_pool = max(report["ranker_pools"], key=lambda row: (row["ndcg10"], -row["pool"]))
        report.update(status="COMPLETE", completed_at=timestamp(), test_metrics_accessed=False)
        write_json(output / "report.json", report)
        frozen = {
            **selection,
            "training_report_sha256": sha256(run / "report.json"),
            "validation_report_sha256": sha256(output / "report.json"),
            "validation_report_path": str((output / "report.json").resolve()),
            "ranker_sha256": sha256(run / "ranker/model.pt"),
            "hnsw": {k: best_ann[k] for k in ("m", "ef_search", "ef_construction")},
            "candidate_pool": best_pool["pool"],
            "ann_criterion": "maximum validation neighbor agreement@10 then lowest observed median lookup time",
            "pool_criterion": "maximum validation dense+ranker NDCG@10 then smaller candidate pool",
        }
        write_json(run / "deployment-selection.json", frozen)
        return report
    except Exception as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "report.json", report)


def selected_context(config, run: Path):
    data, training, selection, model, ranker = context(config, run)
    deployment = json.loads((run / "deployment-selection.json").read_text())
    if deployment["checkpoint_sha256"] != selection["checkpoint_sha256"] or deployment["ranker_sha256"] != sha256(
        run / "ranker/model.pt"
    ):
        raise ValueError("Deployment selection/checkpoint mismatch")
    if deployment["training_report_sha256"] != sha256(run / "report.json"):
        raise ValueError("Training report changed after selection")
    if deployment["validation_report_sha256"] != sha256(Path(deployment["validation_report_path"])):
        raise ValueError("Validation report changed after selection")
    return data, training, deployment, model, ranker


def evaluation_indexes(config, data, model, output: Path, qids: list[str], deployment: dict) -> tuple:
    max_k = max(config.ks)
    pool = deployment["candidate_pool"]
    count = max(max_k, pool)
    texts = [data.metadata.get("document_texts", {}).get(d, "") for d in data.document_ids]
    # Real cached features retain the exact corpus via its original hashed manifest.
    if not any(texts):
        from evaluation.retrieval_data import load_dataset

        dataset = load_dataset(Path(data.metadata["corpus_manifest"]))
        if dataset.identity() != data.metadata["dataset"]["development"]:
            raise ValueError("Lexical corpus dataset differs from frozen feature provenance")
        corpus = dataset.corpus
        texts = [corpus[d] for d in data.document_ids]
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32)
    lexical_docs = vectorizer.fit_transform(texts)
    lexical_queries = vectorizer.transform([data.metadata["query_texts"][q] for q in qids])
    lexical_ms = (time.perf_counter() - started) * 1000
    bm25 = BM25(texts, data.document_ids)
    projected_docs = project(model.document, data.documents, config.device)
    projected_queries = project(model.query, data.query_features(qids), config.device)
    dense = make_index(data.documents, data.document_ids, output / "indexes/dense-flat.faiss", count, seed=config.seed)
    neural = make_index(
        projected_docs, data.document_ids, output / "indexes/two-tower-flat.faiss", count, seed=config.seed
    )
    ann = deployment["hnsw"]
    approximate = make_index(
        projected_docs,
        data.document_ids,
        output / "indexes/two-tower-hnsw.faiss",
        max_k,
        "hnsw",
        ann["m"],
        ann["ef_search"],
        ann["ef_construction"],
        seed=config.seed,
    )
    lexical = make_index(
        lexical_docs, data.document_ids, output / "indexes/tfidf.faiss", count, "sparse", seed=config.seed
    )
    return (
        {"dense-flat": dense, "two-tower-flat": neural, "two-tower-hnsw": approximate, "tfidf": lexical},
        {
            "dense-flat": data.query_features(qids),
            "two-tower-flat": projected_queries,
            "two-tower-hnsw": projected_queries,
            "tfidf": lexical_queries,
        },
        bm25,
        lexical_ms,
    )


def evaluate(config, run: Path, output: Path) -> dict:
    data, training, deployment, model, ranker = selected_context(config, run)
    report = start_report(config, data, output, "held-out-test")
    try:
        ids = data.metadata["splits"]["test"]
        indexes, query_vectors, bm25, lexical_ms = evaluation_indexes(config, data, model, output, ids, deployment)
        report.update(
            selection=deployment,
            selection_sha256=sha256(run / "deployment-selection.json"),
            training=training,
            feature_encoding=data.metadata.get("encoding"),
            validation=json.loads(Path(deployment["validation_report_path"]).read_text()),
            lexical_fit_and_query_encoding_ms=lexical_ms,
            timing_scope=(
                "warm pre-encoded index retrieval and optional pair reranking; "
                "excludes text encoding, model projections, HTTP and startup"
            ),
            rss_bytes_before=psutil.Process().memory_info().rss,
            results=[],
        )
        names = [
            "tfidf",
            "bm25",
            "dense-flat",
            "two-tower-flat",
            "two-tower-hnsw",
            "tfidf+ranker",
            "dense-flat+ranker",
            "two-tower-flat+ranker",
        ]
        all_rows = {}
        for name in names:
            base = name.removesuffix("+ranker")
            rows, timings = [], []
            for position, qid in enumerate(ids):
                vector = None if base == "bm25" else query_vectors[base][position]

                def retrieve():
                    with start_span(
                        "neural.candidate_retrieval", {"experiment.id": report["experiment_id"]}, "evalforge.neural"
                    ):
                        candidates = (
                            bm25.retrieve(data.metadata["query_texts"][qid], max(config.ks))
                            if base == "bm25"
                            else indexes[base].retrieve(vector, report["experiment_id"])
                        )
                    if "+ranker" in name:
                        candidates = candidates[: deployment["candidate_pool"]]
                        features = data.documents[[data.doc_rows[d] for d in candidates]]
                        with start_span("neural.reranking", {"candidate.count": len(candidates)}, "evalforge.neural"):
                            scores = rerank(ranker, data.queries[data.query_rows[qid]], features, config.device)
                        order = np.lexsort((np.asarray(candidates), -scores))
                        return [candidates[i] for i in order[: max(config.ks)]], candidates
                    return candidates[: max(config.ks)], candidates

                for _ in range(config.warmup):
                    retrieve()
                trials = []
                ranked, candidates = retrieve()
                for _ in range(config.repeats):
                    start = time.perf_counter()
                    repeated, _ = retrieve()
                    trials.append((time.perf_counter() - start) * 1000)
                    if repeated != ranked:
                        raise ValueError("Ranking changed across timing repeats")
                timings.extend(trials)
                candidate_metrics = score_ranking(candidates, data.metadata["qrels"][qid], max(1, len(candidates)))
                if candidate_metrics is None:
                    raise ValueError("Prepared queries require positive judgments")
                rows.append(
                    {
                        "query_id": qid,
                        "ranked_ids": ranked,
                        "candidate_ids": candidates,
                        "metrics": {str(k): score_ranking(ranked, data.metadata["qrels"][qid], k) for k in config.ks},
                        "candidate_recall": (candidate_metrics["recall"] if candidates else 0.0),
                        "latency_ms_trials": trials,
                    }
                )
            all_rows[name] = rows
            for k in config.ks:
                valid = [row["metrics"][str(k)] for row in rows if row["metrics"][str(k)] is not None]
                report["results"].append(
                    {
                        "name": name,
                        "k": k,
                        "query_count": len(valid),
                        "quality": {metric: float(np.mean([row[metric] for row in valid])) for metric in valid[0]},
                        "candidate_recall": float(np.mean([r["candidate_recall"] for r in rows])),
                        "performance": timing_summary(
                            timings,
                            (
                                "warm BM25 query vectorization and scoring; "
                                "excludes transformer encoding, HTTP and startup"
                                if base == "bm25"
                                else report["timing_scope"]
                            ),
                        ),
                        "index": indexes[base].performance if base in indexes else {"kind": "corpus-fitted-bm25"},
                    }
                )
        report["ann"] = {}
        for k in config.ks:
            observations = []
            for exact, ann in zip(all_rows["two-tower-flat"], all_rows["two-tower-hnsw"]):
                reference = set(exact["ranked_ids"][:k])
                missed = sorted(reference - set(ann["ranked_ids"][:k]))
                observations.append(
                    {
                        "query_id": exact["query_id"],
                        "missed_exact_ids": missed,
                        "agreement": 1 - len(missed) / len(reference),
                    }
                )
            report["ann"][str(k)] = {
                "mean_neighbor_agreement": float(np.mean([o["agreement"] for o in observations])),
                "per_query": observations,
            }
        report["comparisons"] = []
        for left, right in [
            ("tfidf", "two-tower-flat"),
            ("dense-flat", "two-tower-flat"),
            ("dense-flat", "dense-flat+ranker"),
            ("two-tower-flat", "two-tower-flat+ranker"),
        ]:
            for metric in ("recall", "ndcg", "average_precision"):
                a = {r["query_id"]: r["metrics"]["10"][metric] for r in all_rows[left]} if 10 in config.ks else {}
                b = {r["query_id"]: r["metrics"]["10"][metric] for r in all_rows[right]} if 10 in config.ks else {}
                if a:
                    report["comparisons"].append(
                        {"left": left, "right": right, "metric": metric, **paired_bootstrap(a, b, 2000, config.seed)}
                    )
        write_json(output / "queries.json", all_rows)
        report.update(
            status="COMPLETE",
            completed_at=timestamp(),
            raw_queries="queries.json",
            rss_bytes_after=psutil.Process().memory_info().rss,
        )
        return report
    except Exception as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "report.json", report)


def benchmark(config, run: Path, output: Path) -> dict:
    from serving.embedding import Encoder

    data, training, deployment, model, ranker = selected_context(config, run)
    report = start_report(config, data, output, "in-process-text-inference")
    try:
        ids = data.metadata["splits"]["test"][:32]
        texts = [data.metadata["query_texts"][qid] for qid in ids]
        encoder = Encoder()
        if encoder.identity != data.metadata["encoder"]:
            raise ValueError("Inference encoder differs from training features")
        # The shared CPU encoder initializes torch with one thread; honor this run's setting.
        seed_training(config.seed, config.threads, config.device)
        docs = project(model.document, data.documents, config.device)
        flat = make_index(
            docs, data.document_ids, output / "indexes/flat.faiss", deployment["candidate_pool"], seed=config.seed
        )
        ann = deployment["hnsw"]
        hnsw = make_index(
            docs,
            data.document_ids,
            output / "indexes/hnsw.faiss",
            deployment["candidate_pool"],
            "hnsw",
            ann["m"],
            ann["ef_search"],
            ann["ef_construction"],
            seed=config.seed,
        )
        report.update(
            selection=deployment,
            query_count=len(ids),
            repeats=config.repeats,
            results=[],
            scope=(
                "serial in-process text encoding, learned query projection, lookup and optional rerank; "
                "no HTTP; document vectors/features already resident"
            ),
            native_runtime=encoder.native_runtime,
            rss_bytes_before=psutil.Process().memory_info().rss,
        )
        for name, index, rank in [
            ("two-tower-flat", flat, False),
            ("two-tower-hnsw", hnsw, False),
            ("two-tower-flat+ranker", flat, True),
        ]:
            trials = []
            for trial in range(-config.warmup, config.repeats):
                for qid, text in zip(ids, texts):
                    started = time.perf_counter()
                    base = encoder.encode([text])
                    encoded = time.perf_counter()
                    query = project(model.query, base, config.device)[0]
                    projected = time.perf_counter()
                    candidates = index.retrieve(query, report["experiment_id"])
                    looked_up = time.perf_counter()
                    if rank:
                        features = data.documents[[data.doc_rows[d] for d in candidates]]
                        scores = rerank(ranker, base[0], features, config.device)
                        candidates = [candidates[i] for i in np.lexsort((np.asarray(candidates), -scores))]
                    finished = time.perf_counter()
                    if trial >= 0:
                        trials.append(
                            {
                                "query_id": qid,
                                "trial": trial,
                                "embedding_ms": (encoded - started) * 1000,
                                "projection_ms": (projected - encoded) * 1000,
                                "lookup_ms": (looked_up - projected) * 1000,
                                "rerank_processing_ms": (finished - looked_up) * 1000,
                                "total_ms": (finished - started) * 1000,
                            }
                        )
            report["results"].append(
                {
                    "name": name,
                    "latency": timing_summary([t["total_ms"] for t in trials], report["scope"]),
                    "stages": {
                        key: timing_summary([t[key] for t in trials], "serial per-query stage " + key)
                        for key in ("embedding_ms", "projection_ms", "lookup_ms", "rerank_processing_ms")
                    },
                    "trials": trials,
                    "index": index.performance,
                }
            )
        report["batch_inference"] = []
        reference = None
        for batch_size in (1, 16, 32):
            times = []
            for trial in range(-config.warmup, config.repeats):
                start = time.perf_counter()
                values = np.concatenate(
                    [
                        project(model.query, encoder.encode(texts[i : i + batch_size]), config.device)
                        for i in range(0, len(texts), batch_size)
                    ]
                )
                elapsed = (time.perf_counter() - start) * 1000
                if reference is None:
                    reference = values
                if not np.allclose(reference, values, atol=1e-4):
                    raise ValueError("Batching changed embeddings beyond the documented tolerance")
                if trial >= 0:
                    times.append(elapsed)
            report["batch_inference"].append(
                {
                    "batch_size": batch_size,
                    "workload_queries": len(ids),
                    "batch_latency": timing_summary(
                        times, "whole workload latency; each timing call encodes all selected queries"
                    ),
                    "workload_ms_trials": times,
                    "queries_per_second": len(ids) * len(times) * 1000 / sum(times),
                    "scope": (
                        "whole fixed query workload encoding plus query tower; " "excludes index lookup/reranking/HTTP"
                    ),
                }
            )
        report.update(
            status="COMPLETE",
            completed_at=timestamp(),
            rss_bytes_after=psutil.Process().memory_info().rss,
            checkpoint_bytes=(run / deployment["tower"] / "model.pt").stat().st_size,
            ranker_bytes=(run / "ranker/model.pt").stat().st_size,
        )
        return report
    except Exception as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "report.json", report)
