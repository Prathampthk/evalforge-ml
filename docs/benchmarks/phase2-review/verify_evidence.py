"""Independent stdlib audit of frozen results against original SciFact files.

Run from the repository root; no model downloads, inference or training occur.
Does not import EvalForge metric, split, timing or training implementations.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def close(left, right):
    assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12), (left, right)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def metrics(ranked, judgments, k):
    assert len(ranked) == len(set(ranked))
    positive = sum(grade > 0 for grade in judgments.values())
    grades = [judgments.get(doc, 0) for doc in ranked[:k]]
    relevant = [i for i, grade in enumerate(grades, 1) if grade > 0]
    dcg = sum((2**grade - 1) / math.log2(i + 1) for i, grade in enumerate(grades, 1))
    ideal = sum(
        (2**grade - 1) / math.log2(i + 1) for i, grade in enumerate(sorted(judgments.values(), reverse=True)[:k], 1)
    )
    return {
        "recall": len(relevant) / positive,
        "precision": len(relevant) / k,
        "mrr": 1 / relevant[0] if relevant else 0,
        "ndcg": dcg / ideal,
        "hit_rate": float(bool(relevant)),
        "average_precision": sum(hit / rank for hit, rank in enumerate(relevant, 1)) / positive,
        "result_coverage": float(bool(ranked[:k])),
    }


def timings(values, summary):
    close(statistics.mean(values), summary["mean_ms"])
    for fraction, key in [(0.5, "p50_ms"), (0.95, "p95_ms"), (0.99, "p99_ms")]:
        close(percentile(values, fraction), summary[key])
    close(1000 / statistics.mean(values), summary["serial_queries_per_second"])
    assert summary["calls"] == len(values)


def verify(dataset, output):
    bundle = Path("docs/benchmarks/phase2-v1")
    checksums = read(bundle / "SHA256SUMS.json")
    for name, checksum in checksums.items():
        assert digest(bundle / name) == checksum, name
    reports = {name: read(bundle / f"{name}.json") for name in ["training", "validation", "test", "inference"]}
    for name, report in reports.items():
        source = json.loads(gzip.decompress((bundle / f"source-{name}.json.gz").read_bytes()))
        assert all(
            hashlib.sha256(source[p].encode()).hexdigest() == h for p, h in report["code"]["source_sha256"].items()
        )
    manifest = read(bundle / "features-manifest.json")
    for role in ["development", "test"]:
        for spec in manifest["dataset"][role]["files"].values():
            assert digest(dataset / spec["path"]) == spec["sha256"]
    corpus = {row["_id"]: row for row in map(json.loads, (dataset / "corpus.jsonl").read_text().splitlines())}
    texts = {row["_id"]: row["text"] for row in map(json.loads, (dataset / "queries.jsonl").read_text().splitlines())}
    judgments = {}
    for split in ["train", "test"]:
        with (dataset / f"qrels/{split}.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                judgments.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    splits = manifest["splits"]
    development_manifest = read(dataset / "train.manifest.json")
    test_manifest = read(dataset / "test.manifest.json")
    for key in ("corpus", "queries", "qrels"):
        assert development_manifest["files"][key] == manifest["dataset"]["development"]["files"][key]
        assert test_manifest["files"][key] == manifest["dataset"]["test"]["files"][key]

    def normalized(q):
        return re.sub(r"\s+", " ", texts[q].strip().casefold())

    groups = {name: {normalized(q) for q in splits[name]} for name in ["train", "validation", "test"]}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not groups[left] & groups[right]
        assert not set(splits[left]) & set(splits[right])
    for ids in [splits[name] for name in groups]:
        assert len(ids) == len(set(ids))
    assert len(corpus) == 5183 and [len(splits[n]) for n in groups] == [646, 161, 300]
    assert all(normalized(q) in groups["test"] for q in splits["excluded_development_text_overlap"])
    raw = json.loads(gzip.decompress((bundle / "queries.json.gz").read_bytes()))
    assert all(len(row["candidate_ids"]) == 50 for row in raw["tfidf+ranker"])
    test = reports["test"]
    assert len(raw) == 8 and len(test["results"]) == 24
    for result in test["results"]:
        rows = raw[result["name"]]
        assert len(rows) == 300 and {r["query_id"] for r in rows} == set(splits["test"])
        independent = [metrics(row["ranked_ids"], judgments[row["query_id"]], result["k"]) for row in rows]
        for row, expected in zip(rows, independent):
            assert set(row["ranked_ids"]) <= set(corpus)
            assert set(row["ranked_ids"]) <= set(row["candidate_ids"])
            for key, value in expected.items():
                close(value, row["metrics"][str(result["k"])][key])
        for key, value in result["quality"].items():
            close(value, statistics.mean(row[key] for row in independent))
        candidate_recall = [
            metrics(row["candidate_ids"], judgments[row["query_id"]], max(1, len(row["candidate_ids"])))["recall"]
            for row in rows
        ]
        close(result["candidate_recall"], statistics.mean(candidate_recall))
        timings([t for row in rows for t in row["latency_ms_trials"]], result["performance"])
    for k, summary in test["ann"].items():
        agreements = []
        for exact, approximate in zip(raw["two-tower-flat"], raw["two-tower-hnsw"]):
            assert exact["query_id"] == approximate["query_id"]
            reference = set(exact["ranked_ids"][: int(k)])
            agreements.append(len(reference & set(approximate["ranked_ids"][: int(k)])) / len(reference))
        close(summary["mean_neighbor_agreement"], statistics.mean(agreements))
    inference = reports["inference"]
    assert inference["config"]["warmup"] == 1 and inference["repeats"] == 3
    for row in inference["results"]:
        assert len(row["trials"]) == 96
        assert {t["query_id"] for t in row["trials"]} == set(splits["test"][:32])
        for trial in row["trials"]:
            close(trial["total_ms"], sum(trial[key] for key in row["stages"]))
        timings([trial["total_ms"] for trial in row["trials"]], row["latency"])
        for key, summary in row["stages"].items():
            timings([trial[key] for trial in row["trials"]], summary)
    rates = {}
    for row in inference["batch_inference"]:
        assert row["workload_queries"] == 32 and len(row["workload_ms_trials"]) == 3
        timings(row["workload_ms_trials"], row["batch_latency"])
        rate = 32 * 3 * 1000 / sum(row["workload_ms_trials"])
        close(rate, row["queries_per_second"])
        rates[row["batch_size"]] = rate
    close(round(rates[16] / rates[1], 2), 2.08)
    selected = read(bundle / "selection.json")
    deployment = read(bundle / "deployment-selection.json")
    assert deployment["training_report_sha256"] == digest(bundle / "training.json")
    assert deployment["validation_report_sha256"] == digest(bundle / "validation.json")
    assert test["selection_sha256"] == digest(bundle / "deployment-selection.json")
    training = reports["training"]
    best = max(training["training"], key=lambda r: r["best_validation_ndcg10"])
    assert selected["tower"] == best["config"]["name"] == "dim128" and best["best_epoch"] == 13
    for row in training["training"]:
        peak = max(row["history"], key=lambda epoch: epoch["validation"]["ndcg"])
        assert row["best_epoch"] == peak["epoch"]
        close(row["best_validation_ndcg10"], peak["validation"]["ndcg"])
    historical_tests = read(bundle / "verification.json")
    assert historical_tests["final_tests"] == 184 and historical_tests["new_tests"] == 15
    assert "184 passed" in (bundle / "pytest.txt").read_text()
    quality = {r["name"]: r["quality"] for r in test["results"] if r["k"] == 10}
    assert round(quality["tfidf"]["ndcg"], 4) == 0.5924
    assert round(quality["tfidf+ranker"]["ndcg"], 4) == 0.6711
    assert round(quality["tfidf"]["recall"] * 100, 2) == 73.19
    assert round(quality["tfidf+ranker"]["recall"] * 100, 2) == 80.57
    result = {
        "status": "PASS",
        "scope": "independent arithmetic, frozen hashes, original dataset labels and split text; no retraining",
        "bundle_files_verified": len(checksums),
        "raw_pipeline_queries": sum(map(len, raw.values())),
        "metric_rows_recomputed": 24 * 300,
        "corpus_documents": len(corpus),
        "split_counts": {name: len(splits[name]) for name in groups},
        "quality_at_10": quality,
        "batch16_vs_1_ratio": rates[16] / rates[1],
        "historical_passing_tests": 184,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.dataset, args.output)
