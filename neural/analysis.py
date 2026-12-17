"""Tables, charts and per-query diagnostics derived solely from completed reports."""

import gzip
import json
from pathlib import Path

from evaluation.experiment import write_json
from evaluation.retrieval_data import sha256
from evaluation.statistics import paired_bootstrap


def completed(path: Path) -> dict:
    report = json.loads(path.read_text())
    if report["status"] != "COMPLETE":
        raise ValueError("Analysis requires a completed report")
    return report


def query_rows(report_path: Path, report: dict) -> dict:
    path = report_path.parent / report["raw_queries"]
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(gzip.decompress(Path(str(path) + ".gz").read_bytes()))


def comparison(report_path: Path, output: Path) -> None:
    report = completed(report_path)
    raw = query_rows(report_path, report)
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Held-out retrieval comparison",
        "",
        f"Experiment `{report['experiment_id']}`.",
        "",
        (
            "Latency covers warm candidate search and optional reranking. TF-IDF/dense queries are pre-encoded; "
            "BM25 includes query vectorization. Transformer encoding, learned projection, HTTP "
            "and startup are excluded."
        ),
        "",
        (
            "| Configuration | K | Recall | Precision | MRR | NDCG | MAP@K | Result coverage | "
            "Candidate recall | Mean candidates | P95 ms |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["results"]:
        q = row["quality"]
        values = [q[key] for key in ("recall", "precision", "mrr", "ndcg", "average_precision", "result_coverage")]
        lines.append(
            f"| {row['name']} | {row['k']} | "
            + " | ".join(f"{v:.4f}" for v in values)
            + f" | {row['candidate_recall']:.4f} | "
            + f"{sum(len(r['candidate_ids']) for r in raw[row['name']]) / len(raw[row['name']]):.1f} | "
            + f"{row['performance']['p95_ms']:.3f} |"
        )
    lines += [
        "",
        (
            "AP@K divides the sum of precision at relevant ranks by the total number of judged "
            "positives. MAP@K macro-averages AP@K across queries. Result coverage is the fraction with "
            "any returned result; hit rate records judged-positive coverage."
        ),
        "",
        "## Validation-only training configurations",
        "",
        "| Name | Dimension | Learning rate | Batch | Negatives | Best epoch | Validation NDCG@10 | Train seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["training"]["training"]:
        c = row["config"]
        lines.append(
            f"| {c['name']} | {c['dimension']} | {c['learning_rate']} | "
            f"{c['batch_size']} | {c['negatives']} | {row['best_epoch']} | "
            f"{row['best_validation_ndcg10']:.4f} | {row['duration_seconds']:.2f} |"
        )
    lines += [
        "",
        "## Validation-only ANN settings",
        "",
        "| M | efConstruction | efSearch | Neighbor agreement@10 | Qrel NDCG@10 | P95 lookup ms | Index bytes |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["validation"]["hnsw"]:
        lines.append(
            f"| {row['m']} | {row['ef_construction']} | {row['ef_search']} | "
            f"{row['neighbor_agreement10']:.4f} | {row['ndcg10']:.4f} | "
            f"{row['latency']['p95_ms']:.4f} | {row['performance']['artifact_bytes']} |"
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    if 10 in report["config"]["ks"]:
        paired = []
        for left, right in [("tfidf", "tfidf+ranker"), ("bm25", "tfidf+ranker")]:
            a = {r["query_id"]: r["metrics"]["10"]["ndcg"] for r in raw[left]}
            b = {r["query_id"]: r["metrics"]["10"]["ndcg"] for r in raw[right]}
            paired.append(
                {
                    "left": left,
                    "right": right,
                    "metric": "ndcg@10",
                    **paired_bootstrap(a, b, 2000, report["config"]["seed"]),
                }
            )
        write_json(output / "paired-comparisons.json", {"report_sha256": sha256(report_path), "pairs": paired})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_k = 10 if 10 in report["config"]["ks"] else report["config"]["ks"][0]
    rows = [r for r in report["results"] if r["k"] == target_k]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    fig.suptitle("Candidate budgets differ by pipeline; paired in-process flat/HNSW benchmarks use 50 each")
    names = [r["name"] for r in rows]
    axes[0].barh(names, [r["quality"]["ndcg"] for r in rows])
    axes[0].set_xlabel(f"Held-out NDCG@{target_k}")
    axes[0].set_xlim(0, 1)
    axes[1].barh(names, [r["performance"]["p95_ms"] for r in rows])
    axes[1].set_xlabel("Warm candidate/rerank P95 (ms); BM25 includes vectorization")
    fig.savefig(output / "quality-latency.png", dpi=160)
    plt.close(fig)
    chosen = next(r for r in report["training"]["training"] if r["config"]["name"] == report["selection"]["tower"])
    history = chosen["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key in ("train_loss", "validation_loss"):
        axes[0].plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Multi-positive contrastive loss")
    axes[0].legend()
    axes[1].plot([r["epoch"] for r in history], [r["validation"]["ndcg"] for r in history])
    axes[1].set(xlabel="Epoch", ylabel="Validation NDCG@10")
    fig.savefig(output / "training-history.png", dpi=160)
    plt.close(fig)


def error_analysis(report_path: Path, output: Path) -> dict:
    report = completed(report_path)
    rows = query_rows(report_path, report)
    ids = [r["query_id"] for r in rows["dense-flat"]]
    indexed = {name: {r["query_id"]: r for r in values} for name, values in rows.items()}
    if any(set(value) != set(ids) for value in indexed.values()):
        raise ValueError("Error analysis requires paired query IDs")
    k = 10 if 10 in report["config"]["ks"] else report["config"]["ks"][0]
    groups = {}
    for name, values in indexed.items():
        groups["no_relevant_topk/" + name] = [qid for qid in ids if values[qid]["metrics"][str(k)]["hit_rate"] == 0]
    for label, left, right in [
        ("lexical_vs_neural", "tfidf", "two-tower-flat"),
        ("pretrained_vs_trained", "dense-flat", "two-tower-flat"),
        ("lexical_reranking", "tfidf", "tfidf+ranker"),
        ("dense_reranking", "dense-flat", "dense-flat+ranker"),
        ("neural_reranking", "two-tower-flat", "two-tower-flat+ranker"),
    ]:
        for direction, sign in [("right_improved", 1), ("right_degraded", -1)]:
            differences = [
                (qid, indexed[right][qid]["metrics"][str(k)]["ndcg"] - indexed[left][qid]["metrics"][str(k)]["ndcg"])
                for qid in ids
            ]
            groups[label + "/" + direction] = [
                {
                    "query_id": qid,
                    "ndcg_difference": delta,
                    "left_ranked_ids": indexed[left][qid]["ranked_ids"][:k],
                    "right_ranked_ids": indexed[right][qid]["ranked_ids"][:k],
                }
                for qid, delta in sorted(differences, key=lambda pair: -sign * pair[1])
                if sign * delta > 1e-12
            ]
    groups["approximate_search_misses"] = [row for row in report["ann"][str(k)]["per_query"] if row["missed_exact_ids"]]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "errors.json", {"experiment_id": report["experiment_id"], "k": k, "groups": groups})
    texts = {}
    features = Path(report["config"]["features"])
    if (features / "features.json").exists():
        from neural.data import load_features

        data = load_features(features)
        if data.identity != report["features"]:
            raise ValueError("Error-analysis feature cache differs from the measured run")
        texts = data.metadata["query_texts"]
    lines = [
        "# Per-query error analysis",
        "",
        f"Experiment `{report['experiment_id']}`, K={k}.",
        "",
        "Counts and examples are computed from paired saved rankings. Differences use NDCG at the selected K.",
        "",
    ]
    for name, entries in groups.items():
        lines.extend([f"## {name}", "", f"Observed queries: {len(entries)}.", ""])
        for example in entries[:3]:
            qid = example if isinstance(example, str) else example["query_id"]
            if qid in texts:
                lines.append("- Query `" + qid + "` — " + texts[qid][:180])
            lines.append("- `" + json.dumps(example, sort_keys=True) + "`")
        lines.append("")
    lines += [
        "## Interpretation boundaries",
        "",
        (
            "Lexical wins identify cases to inspect for exact terminology, truncation or representation "
            "mismatch. These are hypotheses requiring text review. Training can overfit the small "
            "development sample; loss curves and aggregate regressions provide signals, not a causal "
            "diagnosis. Reranking is limited by candidate recall. ANN misses are exact-neighbor "
            "differences, while qrels define relevance. Incomplete labels can mark useful unjudged "
            "results as irrelevant. The machine-readable report retains every affected query ID and "
            "representative ranked IDs."
        ),
    ]
    lines += [
        "",
        (
            "Query examples originate from BEIR SciFact. Original claims/annotations are CC-BY-4.0; "
            "see docs/DATASETS.md for attribution and distribution terms."
        ),
    ]
    (output / "errors.md").write_text("\n".join(lines) + "\n")
    return groups
