"""Config-driven Phase 2 commands. Run from the repository root."""

import argparse
import json
from pathlib import Path

from evaluation.experiment import write_json
from evaluation.experiment_config import RetrievalSpec
from evaluation.retrieval_data import sha256
from neural.config import load_config
from neural.data import load_features, prepare_features
from neural.retrieval import NeuralEncoder, build_index, export_embeddings, load_index
from neural.training import train_ranker, train_towers
from config import TelemetryConfig
from telemetry import configure_observability


def train(config, output: Path) -> dict:
    from neural.experiment import start_report

    data = load_features(Path(config.features))
    report = start_report(config, data, output, "training")
    report.update(feature_identity=data.identity, training=[])
    write_json(output / "report.json", report)
    try:
        for spec in config.training:
            result = train_towers(data, spec, output / spec.name, config.seed, config.device, config.threads)
            report["training"].append(result)
            write_json(output / "report.json", report)
            print(spec.name, result["best_epoch"], result["best_validation_ndcg10"], flush=True)
        best = max(report["training"], key=lambda result: result["best_validation_ndcg10"])
        report["ranker"] = train_ranker(
            data,
            output / "ranker",
            config.ranker_epochs,
            config.ranker_hidden,
            config.ranker_learning_rate,
            max(config.candidate_pools),
            config.seed,
            config.device,
            config.threads,
        )
        selection = {
            "feature_identity": data.identity,
            "tower": best["config"]["name"],
            "checkpoint_sha256": sha256(output / best["config"]["name"] / "model.pt"),
            "criterion": "highest validation NDCG@10; declared configuration order breaks ties",
            "test_metrics_accessed": False,
        }
        write_json(output / "selection.json", selection)
        report["selection"] = selection
        report["status"] = "COMPLETE"
    except Exception as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-exporter", choices=["none", "console", "otlp"], default="none")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--train-manifest", type=Path, required=True)
    prepare.add_argument("--test-manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    for name in ("train", "validate", "evaluate", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name != "train":
            command.add_argument("--run", type=Path, required=True)
    embed = commands.add_parser("embed")
    embed.add_argument("--features", type=Path, required=True)
    embed.add_argument("--checkpoint", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    index = commands.add_parser("index")
    index.add_argument("--embeddings", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    index.add_argument("--kind", choices=["flat", "hnsw"], default="flat")
    index.add_argument("--k", type=int, default=10)
    index.add_argument("--m", type=int, default=16)
    index.add_argument("--ef-search", type=int, default=32)
    query = commands.add_parser("query")
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--checkpoint", type=Path, required=True)
    query.add_argument("--query", required=True)
    for name in ("compare", "errors"):
        command = commands.add_parser(name)
        command.add_argument("--report", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_observability(
        TelemetryConfig(
            telemetry_enabled=args.trace_exporter != "none",
            telemetry_exporter=args.trace_exporter,
            metrics_enabled=False,
        )
    )
    if args.command == "prepare":
        data = prepare_features(args.train_manifest, args.test_manifest, args.output, args.seed)
        print(json.dumps({"feature_identity": data.identity, "splits": data.metadata["splits"]}, indent=2))
    elif args.command == "train":
        train(load_config(args.config), args.output)
    elif args.command in {"validate", "evaluate", "benchmark"}:
        from neural.experiment import evaluate, validate, benchmark

        {"validate": validate, "evaluate": evaluate, "benchmark": benchmark}[args.command](
            load_config(args.config), args.run, args.output
        )
    elif args.command == "embed":
        export_embeddings(load_features(args.features), args.checkpoint, args.output)
    elif args.command == "index":
        build_index(
            args.embeddings,
            args.output,
            RetrievalSpec(
                name="neural",
                representation="dense",
                index=args.kind,
                k=args.k,
                fetch_k=args.k,
                hnsw_m=args.m,
                ef_search=args.ef_search,
            ),
        )
    elif args.command == "query":
        restored, metadata = load_index(args.index, args.checkpoint)
        encoder = NeuralEncoder(args.checkpoint, metadata["feature_identity"])
        print(json.dumps(restored.retrieve(encoder.embed_query(args.query), "neural-cli")))
    else:
        from neural.analysis import comparison, error_analysis

        {"compare": comparison, "errors": error_analysis}[args.command](args.report, args.output)


if __name__ == "__main__":
    main()
