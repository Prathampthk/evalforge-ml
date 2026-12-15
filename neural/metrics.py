"""Ranking-v3 extension that preserves the existing ranking-v2 contract."""

from collections.abc import Mapping, Sequence

from evaluation.ranking import evaluate_ranking

METRIC_VERSION = "ranking-v3-ap-denominator-total-positives"


def score_ranking(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> dict[str, float] | None:
    result = evaluate_ranking(ranked, qrels, k)
    if result is None:
        return None
    hits = 0
    precision_sum = 0.0
    for rank, doc in enumerate(ranked[:k], 1):
        if qrels.get(doc, 0) > 0:
            hits += 1
            precision_sum += hits / rank
    result["average_precision"] = precision_sum / sum(g > 0 for g in qrels.values())
    result["result_coverage"] = float(bool(ranked[:k]))
    return result
