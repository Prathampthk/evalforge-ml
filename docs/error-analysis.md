# Phase 2 error analysis

`python -m neural.cli errors --report <completed-test-report> --output <directory>` pairs saved query IDs across all measured configurations and creates `errors.json` and `errors.md`. It accepts original or gzip-compressed raw query artifacts. With the matching feature cache present, the human-readable output includes original query text examples. A mismatched feature cache fails identity validation.

The utility identifies each pipeline's queries with zero judged-positive results, lexical/neural wins by NDCG, pretrained/trained differences, improvements/degradations for every reranked first stage, and HNSW misses against exact learned-space top-K. It retains query IDs and ranked document IDs. The measured reports are [human-readable examples](benchmarks/phase2-v1/errors.md) and [all machine-readable cases](benchmarks/phase2-v1/errors.json).

## Observed results at K=10

- TF-IDF has 75 queries without a relevant top-10 result, BM25 59, pretrained dense 62, learned flat/HNSW 94, and TF-IDF plus ranker 54.
- Learned flat improves NDCG over TF-IDF on 97 queries and degrades it on 88. Relative to pretrained dense, it improves 81 and degrades 95. Remaining queries tie.
- TF-IDF plus ranker improves 98 queries and degrades 49.
- Dense plus ranker improves 49 queries and degrades 41. Learned flat plus ranker improves 69 and degrades 65.
- Eleven queries miss at least one exact learned-space top-10 neighbor under selected HNSW settings. Aggregate Recall/NDCG@10 are equal to exact learned-space search in this run. Exact-neighbor fidelity is measured independently from qrel relevance.

## How to investigate a case

1. Open the original query by its recorded ID and inspect the judged positive IDs.
2. Compare the first-stage candidate set and final order. Missing candidates require a retrieval change; reordered candidates point toward the ranker.
3. Read relevant and retrieved documents with title/text preprocessing and the 256-token encoder limit in mind.
4. Check whether the metric difference comes from an earlier first hit, additional positives or graded ordering.
5. For ANN misses, compare exact vectors/index parameters before interpreting a relevance change.
6. Form a hypothesis, then propose a development-only experiment that can test it. Keep the frozen test selection intact.

Exact terminology, paraphrases, long-document truncation, limited supervision and incomplete judgments are investigation directions. The report does not establish a unique cause for an individual error. Unjudged documents can be useful despite receiving zero relevance under this protocol. Further human review and broader data would be needed to resolve that ambiguity.

The trained-tower regression is an important measured result. Lower training loss alone cannot establish better retrieval. Inspect [loss curves and controlled settings](phase-2-results.md), [training semantics](model-training.md), and [the learning guide](learning-guide.md).
