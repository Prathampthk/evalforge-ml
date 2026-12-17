# ADR 0002 — Reuse retrieval contracts and freeze validation selection

## Decision

`NeuralEncoder` supplies the existing embedding wrapper's document/query operations and is tested through core `Retriever`/`VectorStore`. Offline learned embeddings use `SearchIndex` with its existing `RetrievalSpec`. Add a restore constructor so generated flat/HNSW artifacts can serve new text queries through `neural.cli query` without retraining or rebuilding.

Training configuration and checkpoints are selected on grouped development queries. A second validation command chooses HNSW settings by validation exact-neighbor agreement and pool size by validation pretrained-dense-plus-ranker NDCG@10. Freeze checkpoint, training-report and validation-report hashes before held-out test evaluation. Reject modified artifacts. Ties choose the earliest declared training setting, earliest epoch, or smaller pool. ANN ties use observed median lookup time, which is sensitive to local timing noise and is recorded.

Keep ranking-v2 intact. A ranking-v3 wrapper adds AP@K with total judged-positive denominator and nonempty-result coverage. MAP is the macro query mean of AP, so it remains explicitly truncated at K. Existing Hit Rate provides relevant-result query coverage. Report candidate recall as the reranker's ceiling. Keep exact-neighbor agreement separate from qrel-based relevance in both reports and error analysis.

## Alternatives and tradeoffs

Reimplementing FAISS wrappers would duplicate validation and tie behavior. Extending the historical metric-key set would invalidate frozen baseline conditions. A new service would add a model-publication lifecycle outside this phase's training/ranking objective. Existing serving and HTTP measurements retain their own encoder contract; new benchmarks cover local text-to-ranked-ID inference and explicitly label warm pre-encoded timings. Real learned-model HTTP serving and container performance remain additional deployment work.

## Validation

Synthetic-feature smoke tests run actual PyTorch gradients, training, checkpoint restore, FAISS flat/HNSW and ranking metrics without network access. The separate real SciFact experiment measures all documents and official test queries after development-only selection. Tests verify explicit CUDA rejection when unavailable, duplicate-positive masking and early stopping. The initial new-test milestone recorded 15 passing cases. The pre-merge review expands this to 26 offline training/pipeline cases and explicitly wires them into CI; see `../phase-2-review.md` for current check outcomes and the dependency blocker.
