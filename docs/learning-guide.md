# EvalForge Phase 2 learning guide

This guide describes the implemented projection-head training, ranking and evaluation code. The encoder remains a pinned pretrained MiniLM model. The runnable experiment uses scientific claim/document relevance, a two-tower formulation also common in recommendation retrieval. No user-interaction recommendation experiment was conducted.

## 1. Embeddings

1. Beginner explanation — An embedding represents text as a numeric coordinate vector, allowing similar information to have similar directions.
2. Why it matters — Retrieval compares query and document vectors efficiently.
3. Where it appears — Frozen 384-dimensional MiniLM features and learned lower-dimensional vectors.
4. Code — `serving.embedding.Encoder.encode`, `neural.data.prepare_features`, `neural.training.project`.
5. Flow — Text enters MiniLM, produces normalized features, then passes through a learned query or document tower.
6. Example — The selected 128-dimensional tower maps a 384-value feature vector into 128 values for FAISS.
7. Interview questions — Why normalize? Why can two 384-dimensional models have incompatible vector spaces? Which encoder layers receive gradients here?

## 2. Neural networks

1. Beginner explanation — Linear layers learn weighted combinations of inputs, and nonlinear activations let several layers express more complex transformations.
2. Why it matters — The heads adapt a general-purpose representation to labeled retrieval pairs.
3. Where it appears — Independent query/document MLPs and a pairwise scoring MLP.
4. Code — `neural.models.Tower`, `TwoTower`, `PairRanker`.
5. Flow — A linear transformation, GELU activation, final linear transformation and optional normalization produce each tower vector.
6. Example — The measured 384→128→128 tower has a hidden GELU layer; the document side has separate parameters.
7. Interview questions — Why use GELU? What changes if the hidden list is empty? What limits the capacity of a frozen-feature architecture?

## 3. Two-tower architectures

1. Beginner explanation — One network encodes the information need and another encodes searchable items into a compatible space.
2. Why it matters — Documents can be encoded independently and indexed before a query arrives.
3. Where it appears — Query/document retrieval with shared pretrained input features and independently optimized heads.
4. Code — `TwoTower.forward`, `NeuralEncoder.embed`, `NeuralEncoder.embed_query` in `neural/models.py` and `neural/retrieval.py`.
5. Flow — Query features enter `query`, document features enter `document`, and their output dot products become a score matrix.
6. Example — A batch of B queries and C deduplicated candidates produces B×C scores. Equal initial weights do not share parameter tensors.
7. Interview questions — What can be precomputed? How does a cross-encoder differ? How would user/item features change this formulation?

## 4. Forward propagation

1. Beginner explanation — A forward pass applies the current weights to inputs to calculate predictions.
2. Why it matters — Those predictions are the quantities the objective and serving path use.
3. Where it appears — Tower similarity matrices and ranker pair scores.
4. Code — `Tower.forward`, `TwoTower.forward`, `PairRanker.forward`.
5. Flow — Inputs pass through both heads, vectors are normalized where configured, then matrix multiplication scores each candidate for each query.
6. Example — With 32 queries and up to 160 explicit/in-batch candidates before deduplication, a tower batch can produce a 32×C score matrix.
7. Interview questions — Which axis represents candidates? What shape mismatch would be caught before FAISS indexing? What changes between training and inference mode?

## 5. Backpropagation

1. Beginner explanation — Autograd follows the operations that produced a loss and calculates how each trainable weight contributed to it.
2. Why it matters — The optimizer needs those gradients to improve the representation.
3. Where it appears — Both tower heads and the pairwise scoring network receive gradients.
4. Code — `tower_epoch` and `ranker_epoch` in `neural/training.py` call `loss.backward()`.
5. Flow — Forward scores produce a scalar loss, gradients propagate backward, norm clipping limits large gradients, then AdamW updates parameters.
6. Example — A relevant document with too small a score contributes a gradient encouraging its relative score to increase.
7. Interview questions — Why zero gradients each step? Why does the frozen MiniLM encoder have no graph here? What does gradient clipping change?

## 6. Loss functions

1. Beginner explanation — A loss assigns a numeric penalty to predictions inconsistent with the training objective.
2. Why it matters — It defines what the model is learning, which can differ from the metric used to select it.
3. Where it appears — Multi-positive contrastive tower loss and pairwise softplus ranker loss.
4. Code — `contrastive_loss` in `neural/models.py`, `ranker_epoch` in `neural/training.py`.
5. Flow — Tower logits are divided by temperature and compared through log-sum-exp. The ranker penalizes `negative_score - positive_score`.
6. Example — With three equal scores and two positives, a query's contrastive loss is log(3/2). A score matrix test checks this by hand.
7. Interview questions — Why can training loss decrease while NDCG declines? Why use a numerically stable log-sum-exp? Why does pairwise loss depend on score differences?

## 7. Contrastive learning

1. Beginner explanation — The model learns by comparing relevant and competing candidates for the same query.
2. Why it matters — It aligns the learned space with retrieval supervision.
3. Where it appears — A multi-positive objective that sums probability mass over all known positive candidates.
4. Code — `training_batch` constructs the mask; `contrastive_loss` computes the objective.
5. Flow — Deduplicate candidate IDs, mark every known positive for each query, compute all scores and optimize the positive mass relative to the complete candidate set.
6. Example — If another query introduces a document relevant to this query, its column also becomes positive.
7. Interview questions — Why is a diagonal-only cross-entropy target unsafe for multi-positive qrels? How does temperature affect score sensitivity? What remains unknown about unjudged documents?

## 8. Negative sampling

1. Beginner explanation — Instead of comparing every corpus document during every training step, choose a manageable competing set.
2. Why it matters — Negative difficulty and quantity affect learning, memory and the meaning of the loss.
3. Where it appears — In-batch candidates plus sampled hard/uniform nonpositive IDs.
4. Code — `sample_negatives` in `neural/data.py`, `hard_candidates` and `training_batch` in `neural/training.py`.
5. Flow — Remove every known positive, sample part of the budget from fixed MiniLM's top 100 candidates, then sample the remainder uniformly without duplicate IDs.
6. Example — With four explicit negatives, two can come from the hard pool and two from other nonpositive documents.
7. Interview questions — What is a false negative? Why are hard negatives useful? Why can a larger negative budget increase loss without reducing final retrieval quality?

## 9. Optimizers

1. Beginner explanation — An optimizer converts gradients into weight updates with a chosen learning rate and update rule.
2. Why it matters — It controls convergence, stability and regularization.
3. Where it appears — AdamW in both training loops, with configurable learning rate for towers and ranker.
4. Code — `train_towers`, `train_ranker` and `TrainSpec`.
5. Flow — Calculate gradients, clip them, invoke `optimizer.step()`, then evaluate on validation queries after the epoch.
6. Example — The controlled sweep changes tower learning rate from 0.001 to 0.0003 while keeping the other base settings fixed.
7. Interview questions — What does AdamW's weight decay do? Why not select learning rate from test results? What additional state would exact training resume need?

## 10. Training and validation

1. Beginner explanation — Training adjusts weights; validation assesses choices using held-out development examples.
2. Why it matters — It separates fitting from checkpoint and hyperparameter selection.
3. Where it appears — Grouped SciFact development split, epoch histories and frozen deployment selection.
4. Code — `split_queries`, `train_towers`, `train_ranker`, `neural.experiment.validate`.
5. Flow — Train on 646 queries, evaluate on 161 validation queries, save the best validation NDCG@10 checkpoint, select ANN/pool settings, then evaluate the 300 official test queries.
6. Example — A later epoch with lower training loss is discarded if validation NDCG is worse than the saved checkpoint.
7. Interview questions — Why monitor retrieval NDCG instead of training loss alone? What is early stopping? Why does a shared document corpus still allow a query-held-out protocol?

## 11. Overfitting and data leakage

1. Beginner explanation — Overfitting specializes too closely to training examples; leakage exposes evaluation information during fitting or selection.
2. Why it matters — Both can invalidate a claim about generalization.
3. Where it appears — Small SciFact supervision, exact-text grouping and validation-only configuration selection.
4. Code — `query_group`, `split_queries`, `context`, `selected_context` and saved selection hashes.
5. Flow — Exclude two development/test text overlaps, keep identical development text together, fit on train IDs and freeze validation selections before test metrics.
6. Example — A tower can fit train pairs well while losing held-out recall relative to MiniLM. That is a measured negative result to inspect.
7. Interview questions — Does exact text grouping remove topic correlation? Can pretrained training contamination still exist? Why is the previously published test split a study limitation?

## 12. Ranking and reranking

1. Beginner explanation — Retrieval narrows a large corpus to candidates; reranking spends additional work to reorder that smaller set.
2. Why it matters — A richer pair model can improve ordering while its cost depends on candidate count.
3. Where it appears — TF-IDF/dense/two-tower candidates followed by a trainable residual ranker.
4. Code — `PairRanker.forward`, `rerank`, `ranker_quality`, `neural.experiment.evaluate`.
5. Flow — Retrieve the selected pool, gather frozen document features, score query/document interactions, sort by score with ID tie breaks and return final K.
6. Example — A 50-candidate pool may contain relevant evidence below initial rank 10 that reranking can promote.
7. Interview questions — Why is candidate recall a ceiling? Why include elementwise product and absolute difference? Why can the ranker help one first-stage retriever more than another?

## 13. FAISS

1. Beginner explanation — FAISS provides optimized vector search structures for nearest-neighbor retrieval.
2. Why it matters — It makes learned embeddings usable for corpus retrieval and comparable index experiments.
3. Where it appears — Existing flat/HNSW adapters, serialized learned artifacts and new text queries.
4. Code — `SearchIndex`, `SearchIndex.from_artifact`, `build_index`, `load_index` and `NeuralEncoder`.
5. Flow — Encode documents once, construct an index, persist vectors/IDs/checksums, reload it and search with the compatible query tower.
6. Example — The learned 128-dimensional index rejects a different checkpoint even when output dimensions happen to agree.
7. Interview questions — Why does normalized inner product implement cosine? Which identity fields must match? How do serialized bytes differ from process memory?

## 14. HNSW

1. Beginner explanation — HNSW navigates a graph to find promising neighbors without scanning every vector.
2. Why it matters — Search work, fidelity, build effort and graph memory can be traded against each other.
3. Where it appears — Validation compares M=8/16 and efSearch=16/64, with efConstruction fixed at 100.
4. Code — `make_index`, `validate`, `SearchIndex.__init__`.
5. Flow — Build the graph on the same learned document vectors, search validation queries, compare against exact learned-space top 10, then freeze selected settings.
6. Example — More graph connectivity can improve neighbor agreement while increasing serialized index size.
7. Interview questions — What do M, efConstruction and efSearch control? Can ANN agreement improve while qrel relevance stays unchanged? Why must exact and approximate search share vectors?

## 15. Recall, Precision and coverage

1. Beginner explanation — Recall counts relevant evidence recovered; precision counts relevant results per requested slot.
2. Why it matters — Candidate generation needs evidence coverage, while final result usefulness also depends on the returned mix.
3. Where it appears — Existing ranking-v2 metrics and new coverage reporting.
4. Code — `evaluation.ranking.evaluate_ranking`, `neural.metrics.score_ranking`, `neural.experiment.evaluate`.
5. Flow — Match ranked IDs to positive qrels, compute per-query values, then macro-average the same query set.
6. Example — One retrieved positive out of two gives Recall=0.5. At K=5 its Precision=0.2. A nonempty irrelevant result has result coverage 1 and Hit Rate 0.
7. Interview questions — What denominator is used for short results? How does candidate recall constrain reranking? Why are zero-result and no-relevant-result queries different?

## 16. MRR, NDCG and MAP

1. Beginner explanation — MRR rewards an early first hit, NDCG rewards ordered relevance grades, and AP rewards precision at every relevant rank.
2. Why it matters — The metrics capture different ranking behaviors.
3. Where it appears — Existing exp2-gain NDCG/MRR and ranking-v3 AP@K with total-positive denominator.
4. Code — `evaluation/ranking.py`, `neural/metrics.py`, `neural/analysis.py`.
5. Flow — Score each query at K=5/10/20, average AP into MAP, and use validation NDCG@10 for selection.
6. Example — For ranked [irrelevant, A, B] with two positives, AP@3 is (1/2 + 2/3)/2. MRR is 1/2.
7. Interview questions — What is the NDCG gain function? Why specify AP's denominator? How can NDCG improve while recall decreases?

## 17. Batch inference

1. Beginner explanation — Encode several queries in one model call to amortize overhead and exploit matrix operations.
2. Why it matters — Higher throughput can come with padding cost, memory use and queueing delay in a service.
3. Where it appears — Actual text-encoding benchmarks at batch sizes 1, 16 and 32.
4. Code — `neural.experiment.benchmark`, `Encoder.encode`, `project`.
5. Flow — Run the same fixed 32-query workload, warm up, repeat, retain whole-workload durations and check embedding agreement across batch sizes within 1e-4.
6. Example — A 32-query batch's elapsed time describes the whole workload, while its query throughput divides 32 by that time.
7. Interview questions — Why can heterogeneous lengths hurt batching? How would online microbatch waiting affect tail latency? What output-equivalence check is necessary?

## 18. Latency and throughput

1. Beginner explanation — Latency is time for an operation; throughput is completed work per unit of time.
2. Why it matters — A fast lookup can coexist with expensive encoding or queueing.
3. Where it appears — Warm cached-feature experiments, actual text-to-ranked-ID inference, and separate historical HTTP load tests.
4. Code — `timing_summary`, `neural.experiment.benchmark`, `evaluation.http_load`.
5. Flow — Measure encoding, learned projection, lookup and pair scoring with monotonic timers, retain trials and report quantiles with scope.
6. Example — Improving a tiny lookup stage has limited effect when embedding consumes most request time. Batch workload throughput also differs from concurrent HTTP throughput.
7. Interview questions — Why do component P95 values not add? What does closed-loop load hide? Why does a serial microbenchmark rate omit surrounding loop overhead?

## 19. Accuracy/performance and memory tradeoffs

1. Beginner explanation — Better quality, lower latency, smaller memory and faster updates can require competing choices.
2. Why it matters — A configuration should be justified by its requirements and measured frontier.
3. Where it appears — Dimension sweeps, HNSW settings, reranking pools and paired error analysis.
4. Code — `TrainSpec`, `validate`, `comparison`, `error_analysis` and saved reports.
5. Flow — Select on validation, evaluate all fixed baselines on matched test queries, inspect quality/latency tables and retain negative outcomes.
6. Example — 5,183×128 float32 values require about 2.53 MiB for one raw vector copy, before graph/model/metadata overhead. Reducing dimensions can sacrifice relevance.
7. Interview questions — What objective chooses a deployment configuration? How does candidate pool size affect cost? Why are RSS snapshots and file size different quantities?

## 20. Reproducible experiments and checkpoints

1. Beginner explanation — A result needs enough information to reconstruct inputs, configuration and code.
2. Why it matters — Otherwise a score or speedup cannot be reviewed or meaningfully compared.
3. Where it appears — Hashed features/checkpoints, source snapshots, environment versions, frozen selections and report statuses.
4. Code — `start_report`, `phase_provenance`, `save_checkpoint`, `load_checkpoint`, `selected_context`.
5. Flow — Record source/config/data, train, save tensor states, freeze validation hashes, evaluate and generate charts from completed reports.
6. Example — Changing a checkpoint after selection causes evaluation to reject its hash. Failed reports cannot generate comparison/error reports.
7. Interview questions — What does a seed fail to guarantee across hardware? Why retain raw rankings? What extra state is required for exact interrupted-training resume?

## Practical code-reading and interview exercises

- Trace `neural.cli train` through one batch, showing query features, candidate IDs, the positive mask, logits, loss, gradients and saved best checkpoint.
- Derive the hand-calculated multi-positive loss and AP examples in `tests/test_neural_training.py`.
- Explain the complete synthetic-feature smoke test in `tests/test_neural_pipeline.py`, including core `Retriever` compatibility and benchmark stage validation.
- Use actual `queries.json` and `errors.json` examples to explain a lexical win, neural win, rerank improvement/degradation and ANN miss. Distinguish an observed outcome from a causal hypothesis.
- Explain the measured two-tower regression alongside the reranking improvement. Propose a development-only experiment to investigate representation capacity, regularization or negatives.
- Defend the frozen-feature choice against full transformer fine-tuning and the local pair ranker against a pretrained cross-encoder.
- State the workload, dataset, hardware, timing boundary and artifact behind every resume number.
