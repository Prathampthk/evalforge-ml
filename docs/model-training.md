# Supervised retrieval and ranking

## Model architecture

Phase 2 trains independent PyTorch query and document towers over fixed normalized MiniLM features. `neural.models.TwoTower` gives each side an MLP with configurable hidden layers, GELU activations, output dimension and optional L2 normalization. The towers begin with identical weights in independent parameter tensors. AdamW subsequently updates both towers. The transformer feature extractor stays frozen.

```mermaid
flowchart LR
  Q[Query text] --> E[Pinned MiniLM feature encoder]
  D[Document text] --> E
  E --> QF[384-dimensional query features]
  E --> DF[384-dimensional document features]
  QF --> QT[Trainable query MLP]
  DF --> DT[Trainable document MLP]
  QT --> QV[Normalized query vector]
  DT --> DV[Normalized document vector]
  QV --> IP[Inner product scores]
  DV --> IP
  IP --> LOSS[Multi-positive contrastive loss]
  LOSS --> ADAM[Backpropagation and AdamW]
  DV --> INDEX[Existing FAISS flat or HNSW adapter]
```

Feature freezing makes supervised experiments affordable on CPU and supports independent document indexing. The learned representation is constrained by information already present in MiniLM features. This phase measures projection-head learning. Full transformer fine-tuning would require its own experiment and compute budget.

## Data and leakage contract

`neural.data.prepare_features` loads existing hash-validated SciFact development and test manifests. The corpus is identical across splits. Query IDs must be disjoint. `split_queries` groups case/whitespace-normalized claim text before a seeded 80/20 development split. Development text identical to test text is excluded and recorded. On the measured data this removes two development queries, yielding 646 train, 161 validation and 300 official test queries over 5,183 documents.

The corpus is shared across query splits, which measures held-out query behavior. Exact grouping does not remove semantically similar claims or all topic correlations. SciFact test results were already published during Phase 1. No Phase 2 training or configuration selection reads test metrics, but this does not establish benchmark or pretrained-training-data independence.

`features.json` records model revision/settings, dataset identities, IDs, splits, qrels and SHA-256 of the two float32 arrays. Loading rejects stale arrays, missing positives, invalid relevance grades, duplicate IDs or split entries, split ID/text overlap and invalid document references. Lexical evaluation also checks the reloaded dataset identity against frozen feature provenance. The measured v2 feature cache reused byte-identical previously encoded vectors and explicitly records their origin and original encoding timers. A fresh prepare command re-encodes the same texts.

## Objective and negatives

For a batch of queries, sample one known positive per query plus explicit negatives. Half the explicit negative budget, rounded down, is sampled from the top 100 fixed MiniLM candidates. The remainder is uniform over available nonpositive corpus IDs. IDs are deduplicated across the batch. Every known relevant candidate is marked positive for each query, including positives introduced by another query.

For query i, candidate scores s, temperature T and known-positive set P, the loss is

```text
L_i = logsumexp_j(s_ij / T) - logsumexp_{j in P_i}(s_ij / T)
L   = mean_i(L_i)
```

Unjudged documents are assumed negative for sampling. Incomplete relevance labels can therefore introduce false negatives. Validation losses use a fixed sampling seed for comparability across epochs within one configuration. Different batch sizes/negative budgets change the contrastive task, so loss values across those settings should be interpreted with that context.

## Training, validation and checkpoints

`train_towers` seeds Python, NumPy and PyTorch, requests deterministic algorithms, and controls CPU thread count. Explicit CUDA execution is accepted only when CUDA is available. The measured runs use CPU. Each epoch performs a training loop, fixed validation loss and full-corpus validation retrieval. Checkpoints maximize validation NDCG@10. Earliest epochs win ties and patience stops stale training. Gradients are clipped at norm 5.

`save_checkpoint` writes tensor state plus primitive metadata with a temporary-file replacement and a checksum sidecar. `load_checkpoint` checks checksum and feature identity, then loads with `weights_only=True`. These are inference checkpoints. They do not include optimizer/RNG state for exact interrupted-training resume. A crash between checkpoint and sidecar updates fails integrity verification and requires recovery or retraining.

Five predeclared configurations investigate dimension, learning rate, batch size and explicit negative count. The final training report contains every loss history and selection result. No test score chooses the checkpoint. Training durations include validation/mining/checkpoint work and are host-dependent.

## Pairwise reranking

`PairRanker` receives fixed query/document features, their elementwise product, absolute difference and cosine score. A lightweight MLP learns a residual correction to cosine. Its final output layer starts at zero, so epoch zero reproduces cosine ordering. Pairwise loss is `softplus(score_negative - score_positive)`. Training and validation query membership follow the tower split.

The ranker checkpoint maximizes validation dense-candidate NDCG@10 at the largest declared pool, with the epoch-zero baseline included. A later validation-only command compares pool sizes. Both candidate recall and final metrics are recorded, allowing an improvement or degradation to be traced to candidate availability and ordering.

A pointwise probability model or a transformer cross-encoder would offer different objectives and features. This residual model reuses cached features and supplies real supervised gradients at manageable local cost.

## Commands

Run from the repository root in a new virtual environment. Install `requirements-training.txt` for experiments and `requirements-dev.txt` for checks. Prepare SciFact and the pinned model using existing commands if absent. Choose fresh output paths because completed training/feature artifacts are protected from overwrite.

On the measured macOS environment, torch and FAISS must resolve against one compatible OpenMP runtime. Before these commands, set the subprocess library path to the installed torch library directory. For this environment the value is `$PWD/.venv-phase2/lib/python3.14/site-packages/torch/lib`. The historical serving methodology explains this dependency interaction.

```bash
python -m pip install -r requirements-training.txt -r requirements-dev.txt
python -m evaluation.prepare_dataset --dataset scifact --output data/scifact
python -m evaluation.prepare_model
OMP_NUM_THREADS=1 python -m neural.cli prepare \
  --train-manifest data/scifact/train.manifest.json \
  --test-manifest data/scifact/test.manifest.json \
  --output artifacts/neural/scifact-features-v2
OMP_NUM_THREADS=1 python -m neural.cli train \
  --config configs/neural/scifact.yaml --output evaluation/reports/phase2-training-v2
OMP_NUM_THREADS=1 python -m neural.cli validate \
  --config configs/neural/scifact.yaml --run evaluation/reports/phase2-training-v2 \
  --output evaluation/reports/phase2-validation-v1
OMP_NUM_THREADS=1 python -m neural.cli evaluate \
  --config configs/neural/scifact.yaml --run evaluation/reports/phase2-training-v2 \
  --output evaluation/reports/phase2-test-v2
OMP_NUM_THREADS=1 python -m neural.cli benchmark \
  --config configs/neural/scifact.yaml --run evaluation/reports/phase2-training-v2 \
  --output evaluation/reports/phase2-inference-v3
python -m neural.cli compare --report evaluation/reports/phase2-test-v2/report.json \
  --output evaluation/reports/phase2-analysis-v2
python -m neural.cli errors --report evaluation/reports/phase2-test-v2/report.json \
  --output evaluation/reports/phase2-analysis-v2
```

To create a reloadable learned index, read the selected tower name from the run's `selection.json` and use its checkpoint. The example below uses the measured selected name; a fresh run can select differently.

```bash
python -m neural.cli embed --features artifacts/neural/scifact-features-v2 \
  --checkpoint evaluation/reports/phase2-training-v2/dim128/model.pt \
  --output artifacts/neural/learned-documents-v1
OMP_NUM_THREADS=1 python -m neural.cli index --embeddings artifacts/neural/learned-documents-v1 \
  --output artifacts/neural/learned-index-v1 --kind hnsw --m 16 --ef-search 64 --k 10
OMP_NUM_THREADS=1 python -m neural.cli query --index artifacts/neural/learned-index-v1 \
  --checkpoint evaluation/reports/phase2-training-v2/dim128/model.pt \
  --query 'What evidence links smoking to lung cancer?'
```

`NeuralEncoder.embed` and `embed_query` also work through existing `Retriever` and `VectorStore` interfaces, as exercised by the integration test. Existing HTTP services retain their own encoder/snapshot contracts. Learned-model HTTP deployment needs explicit checkpoint publication and compatibility support before it can be measured.

## Evaluation and performance contracts

The ranking-v3 wrapper reuses existing Recall/Precision/MRR/NDCG/Hit Rate and adds AP@K divided by total judged positives. MAP@K is the macro query average. Nonempty-result coverage and candidate recall are reported separately. HNSW agreement compares exact neighbors in the same learned space. The existing ranking-v2 metric keys and regression conditions are retained.

Evaluation timing uses pre-encoded query vectors and optional pair scoring. Inference benchmarking measures actual MiniLM text encoding, learned projection, lookup and optional reranking inside one process, with document features resident. It excludes HTTP, queueing and startup. Batch tests use the same fixed 32-query workload with batch sizes 1/16/32 and retain whole-workload trial times. RSS values are process snapshots, not sampled peaks or isolated model memory. Index and learned-head checkpoint bytes are separate from the frozen transformer assets.

See `phase-2-results.md` for actual observations, `error-analysis.md` for paired-query diagnostics, and `learning-guide.md` for code-connected explanations.


The quality runner times one candidate-search profile per pipeline and scores prefixes at K=5/10/20. Those repeated cutoff rows share timing samples. BM25 query vectorization is inside its timed call; TF-IDF/dense query vectors are pre-encoded. The original frozen bundle omitted this distinction in its scope labels; see the pre-merge review erratum. Most first-stage profiles request 50 candidates; standalone BM25 and learned HNSW quality profiles request 20. Candidate counts appear in the comparison table. The separate actual-text flat/HNSW benchmark requests 50 candidates from both, providing matched search budgets. `--trace-exporter console` or `otlp` before the subcommand enables stage tracing; the default is disabled.

Dependency security remediation removes the unrelated judge stack from core/training requirements. Preparation/training/evaluation commands are unchanged. [Patched optional judge setup, exact platform version snapshots and compatibility evidence](phase-2-security-review.md) are separate; original benchmark files and trained checkpoints remain unchanged.
