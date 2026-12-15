# ADR 0001 — Train retrieval heads over pinned text features

Status: accepted for the local Phase 2 experiment.

## Context

EvalForge already has pinned MiniLM inference, strict relevance datasets, exact/ANN search and reproducible measurements. SciFact provides 809 development queries on a 5,183-document corpus, suitable for a bounded supervised retrieval experiment.

## Decision

Use pinned, normalized MiniLM features as fixed inputs to independent configurable PyTorch MLP query and document towers. Train with a multi-positive contrastive objective, in-batch candidates and explicitly sampled negatives, masking every known relevant candidate as positive. Optimize with AdamW and select checkpoints/configurations on validation NDCG@10. Train a separate lightweight pairwise residual ranker on candidate interactions. Query text groups stay together across train/validation, and official test query overlap is checked.

## Alternatives

Full transformer fine-tuning supports token-level adaptation but needs more compute and a larger tuning budget. Random bag-of-words towers avoid pretrained dependencies but would confound representation quality and supervised projection learning. MovieLens adds recommendation-specific user/item assumptions outside this corpus-retrieval task. A pretrained cross-encoder provides a strong future baseline but introduces another model download and a different training/evaluation scope.

## Consequences

The feature encoder is frozen and only the heads/ranker learn. Independent document inference permits offline indexing. Small labeled data can make a trained model worse than the pretrained cosine baseline. Reports must expose that result and the incomplete-qrels negative assumption. Existing ranking-v2, frozen evidence and serving behavior remain the compatibility reference. Learned retrieval is integrated through existing FAISS adapters with a model-aware encoder/retriever interface.
