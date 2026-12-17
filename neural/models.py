"""Independent projection towers and a residual pairwise ranking network."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Tower(nn.Module):
    def __init__(self, input_dim: int, dimension: int, hidden: list[int], normalize: bool = True):
        super().__init__()
        sizes = [input_dim, *hidden, dimension]
        layers: list[nn.Module] = []
        for left, right in zip(sizes[:-2], sizes[1:-1]):
            layers.extend([nn.Linear(left, right), nn.GELU()])
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.network = nn.Sequential(*layers)
        self.normalize = normalize

    def forward(self, features: Tensor) -> Tensor:
        values = self.network(features)
        return F.normalize(values, dim=-1) if self.normalize else values


class TwoTower(nn.Module):
    def __init__(self, input_dim: int, dimension: int, hidden: list[int], normalize: bool = True):
        super().__init__()
        self.query = Tower(input_dim, dimension, hidden, normalize)
        self.document = Tower(input_dim, dimension, hidden, normalize)
        # Start in a common representation; parameters are independent after initialization.
        self.document.load_state_dict(self.query.state_dict())

    def forward(self, queries: Tensor, documents: Tensor) -> Tensor:
        return self.query(queries) @ self.document(documents).T


def contrastive_loss(scores: Tensor, positives: Tensor, temperature: float) -> Tensor:
    if scores.ndim != 2 or positives.shape != scores.shape or positives.dtype != torch.bool:
        raise ValueError("Positive mask must be boolean and match the score matrix")
    if (
        not math.isfinite(temperature)
        or temperature <= 0
        or not torch.isfinite(scores).all()
        or not positives.any(dim=1).all()
    ):
        raise ValueError("Finite scores, positive temperature and a positive for every query required")
    logits = scores / temperature
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1)).mean()


class PairRanker(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        output = nn.Linear(hidden, 1)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.network = nn.Sequential(nn.Linear(input_dim * 4 + 1, hidden), nn.GELU(), output)

    def forward(self, query: Tensor, document: Tensor) -> Tensor:
        base = (query * document).sum(dim=-1, keepdim=True)
        features = torch.cat([query, document, query * document, torch.abs(query - document), base], dim=-1)
        return base.squeeze(-1) + self.network(features).squeeze(-1)
