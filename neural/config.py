"""Strict, bounded configurations for feature preparation, training and evaluation."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    dimension: int = Field(default=64, ge=2, le=1024, strict=True)
    hidden: list[int] = Field(default_factory=lambda: [128])
    normalize: bool = True
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    batch_size: int = Field(default=32, ge=2, le=256, strict=True)
    negatives: int = Field(default=4, ge=1, le=32, strict=True)
    epochs: int = Field(default=25, ge=1, le=200, strict=True)
    patience: int = Field(default=5, ge=1, strict=True)
    temperature: float = Field(default=0.1, gt=0, le=10)
    weight_decay: float = Field(default=0.01, ge=0)

    @model_validator(mode="after")
    def validate_layers(self):
        if len(self.hidden) > 4 or any(type(n) is not int or not 1 <= n <= 2048 for n in self.hidden):
            raise ValueError("Hidden layers must contain at most four positive widths <=2048")
        return self


class NeuralConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    features: str = "artifacts/neural/scifact-features"
    seed: int = Field(default=42, ge=0, strict=True)
    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = Field(default=1, ge=1, le=16, strict=True)
    ks: list[int] = Field(default_factory=lambda: [5, 10, 20])
    repeats: int = Field(default=3, ge=1, le=100, strict=True)
    warmup: int = Field(default=1, ge=0, le=20, strict=True)
    training: list[TrainSpec] = Field(min_length=1, max_length=12)
    hnsw_m: list[int] = Field(default_factory=lambda: [8, 16])
    ef_construction: int = Field(default=100, ge=1)
    ef_search: list[int] = Field(default_factory=lambda: [16, 64])
    candidate_pools: list[int] = Field(default_factory=lambda: [20, 50])
    ranker_epochs: int = Field(default=20, ge=1, le=100)
    ranker_hidden: int = Field(default=64, ge=1, le=512)
    ranker_learning_rate: float = Field(default=0.001, gt=0, le=1)

    @model_validator(mode="after")
    def validate_experiment(self):
        if len({s.name for s in self.training}) != len(self.training):
            raise ValueError("Training configuration names must be unique")
        for values, lower, upper in [
            (self.ks, 1, 100),
            (self.hnsw_m, 2, 128),
            (self.ef_search, 1, 1024),
            (self.candidate_pools, max(self.ks, default=1), 1000),
        ]:
            if (
                not values
                or len(set(values)) != len(values)
                or any(type(n) is not int or not lower <= n <= upper for n in values)
            ):
                raise ValueError("Invalid, empty or duplicate evaluation/index settings")
        return self


def load_config(path: Path) -> NeuralConfig:
    return NeuralConfig.model_validate(yaml.safe_load(path.read_text()))
