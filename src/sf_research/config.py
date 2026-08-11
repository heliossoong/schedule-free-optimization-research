from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Literal


OptimizerName = Literal["adamw_constant", "adamw_cosine", "schedulefree"]


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "FashionMNIST"
    optimizer: OptimizerName = "schedulefree"
    learning_rate: float = 0.0025
    seed: int = 0
    split_seed: int = 0
    train_size: int = 55_000
    validation_size: int = 5_000
    epochs: int = 14
    batch_size: int = 128
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    validation_threshold: float = 0.90
    warmup_fraction: float = 0.05
    use_batchnorm: bool = False
    dropout_block: float = 0.10
    dropout_head: float = 0.30
    foreach: bool = False
    num_workers: int = 0

    def validate(self) -> None:
        if self.optimizer not in {
            "adamw_constant",
            "adamw_cosine",
            "schedulefree",
        }:
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")
        if self.dataset not in {"MNIST", "FashionMNIST"}:
            raise ValueError(f"Unsupported dataset: {self.dataset}")
        if self.train_size <= 0 or self.validation_size <= 0:
            raise ValueError("train_size and validation_size must be positive")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if not 0 < self.validation_threshold <= 1:
            raise ValueError("validation_threshold must be in (0, 1]")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0, 1)")
        if not 0 <= self.dropout_block < 1 or not 0 <= self.dropout_head < 1:
            raise ValueError("dropout probabilities must be in [0, 1)")

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(self.train_size / self.batch_size)

    @property
    def total_steps(self) -> int:
        return self.steps_per_epoch * self.epochs

    @property
    def warmup_steps(self) -> int:
        if self.optimizer == "adamw_constant":
            return 0
        return math.ceil(self.total_steps * self.warmup_fraction)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steps_per_epoch"] = self.steps_per_epoch
        payload["total_steps"] = self.total_steps
        payload["warmup_steps"] = self.warmup_steps
        return payload

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = set(cls.__dataclass_fields__)
        config = cls(**{key: value for key, value in payload.items() if key in allowed})
        config.validate()
        return config


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
