from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
from torch import nn
from torch.optim import Optimizer


class NonFiniteError(FloatingPointError):
    pass


@dataclass
class ClassificationAccumulator:
    loss_sum: float = 0.0
    correct: int = 0
    samples: int = 0

    def update(
        self, logits: torch.Tensor, targets: torch.Tensor, loss_sum: torch.Tensor | float
    ) -> None:
        batch_size = int(targets.shape[0])
        if logits.shape != (batch_size, 10):
            raise AssertionError(
                f"Expected logits [N,10], got {tuple(logits.shape)} for N={batch_size}"
            )
        loss_value = float(loss_sum.detach().cpu()) if isinstance(loss_sum, torch.Tensor) else float(loss_sum)
        if not torch.isfinite(torch.tensor(loss_value)):
            raise NonFiniteError("non-finite accumulated loss")
        self.loss_sum += loss_value
        self.correct += int((logits.argmax(dim=1) == targets).sum().item())
        self.samples += batch_size

    def summary(self) -> dict[str, float | int]:
        if self.samples == 0:
            raise ValueError("no samples accumulated")
        return {
            "loss": self.loss_sum / self.samples,
            "nll": self.loss_sum / self.samples,
            "accuracy": self.correct / self.samples,
            "correct": self.correct,
            "samples": self.samples,
        }


@dataclass(frozen=True)
class OptimizerStateStats:
    tensor_numel: int
    tensor_bytes: int
    scalar_count: int
    tensor_count: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def global_gradient_norm(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    squares = [
        parameter.grad.detach().to(torch.float32).square().sum()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not squares:
        return torch.zeros(())
    return torch.stack(squares).sum().sqrt()


def parameter_l2_norm(model: nn.Module) -> float:
    squares = [
        parameter.detach().to(torch.float32).square().sum()
        for parameter in model.parameters()
    ]
    if not squares:
        return 0.0
    return float(torch.stack(squares).sum().sqrt().cpu())


def optimizer_state_stats(optimizer: Optimizer) -> OptimizerStateStats:
    tensor_numel = 0
    tensor_bytes = 0
    scalar_count = 0
    tensor_count = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                tensor_count += 1
                tensor_numel += value.numel()
                tensor_bytes += value.numel() * value.element_size()
            elif isinstance(value, (int, float, bool)):
                scalar_count += 1
    return OptimizerStateStats(
        tensor_numel=tensor_numel,
        tensor_bytes=tensor_bytes,
        scalar_count=scalar_count,
        tensor_count=tensor_count,
    )


def assert_finite_training_state(
    loss: torch.Tensor,
    model: nn.Module,
    optimizer: Optimizer | None = None,
) -> None:
    if not torch.isfinite(loss).all():
        raise NonFiniteError("loss contains NaN or Inf")
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise NonFiniteError(f"parameter {name} contains NaN or Inf")
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise NonFiniteError(f"gradient {name} contains NaN or Inf")
    if optimizer is not None:
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise NonFiniteError(f"optimizer state {key} contains NaN or Inf")


def json_ready(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value

