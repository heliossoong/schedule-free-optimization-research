from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from .device import synchronize
from .metrics import (
    ClassificationAccumulator,
    assert_finite_training_state,
    global_gradient_norm,
    optimizer_state_stats,
    parameter_l2_norm,
)
from .optimizers import OptimizerModeController


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy: float
    correct: int
    samples: int
    seconds: float
    samples_per_second: float
    max_gradient_l2: float | None = None
    mean_gradient_l2: float | None = None
    parameter_l2: float | None = None
    max_positive_loss_jump: float | None = None
    optimizer_tensor_numel: int | None = None
    optimizer_tensor_bytes: int | None = None
    optimizer_scalar_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optimizer: Optimizer,
    controller: OptimizerModeController,
    device: torch.device,
    scheduler: LRScheduler | None = None,
) -> EpochMetrics:
    model.train()
    controller.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    accumulator = ClassificationAccumulator()
    gradient_norms: list[float] = []
    max_positive_loss_jump = 0.0
    previous_batch_loss: float | None = None

    synchronize(device)
    started = time.perf_counter()
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss_sum = criterion(logits, targets)
        loss = loss_sum / targets.shape[0]
        assert_finite_training_state(loss, model)
        loss.backward()
        gradient_norm = global_gradient_norm(model.parameters())
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("global gradient norm is non-finite")
        gradient_norms.append(float(gradient_norm.detach().cpu()))
        assert_finite_training_state(loss, model)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        assert_finite_training_state(loss, model, optimizer)

        current_batch_loss = float(loss.detach().cpu())
        if previous_batch_loss is not None:
            max_positive_loss_jump = max(
                max_positive_loss_jump, current_batch_loss - previous_batch_loss
            )
        previous_batch_loss = current_batch_loss
        accumulator.update(logits.detach(), targets, loss_sum.detach())

    synchronize(device)
    seconds = time.perf_counter() - started
    summary = accumulator.summary()
    state_stats = optimizer_state_stats(optimizer)
    return EpochMetrics(
        loss=float(summary["loss"]),
        accuracy=float(summary["accuracy"]),
        correct=int(summary["correct"]),
        samples=int(summary["samples"]),
        seconds=seconds,
        samples_per_second=int(summary["samples"]) / seconds,
        max_gradient_l2=max(gradient_norms),
        mean_gradient_l2=sum(gradient_norms) / len(gradient_norms),
        parameter_l2=parameter_l2_norm(model),
        max_positive_loss_jump=max_positive_loss_jump,
        optimizer_tensor_numel=state_stats.tensor_numel,
        optimizer_tensor_bytes=state_stats.tensor_bytes,
        optimizer_scalar_count=state_stats.scalar_count,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    controller: OptimizerModeController | None = None,
) -> EpochMetrics:
    if controller is not None:
        controller.eval()
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    accumulator = ClassificationAccumulator()
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss_sum = criterion(logits, targets)
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("evaluation loss is non-finite")
            accumulator.update(logits, targets, loss_sum)
    synchronize(device)
    seconds = time.perf_counter() - started
    summary = accumulator.summary()
    return EpochMetrics(
        loss=float(summary["loss"]),
        accuracy=float(summary["accuracy"]),
        correct=int(summary["correct"]),
        samples=int(summary["samples"]),
        seconds=seconds,
        samples_per_second=int(summary["samples"]) / seconds,
        parameter_l2=parameter_l2_norm(model),
    )


def checkpoint_is_better(
    candidate_accuracy: float,
    candidate_nll: float,
    candidate_epoch: int,
    incumbent_accuracy: float | None,
    incumbent_nll: float | None,
    incumbent_epoch: int | None,
) -> bool:
    if incumbent_accuracy is None or incumbent_nll is None or incumbent_epoch is None:
        return True
    return (candidate_accuracy, -candidate_nll, -candidate_epoch) > (
        incumbent_accuracy,
        -incumbent_nll,
        -incumbent_epoch,
    )

