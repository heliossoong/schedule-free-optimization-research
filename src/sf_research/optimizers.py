from __future__ import annotations

import math
from typing import Any

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from .config import ExperimentConfig


class OptimizerModeController:
    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer

    @property
    def is_schedule_free(self) -> bool:
        return any("train_mode" in group for group in self.optimizer.param_groups)

    @property
    def mode(self) -> str:
        if not self.is_schedule_free:
            return "standard"
        return "train" if all(bool(g["train_mode"]) for g in self.optimizer.param_groups) else "eval"

    def train(self) -> None:
        method = getattr(self.optimizer, "train", None)
        if callable(method):
            method()
        if self.is_schedule_free and self.mode != "train":
            raise RuntimeError("Schedule-Free optimizer failed to enter train mode")

    def eval(self) -> None:
        method = getattr(self.optimizer, "eval", None)
        if callable(method):
            method()
        if self.is_schedule_free and self.mode != "eval":
            raise RuntimeError("Schedule-Free optimizer failed to enter eval mode")


def warmup_cosine_multiplier(
    step_index: int, warmup_steps: int, total_steps: int
) -> float:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if step_index < warmup_steps:
        return (step_index + 1) / max(1, warmup_steps)
    cosine_steps = total_steps - warmup_steps
    progress = min(max((step_index - warmup_steps) / cosine_steps, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: torch.nn.Module, config: ExperimentConfig
) -> tuple[Optimizer, LRScheduler | None, OptimizerModeController]:
    config.validate()
    common: dict[str, Any] = {
        "lr": config.learning_rate,
        "betas": (config.beta1, config.beta2),
        "eps": config.eps,
        "weight_decay": config.weight_decay,
        "foreach": config.foreach,
    }
    scheduler: LRScheduler | None = None
    if config.optimizer in {"adamw_constant", "adamw_cosine"}:
        optimizer: Optimizer = torch.optim.AdamW(model.parameters(), **common)
        if config.optimizer == "adamw_cosine":
            scheduler = LambdaLR(
                optimizer,
                lr_lambda=lambda step: warmup_cosine_multiplier(
                    step, config.warmup_steps, config.total_steps
                ),
            )
    elif config.optimizer == "schedulefree":
        import schedulefree

        optimizer = schedulefree.AdamWScheduleFree(
            model.parameters(),
            warmup_steps=config.warmup_steps,
            inner_momentum=0.0,
            **common,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.optimizer}")
    return optimizer, scheduler, OptimizerModeController(optimizer)

