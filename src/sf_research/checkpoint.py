from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from .optimizers import OptimizerModeController
from .reproducibility import capture_torch_rng_state, restore_torch_rng_state


@dataclass(frozen=True)
class LoadedCheckpoint:
    epoch: int
    metrics: dict[str, Any]
    sampler_state: dict[str, Any]
    config_digest: str


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    controller: OptimizerModeController,
    scheduler: LRScheduler | None,
    epoch: int,
    metrics: Mapping[str, Any],
    sampler_state: Mapping[str, Any],
    config_digest: str,
) -> None:
    controller.eval()
    if controller.is_schedule_free and controller.mode != "eval":
        raise RuntimeError("Schedule-Free checkpoint must be saved at x/eval point")
    payload = {
        "schema_version": 1,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "metrics": dict(metrics),
        "sampler_state": dict(sampler_state),
        "config_digest": config_digest,
        "torch_rng_state": capture_torch_rng_state(),
        "optimizer_mode": controller.mode,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    controller: OptimizerModeController,
    scheduler: LRScheduler | None,
    expected_config_digest: str,
    map_location: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema")
    if payload["config_digest"] != expected_config_digest:
        raise ValueError("checkpoint config digest does not match current experiment")
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if controller.is_schedule_free and controller.mode != "eval":
        raise ValueError("loaded Schedule-Free checkpoint is not at x/eval point")
    restore_torch_rng_state(payload["torch_rng_state"])
    return LoadedCheckpoint(
        epoch=int(payload["epoch"]),
        metrics=dict(payload["metrics"]),
        sampler_state=dict(payload["sampler_state"]),
        config_digest=str(payload["config_digest"]),
    )
