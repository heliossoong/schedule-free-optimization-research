from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from sf_research.checkpoint import load_checkpoint, save_checkpoint
from sf_research.config import ExperimentConfig
from sf_research.optimizers import (
    build_optimizer,
    warmup_cosine_multiplier,
)
from sf_research.reproducibility import seed_everything


def schedulefree_config() -> ExperimentConfig:
    return ExperimentConfig(
        dataset="MNIST",
        optimizer="schedulefree",
        learning_rate=0.01,
        train_size=4,
        validation_size=2,
        epochs=2,
        batch_size=2,
        warmup_fraction=0.25,
        foreach=False,
    )


def one_step(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()


def test_schedulefree_rejects_step_without_train_mode() -> None:
    model = nn.Linear(3, 1)
    optimizer, _, controller = build_optimizer(model, schedulefree_config())
    assert controller.mode == "eval"
    x = torch.randn(2, 3)
    y = torch.randn(2, 1)
    optimizer.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(model(x), y).backward()
    try:
        optimizer.step()
    except Exception as error:
        assert "train mode" in str(error)
    else:
        raise AssertionError("Schedule-Free step succeeded outside train mode")


def test_warmup_cosine_endpoints() -> None:
    assert warmup_cosine_multiplier(0, 2, 10) == 0.5
    assert warmup_cosine_multiplier(1, 2, 10) == 1.0
    assert warmup_cosine_multiplier(2, 2, 10) == 1.0
    assert 0 < warmup_cosine_multiplier(9, 2, 10) < 0.1
    assert warmup_cosine_multiplier(10, 2, 10) == 0.0


def test_schedulefree_checkpoint_resume_matches_uninterrupted(tmp_path: Path) -> None:
    seed_everything(7)
    config = schedulefree_config()
    x1 = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    y1 = torch.tensor([[1.0], [-1.0]])
    x2 = torch.tensor([[-1.0, 1.0, 0.0], [2.0, 0.0, -0.5]])
    y2 = torch.tensor([[0.5], [1.5]])

    continuous_model = nn.Linear(3, 1)
    continuous_optimizer, continuous_scheduler, continuous_controller = build_optimizer(
        continuous_model, config
    )
    continuous_controller.train()
    one_step(continuous_model, continuous_optimizer, x1, y1)
    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(
        checkpoint,
        continuous_model,
        continuous_optimizer,
        continuous_controller,
        continuous_scheduler,
        epoch=1,
        metrics={"validation_accuracy": 0.5},
        sampler_state={"epoch": 0},
        config_digest=config.digest,
    )

    resumed_model = nn.Linear(3, 1)
    resumed_optimizer, resumed_scheduler, resumed_controller = build_optimizer(
        resumed_model, config
    )
    loaded = load_checkpoint(
        checkpoint,
        resumed_model,
        resumed_optimizer,
        resumed_controller,
        resumed_scheduler,
        expected_config_digest=config.digest,
    )
    assert loaded.epoch == 1
    assert resumed_controller.mode == "eval"

    continuous_controller.train()
    resumed_controller.train()
    one_step(continuous_model, continuous_optimizer, x2, y2)
    one_step(resumed_model, resumed_optimizer, x2, y2)
    continuous_controller.eval()
    resumed_controller.eval()
    for left, right in zip(continuous_model.parameters(), resumed_model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=1e-7)


def test_cosine_scheduler_checkpoint_restores_learning_rate_and_trajectory(
    tmp_path: Path,
) -> None:
    seed_everything(9)
    config = ExperimentConfig(
        dataset="MNIST",
        optimizer="adamw_cosine",
        learning_rate=0.01,
        train_size=4,
        validation_size=2,
        epochs=2,
        batch_size=2,
        warmup_fraction=0.25,
    )
    x1 = torch.tensor([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]])
    y1 = torch.tensor([[0.5], [-1.0]])
    x2 = torch.tensor([[2.0, 1.0, -1.0], [-0.5, 0.5, 1.5]])
    y2 = torch.tensor([[1.0], [0.25]])
    continuous_model = nn.Linear(3, 1)
    optimizer, scheduler, controller = build_optimizer(continuous_model, config)
    assert scheduler is not None
    one_step(continuous_model, optimizer, x1, y1)
    scheduler.step()
    checkpoint = tmp_path / "cosine.pt"
    save_checkpoint(
        checkpoint,
        continuous_model,
        optimizer,
        controller,
        scheduler,
        epoch=1,
        metrics={},
        sampler_state={"epoch": 0},
        config_digest=config.digest,
    )

    resumed_model = nn.Linear(3, 1)
    resumed_optimizer, resumed_scheduler, resumed_controller = build_optimizer(
        resumed_model, config
    )
    assert resumed_scheduler is not None
    load_checkpoint(
        checkpoint,
        resumed_model,
        resumed_optimizer,
        resumed_controller,
        resumed_scheduler,
        expected_config_digest=config.digest,
    )
    assert resumed_scheduler.last_epoch == scheduler.last_epoch
    assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    one_step(continuous_model, optimizer, x2, y2)
    scheduler.step()
    one_step(resumed_model, resumed_optimizer, x2, y2)
    resumed_scheduler.step()
    for left, right in zip(continuous_model.parameters(), resumed_model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=1e-7)
    assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
