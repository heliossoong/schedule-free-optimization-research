from __future__ import annotations

import torch

from sf_research.config import ExperimentConfig
from sf_research.metrics import ClassificationAccumulator, parameter_l2_norm
from sf_research.models import SmallCNN, trainable_parameter_count
from sf_research.training import checkpoint_is_better


def test_registered_e1_step_counts_and_warmup() -> None:
    config = ExperimentConfig(optimizer="schedulefree")
    assert config.steps_per_epoch == 430
    assert config.total_steps == 6020
    assert config.warmup_steps == 301
    assert ExperimentConfig(optimizer="adamw_constant").warmup_steps == 0


def test_small_cnn_shapes_and_finite_values() -> None:
    for use_batchnorm in (False, True):
        model = SmallCNN(use_batchnorm=use_batchnorm)
        inputs = torch.randn(7, 1, 28, 28)
        logits = model(inputs)
        assert logits.shape == (7, 10)
        assert torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(
            logits, torch.randint(0, 10, (7,))
        )
        loss.backward()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        assert trainable_parameter_count(model) > 400_000
        assert parameter_l2_norm(model) > 0


def test_small_cnn_rejects_wrong_shape() -> None:
    model = SmallCNN()
    try:
        model(torch.randn(2, 28, 28))
    except AssertionError as error:
        assert "[N,1,28,28]" in str(error)
    else:
        raise AssertionError("wrong input shape was accepted")


def test_sample_weighted_loss_for_unequal_batches() -> None:
    accumulator = ClassificationAccumulator()
    logits_a = torch.zeros(3, 10)
    logits_b = torch.zeros(1, 10)
    targets_a = torch.zeros(3, dtype=torch.long)
    targets_b = torch.zeros(1, dtype=torch.long)
    accumulator.update(logits_a, targets_a, loss_sum=6.0)
    accumulator.update(logits_b, targets_b, loss_sum=10.0)
    summary = accumulator.summary()
    assert summary["samples"] == 4
    assert summary["loss"] == 4.0
    assert summary["loss"] != 6.0


def test_checkpoint_tie_breaking_is_lexicographic() -> None:
    assert checkpoint_is_better(0.91, 0.25, 3, 0.90, 0.20, 2)
    assert checkpoint_is_better(0.91, 0.20, 3, 0.91, 0.25, 2)
    assert checkpoint_is_better(0.91, 0.20, 2, 0.91, 0.20, 3)
    assert not checkpoint_is_better(0.90, 0.10, 1, 0.91, 0.50, 4)

