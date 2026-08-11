from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from sf_research.config import ExperimentConfig
from sf_research.data import DatasetBundle, SplitRecord
from sf_research.experiment import run_train_validation_experiment


def tiny_bundle() -> DatasetBundle:
    generator = torch.Generator().manual_seed(19)
    train_images = torch.randn(8, 1, 28, 28, generator=generator)
    train_labels = torch.arange(8) % 2
    validation_images = torch.randn(4, 1, 28, 28, generator=generator)
    validation_labels = torch.arange(4) % 2
    return DatasetBundle(
        train=TensorDataset(train_images, train_labels),
        validation=TensorDataset(validation_images, validation_labels),
        split=SplitRecord(torch.arange(8), torch.arange(8, 12), split_seed=0),
        mean=(0.0,),
        std=(1.0,),
        source_size=12,
    )


def test_pilot_runner_is_non_selectable_and_resumable(tmp_path: Path) -> None:
    config = ExperimentConfig(
        dataset="MNIST",
        optimizer="adamw_constant",
        learning_rate=0.001,
        train_size=8,
        validation_size=4,
        epochs=2,
        batch_size=3,
        dropout_block=0.0,
        dropout_head=0.0,
    )
    output = tmp_path / "result.json"
    checkpoint_dir = tmp_path / "checkpoints"
    first = run_train_validation_experiment(
        config,
        tiny_bundle(),
        torch.device("cpu"),
        output,
        checkpoint_dir,
        run_kind="pilot",
        max_epochs=1,
    )
    assert first["status"] == "completed"
    assert first["selectable_for_e1"] is False
    assert first["epochs"][0]["train_y"]["samples"] == 8
    assert first["epochs"][0]["validation_x"]["samples"] == 4
    assert (checkpoint_dir / "latest.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()

    # Simulate interruption after result JSON commit but before pending checkpoint promotion.
    (checkpoint_dir / "latest.pt").replace(checkpoint_dir / "latest.pending.pt")
    resumed = run_train_validation_experiment(
        config,
        tiny_bundle(),
        torch.device("cpu"),
        output,
        checkpoint_dir,
        run_kind="pilot",
        max_epochs=2,
        resume=True,
    )
    assert resumed["completed_epochs"] == 2
    assert len(resumed["epoch_batch_order_sha256"]) == 2


def test_formal_runner_rejects_truncated_epoch_budget(tmp_path: Path) -> None:
    config = ExperimentConfig(
        dataset="MNIST",
        optimizer="adamw_constant",
        train_size=8,
        validation_size=4,
        epochs=2,
        batch_size=4,
    )
    try:
        run_train_validation_experiment(
            config,
            tiny_bundle(),
            torch.device("cpu"),
            tmp_path / "result.json",
            tmp_path / "checkpoints",
            run_kind="formal",
            max_epochs=1,
        )
    except ValueError as error:
        assert "full registered epoch budget" in str(error)
    else:
        raise AssertionError("truncated formal run was accepted")


def test_formal_runner_requires_locked_hash_registration(tmp_path: Path) -> None:
    config = ExperimentConfig(
        dataset="MNIST",
        optimizer="adamw_constant",
        train_size=8,
        validation_size=4,
        epochs=1,
        batch_size=4,
    )
    try:
        run_train_validation_experiment(
            config,
            tiny_bundle(),
            torch.device("cpu"),
            tmp_path / "result.json",
            tmp_path / "checkpoints",
            run_kind="formal",
        )
    except ValueError as error:
        assert "locked data/init/batch hash" in str(error)
    else:
        raise AssertionError("formal run started without locked hash registration")
