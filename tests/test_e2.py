from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from sf_research.access import (
    FormalExperimentAccessDenied,
    assert_formal_e2_allowed,
    file_sha256,
    manifest_digest,
)
from sf_research.config import ExperimentConfig
from sf_research.data import DatasetBundle, SplitRecord
from sf_research.e2 import CONDITION_ORDER, evaluate_checkpoint_conditions
from sf_research.matrix import build_e2_run_plan
from sf_research.models import SmallCNN
from sf_research.reproducibility import seed_everything


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _tiny_bundle() -> DatasetBundle:
    generator = torch.Generator().manual_seed(31)
    train_images = torch.randn(8, 1, 28, 28, generator=generator)
    train_labels = torch.randint(0, 10, (8,), generator=generator)
    validation_images = torch.randn(4, 1, 28, 28, generator=generator)
    validation_labels = torch.randint(0, 10, (4,), generator=generator)
    return DatasetBundle(
        train=TensorDataset(train_images, train_labels),
        validation=TensorDataset(validation_images, validation_labels),
        split=SplitRecord(torch.arange(8), torch.arange(8, 12), split_seed=0),
        mean=(0.0,),
        std=(1.0,),
        source_size=12,
    )


def test_e2_plan_uses_locked_lrs_bn_and_paired_seeds() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "configs/e2_preregistered.json").read_text(encoding="utf-8")
    )
    plan = build_e2_run_plan(payload)
    assert len(plan) == 6
    assert [spec.optimizer for spec in plan] == ["schedulefree"] * 3 + [
        "adamw_constant"
    ] * 3
    assert [spec.seed for spec in plan] == [0, 1, 2, 0, 1, 2]
    assert {spec.learning_rate for spec in plan if spec.optimizer == "schedulefree"} == {
        0.005
    }
    assert {
        spec.learning_rate for spec in plan if spec.optimizer == "adamw_constant"
    } == {0.001}
    assert all(spec.config["use_batchnorm"] is True for spec in plan)


def test_e2_access_requires_valid_lock_and_exact_recipe(tmp_path: Path) -> None:
    implementation = tmp_path / "implementation.py"
    implementation.write_text("registered = True\n", encoding="utf-8")
    artifact = tmp_path / "artifact.json"
    artifact.write_text('{"registered": true}\n', encoding="utf-8")
    lock_path = tmp_path / "results/preregistration/e2.locked.json"
    lock_path.parent.mkdir(parents=True)
    config = ExperimentConfig(
        optimizer="schedulefree", learning_rate=0.005, use_batchnorm=True
    )
    lock = {
        "status": "locked",
        "formal_experiments_authorized": True,
        "test_set_accessed": False,
        "predictions": {"status": "skipped_by_user"},
        "implementation_files_sha256": {
            "implementation.py": file_sha256(implementation)
        },
        "registered_artifacts": {
            "fixture": {"path": "artifact.json", "sha256": file_sha256(artifact)}
        },
        "data": {
            "dataset": "FashionMNIST",
            "train_size": 55000,
            "validation_size": 5000,
            "split_seed": 0,
        },
        "common_protocol": {
            "seeds": [0, 1, 2],
            "epochs": 14,
            "batch_size": 128,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "foreach": False,
            "validation_threshold": 0.9,
            "num_workers": 0,
        },
        "recipes": {
            "schedulefree": {"learning_rate": 0.005, "warmup_steps": 301}
        },
    }
    lock["manifest_sha256"] = manifest_digest(lock)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    assert_formal_e2_allowed(lock_path, config)

    wrong_lr = ExperimentConfig(
        optimizer="schedulefree", learning_rate=0.0025, use_batchnorm=True
    )
    with pytest.raises(FormalExperimentAccessDenied, match="not in E2"):
        assert_formal_e2_allowed(lock_path, wrong_lr)


def test_e2_conditions_share_weights_and_use_all_train_samples(tmp_path: Path) -> None:
    config = ExperimentConfig(
        optimizer="adamw_constant",
        learning_rate=0.001,
        train_size=8,
        validation_size=4,
        epochs=1,
        batch_size=4,
        use_batchnorm=True,
    )
    seed_everything(0)
    model = SmallCNN(use_batchnorm=True)
    model.train()
    with torch.inference_mode():
        for images, _ in torch.utils.data.DataLoader(_tiny_bundle().train, batch_size=4):
            model(images)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "schema_version": 1,
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "config_digest": config.digest,
            "optimizer_mode": "standard",
        },
        checkpoint,
    )
    result = evaluate_checkpoint_conditions(
        run_id="tiny",
        config=config,
        checkpoint_path=checkpoint,
        bundle=_tiny_bundle(),
        device=torch.device("cpu"),
    )
    assert tuple(result["conditions"]) == CONDITION_ORDER
    assert len(
        {condition["parameter_sha256"] for condition in result["conditions"].values()}
    ) == 1
    assert result["conditions"]["naive_recalibration"]["calibration"]["samples"] == 8
    assert result["conditions"]["bn_only_recalibration"]["calibration"]["samples"] == 8
    assert result["conditions"]["naive_recalibration"]["calibration"][
        "dropout_training_during_calibration"
    ] is True
    assert result["conditions"]["bn_only_recalibration"]["calibration"][
        "dropout_training_during_calibration"
    ] is False
    assert result["test_set_accessed"] is False
