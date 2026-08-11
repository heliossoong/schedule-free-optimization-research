#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from sf_research.batchnorm import recalibrate_batchnorm
from sf_research.config import ExperimentConfig, write_json
from sf_research.device import resolve_device
from sf_research.models import SmallCNN
from sf_research.optimizers import build_optimizer
from sf_research.reproducibility import clone_state_dict_cpu, parameter_hash, seed_everything
from sf_research.training import evaluate, train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    device = resolve_device("mps")
    seed_everything(41)
    generator = torch.Generator().manual_seed(41)
    train_images = torch.randn(128, 1, 28, 28, generator=generator)
    train_labels = torch.randint(0, 10, (128,), generator=generator)
    validation_images = torch.randn(32, 1, 28, 28, generator=generator)
    validation_labels = torch.randint(0, 10, (32,), generator=generator)
    train_loader = DataLoader(
        TensorDataset(train_images, train_labels), batch_size=32, shuffle=False
    )
    validation_loader = DataLoader(
        TensorDataset(validation_images, validation_labels), batch_size=16, shuffle=False
    )
    config = ExperimentConfig(
        dataset="FashionMNIST",
        optimizer="schedulefree",
        learning_rate=0.005,
        seed=41,
        train_size=128,
        validation_size=32,
        epochs=2,
        batch_size=32,
        use_batchnorm=True,
    )
    model = SmallCNN(use_batchnorm=True).to(device)
    optimizer, scheduler, controller = build_optimizer(model, config)
    training = train_one_epoch(
        model, train_loader, optimizer, controller, device, scheduler
    )
    direct = evaluate(model, validation_loader, device, controller)
    state = clone_state_dict_cpu(model.state_dict())
    condition_results = {}
    reference_hash = parameter_hash(model)
    for mode in ("naive_recalibration", "bn_only_recalibration"):
        clone = SmallCNN(use_batchnorm=True).to(device)
        clone.load_state_dict(state)
        result = recalibrate_batchnorm(clone, train_loader, device, mode)
        if result.parameter_hash_after != reference_hash:
            raise AssertionError("MPS E2 smoke changed trainable parameters")
        condition_results[mode] = {
            "calibration": result.to_dict(),
            "validation": evaluate(clone, validation_loader, device).to_dict(),
        }
    if condition_results["naive_recalibration"]["calibration"][
        "dropout_training_during_calibration"
    ] is not True:
        raise AssertionError("naive E2 smoke did not activate Dropout")
    if condition_results["bn_only_recalibration"]["calibration"][
        "dropout_training_during_calibration"
    ] is not False:
        raise AssertionError("BN-only E2 smoke activated Dropout")
    output = {
        "schema_version": 1,
        "status": "passed",
        "device": str(device),
        "test_set_accessed": False,
        "input_shape": [32, 1, 28, 28],
        "output_shape": [32, 10],
        "training": training.to_dict(),
        "direct_validation": direct.to_dict(),
        "conditions": condition_results,
    }
    path = PROJECT_ROOT / "results/smoke/e2_bn_calibration_mps.json"
    write_json(path, output)
    print(f"E2 MPS preflight passed: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
