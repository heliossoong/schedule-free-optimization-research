#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from sf_research.checkpoint import load_checkpoint, save_checkpoint
from sf_research.config import ExperimentConfig, write_json
from sf_research.device import resolve_device
from sf_research.environment import environment_record
from sf_research.models import SmallCNN, trainable_parameter_count
from sf_research.optimizers import build_optimizer
from sf_research.reproducibility import model_state_hash, seed_everything
from sf_research.training import evaluate, train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic Schedule-Free smoke")
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "smoke_synthetic.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    device = resolve_device(args.device)
    seed_everything(config.seed)

    generator = torch.Generator().manual_seed(config.seed)
    images = torch.randn(config.train_size + config.validation_size, 1, 28, 28, generator=generator)
    labels = (
        (images[:, 0, :14, :14].mean((1, 2)) > 0).to(torch.long)
        + 2 * (images[:, 0, 14:, :14].mean((1, 2)) > 0).to(torch.long)
        + 4 * (images[:, 0, :14, 14:].mean((1, 2)) > 0).to(torch.long)
    ) % 10
    train_dataset = TensorDataset(images[: config.train_size], labels[: config.train_size])
    validation_dataset = TensorDataset(images[config.train_size :], labels[config.train_size :])
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    validation_loader = DataLoader(
        validation_dataset, batch_size=config.batch_size, shuffle=False
    )

    model = SmallCNN(
        use_batchnorm=config.use_batchnorm,
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    ).to(device)
    initial_hash = model_state_hash(model)
    optimizer, scheduler, controller = build_optimizer(model, config)
    history = []
    for epoch in range(config.epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, controller, device, scheduler
        )
        validation_metrics = evaluate(model, validation_loader, device, controller)
        history.append(
            {
                "epoch": epoch + 1,
                "train_y": train_metrics.to_dict(),
                "validation_x": validation_metrics.to_dict(),
            }
        )

    checkpoint_path = PROJECT_ROOT / "results" / "smoke" / "synthetic_checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        controller,
        scheduler,
        epoch=config.epochs,
        metrics=history[-1]["validation_x"],
        sampler_state={"kind": "sequential", "epoch": config.epochs - 1},
        config_digest=config.digest,
    )

    restored_model = SmallCNN(
        use_batchnorm=config.use_batchnorm,
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    ).to(device)
    restored_optimizer, restored_scheduler, restored_controller = build_optimizer(
        restored_model, config
    )
    loaded = load_checkpoint(
        checkpoint_path,
        restored_model,
        restored_optimizer,
        restored_controller,
        restored_scheduler,
        expected_config_digest=config.digest,
        map_location=device,
    )
    restored_metrics = evaluate(
        restored_model, validation_loader, device, restored_controller
    )
    if abs(restored_metrics.loss - history[-1]["validation_x"]["loss"]) > 1e-6:
        raise AssertionError("restored validation loss differs from saved checkpoint")

    result = {
        "status": "passed",
        "smoke": "synthetic_schedulefree",
        "device": str(device),
        "test_set_accessed": False,
        "config": config.to_dict(),
        "config_digest": config.digest,
        "initial_model_sha256": initial_hash,
        "parameter_count": trainable_parameter_count(model),
        "history": history,
        "checkpoint_epoch": loaded.epoch,
        "restored_validation": restored_metrics.to_dict(),
        "environment": environment_record(),
    }
    output = PROJECT_ROOT / "results" / "smoke" / "synthetic_mps.json"
    write_json(output, result)
    print(f"synthetic smoke passed on {device}")
    print(f"result: {output}")
    print(f"validation accuracy: {restored_metrics.accuracy:.4f}")
    print(f"training throughput: {history[-1]['train_y']['samples_per_second']:.2f} samples/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

