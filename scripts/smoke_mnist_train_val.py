#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from sf_research.checkpoint import save_checkpoint
from sf_research.config import ExperimentConfig, write_json
from sf_research.data import (
    make_epoch_loader,
    make_evaluation_loader,
    prepare_train_validation_data,
)
from sf_research.device import resolve_device
from sf_research.environment import environment_record
from sf_research.models import SmallCNN, trainable_parameter_count
from sf_research.optimizers import build_optimizer
from sf_research.reproducibility import model_state_hash, seed_everything
from sf_research.training import evaluate, train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MNIST training-split-only Schedule-Free smoke"
    )
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "smoke_mnist_train_val.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    if config.dataset != "MNIST":
        raise ValueError("This smoke is intentionally restricted to MNIST train=True")
    device = resolve_device(args.device)
    seed_everything(config.seed)
    bundle = prepare_train_validation_data(
        dataset_name="MNIST",
        root=args.data_root,
        train_size=config.train_size,
        validation_size=config.validation_size,
        split_seed=config.split_seed,
        download=True,
    )
    train_loader, sampler = make_epoch_loader(
        bundle.train,
        config.batch_size,
        seed=config.seed,
        epoch=0,
        num_workers=config.num_workers,
    )
    train_eval_loader = make_evaluation_loader(bundle.train, config.batch_size)
    validation_loader = make_evaluation_loader(bundle.validation, config.batch_size)

    model = SmallCNN(
        use_batchnorm=config.use_batchnorm,
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    ).to(device)
    initial_hash = model_state_hash(model)
    optimizer, scheduler, controller = build_optimizer(model, config)
    train_metrics = train_one_epoch(
        model, train_loader, optimizer, controller, device, scheduler
    )
    train_eval_metrics = evaluate(model, train_eval_loader, device, controller)
    validation_metrics = evaluate(model, validation_loader, device, controller)
    checkpoint_path = PROJECT_ROOT / "results" / "smoke" / "mnist_checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        controller,
        scheduler,
        epoch=1,
        metrics=validation_metrics.to_dict(),
        sampler_state=sampler.state_dict(),
        config_digest=config.digest,
    )

    result = {
        "status": "passed",
        "smoke": "mnist_official_training_split_only",
        "device": str(device),
        "official_dataset_constructor": "MNIST(train=True)",
        "test_dataset_constructed": False,
        "test_set_accessed": False,
        "source_training_size": bundle.source_size,
        "train_size": len(bundle.train),
        "validation_size": len(bundle.validation),
        "split_seed": config.split_seed,
        "train_indices_sha256": bundle.split.train_hash,
        "validation_indices_sha256": bundle.split.validation_hash,
        "batch_order_sha256": sampler.order_hash,
        "normalization": {"mean": bundle.mean, "std": bundle.std, "source": "smoke-train-only"},
        "initial_model_sha256": initial_hash,
        "parameter_count": trainable_parameter_count(model),
        "config": config.to_dict(),
        "config_digest": config.digest,
        "train_y": train_metrics.to_dict(),
        "train_eval_x": train_eval_metrics.to_dict(),
        "validation_x": validation_metrics.to_dict(),
        "train_validation_accuracy_gap": train_eval_metrics.accuracy
        - validation_metrics.accuracy,
        "checkpoint": str(checkpoint_path),
        "environment": environment_record(),
    }
    output = PROJECT_ROOT / "results" / "smoke" / "mnist_train_validation.json"
    write_json(output, result)
    print(f"MNIST train/validation smoke passed on {device}")
    print("official test dataset constructed: False")
    print(f"validation accuracy: {validation_metrics.accuracy:.4f}")
    print(f"training throughput: {train_metrics.samples_per_second:.2f} samples/s")
    print(f"result: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

