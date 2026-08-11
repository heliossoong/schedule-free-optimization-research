#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from sf_research.config import ExperimentConfig, write_json
from sf_research.data import data_protocol_from_bundle, prepare_train_validation_data
from sf_research.models import SmallCNN
from sf_research.reproducibility import (
    EpochPermutationSampler,
    epoch_sampler_base_seed,
    model_state_hash,
    seed_everything,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register FashionMNIST train/validation data and determinism hashes"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pilot_fashionmnist_schedulefree.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    parser.add_argument(
        "--protocol-output",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "preregistration"
        / "fashionmnist_train_validation_protocol.json",
    )
    parser.add_argument(
        "--determinism-output",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "preregistration"
        / "e1_determinism.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    if config.dataset != "FashionMNIST":
        raise ValueError("protocol registration is restricted to FashionMNIST")
    bundle = prepare_train_validation_data(
        dataset_name=config.dataset,
        root=args.data_root,
        train_size=config.train_size,
        validation_size=config.validation_size,
        split_seed=config.split_seed,
        download=True,
    )
    protocol = data_protocol_from_bundle(config.dataset, bundle)
    write_json(args.protocol_output, protocol.to_dict())

    seeds = (0, 1, 2)
    initialization_hashes: dict[str, str] = {}
    batch_order_hashes: dict[str, dict[str, str]] = {}
    for seed in seeds:
        seed_everything(seed)
        model = SmallCNN(
            use_batchnorm=config.use_batchnorm,
            dropout_block=config.dropout_block,
            dropout_head=config.dropout_head,
        )
        initialization_hashes[str(seed)] = model_state_hash(model)
        batch_order_hashes[str(seed)] = {
            str(epoch): EpochPermutationSampler(
                config.train_size,
                base_seed=epoch_sampler_base_seed(seed),
                epoch=epoch,
            ).order_hash
            for epoch in range(config.epochs)
        }
    write_json(
        args.determinism_output,
        {
            "schema_version": 1,
            "config_digest": config.digest,
            "initialization_sha256_by_seed": initialization_hashes,
            "batch_order_sha256_by_seed_epoch": batch_order_hashes,
        },
    )
    print(f"protocol: {args.protocol_output}")
    print(f"train hash: {protocol.train_indices_sha256}")
    print(f"validation hash: {protocol.validation_indices_sha256}")
    print(f"normalization mean: {protocol.normalization_mean}")
    print(f"normalization std: {protocol.normalization_std}")
    print("official test dataset constructed: False")
    return 0


if __name__ == "__main__":
    sys.exit(main())
