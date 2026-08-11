#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from sf_research.access import assert_formal_e1_allowed
from sf_research.config import ExperimentConfig
from sf_research.data import DataProtocolRecord, prepare_data_from_protocol
from sf_research.device import resolve_device
from sf_research.experiment import run_train_validation_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one guarded train/validation experiment")
    parser.add_argument("--run-kind", required=True, choices=("pilot", "formal"))
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "preregistration"
        / "fashionmnist_train_validation_protocol.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "e1_preregistered.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    if args.run_kind == "formal":
        assert_formal_e1_allowed(args.manifest, args.matrix_config, config)
    elif args.max_epochs is None or args.max_epochs >= config.epochs:
        raise ValueError("pilot must use --max-epochs below the registered epoch budget")

    protocol = DataProtocolRecord.from_json(args.protocol)
    data_started = time.perf_counter()
    bundle = prepare_data_from_protocol(protocol, args.data_root, download=False)
    data_seconds = time.perf_counter() - data_started
    device = resolve_device(args.device)
    result = run_train_validation_experiment(
        config,
        bundle,
        device,
        args.output,
        args.checkpoint_dir,
        run_kind=args.run_kind,
        max_epochs=args.max_epochs,
        resume=args.resume,
    )
    print(f"status: {result['status']}")
    print(f"run kind: {result['run_kind']} (E1 selectable: {result['selectable_for_e1']})")
    print(f"data reconstruction: {data_seconds:.3f} s")
    print(f"training throughput: {result['epochs'][-1]['train_y']['samples_per_second']:.2f} samples/s")
    print(f"validation accuracy: {result['epochs'][-1]['validation_x']['accuracy']:.4f}")
    print(f"result: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
