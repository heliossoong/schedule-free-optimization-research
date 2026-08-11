#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

from sf_research.access import file_sha256
from sf_research.batchnorm import batchnorm_buffer_hash, recalibrate_batchnorm
from sf_research.config import ExperimentConfig, write_json
from sf_research.data import (
    DataProtocolRecord,
    make_evaluation_loader,
    prepare_data_from_protocol,
)
from sf_research.device import resolve_device
from sf_research.final_test import (
    aggregate_final_test_rows,
    assert_final_test_allowed,
    make_fashionmnist_test_loader,
)
from sf_research.models import SmallCNN
from sf_research.reproducibility import clone_state_dict_cpu, parameter_hash, seed_everything
from sf_research.training import evaluate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consume the locked FashionMNIST test once")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/final_test.locked.json",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/final_test_plan.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT
        / "results/preregistration/fashionmnist_train_validation_protocol.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    return parser.parse_args()


def _load_model(spec: dict[str, Any], device: torch.device) -> tuple[SmallCNN, dict]:
    checkpoint_path = PROJECT_ROOT / spec["checkpoint"]
    if file_sha256(checkpoint_path) != spec["checkpoint_sha256"]:
        raise ValueError(f"checkpoint differs before test: {spec['evaluation_id']}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        payload.get("schema_version") != 1
        or payload.get("config_digest") != spec["config_digest"]
        or payload.get("optimizer_mode") != spec["expected_optimizer_mode"]
        or int(payload.get("epoch", -1)) != int(spec["checkpoint_epoch"])
    ):
        raise ValueError(f"checkpoint metadata differs: {spec['evaluation_id']}")
    config = ExperimentConfig(
        **{
            key: value
            for key, value in spec["config"].items()
            if key in ExperimentConfig.__dataclass_fields__
        }
    )
    model = SmallCNN(
        use_batchnorm=spec["use_batchnorm"],
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    )
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device), payload


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("silent MPS fallback is forbidden")
    consumption_path = PROJECT_ROOT / "results/final_test/consumption.json"
    permit = assert_final_test_allowed(
        args.manifest,
        args.plan,
        consumption_path,
        allow_test=args.allow_test,
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    protocol = DataProtocolRecord.from_json(args.protocol)
    bundle = prepare_data_from_protocol(protocol, args.data_root, download=False)
    device = resolve_device(args.device)
    calibration_loader = make_evaluation_loader(
        bundle.train, plan["batch_size"], plan["num_workers"]
    )

    prepared: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = []
    for spec in plan["evaluations"]:
        if spec["condition"] == "bn_only_recalibration":
            seed_everything(int(spec["calibration_seed"]))
        model, _ = _load_model(spec, device)
        if spec["expected_parameter_sha256"] is not None:
            if parameter_hash(model) != spec["expected_parameter_sha256"]:
                raise ValueError(f"parameter hash differs: {spec['evaluation_id']}")
        if spec["condition"] == "bn_only_recalibration":
            calibration = recalibrate_batchnorm(
                model, calibration_loader, device, "bn_only_recalibration"
            )
            if (
                calibration.samples != 55_000
                or calibration.dropout_training_during_calibration is not False
                or calibration.bn_buffer_hash != spec["expected_bn_buffer_sha256"]
            ):
                raise ValueError(f"BN-only calibration differs: {spec['evaluation_id']}")
        elif spec["expected_bn_buffer_sha256"] is not None:
            if batchnorm_buffer_hash(model) != spec["expected_bn_buffer_sha256"]:
                raise ValueError(f"direct BN hash differs: {spec['evaluation_id']}")
        prepared.append((spec, clone_state_dict_cpu(model.cpu().state_dict())))
    if len(prepared) != 21:
        raise AssertionError("pre-test preparation did not produce 21 frozen models")

    consumption = {
        "schema_version": 1,
        "status": "authorized_models_prepared",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "authorization_manifest_sha256": permit.manifest_sha256,
        "final_test_plan_sha256": permit.plan_sha256,
        "prepared_model_count": len(prepared),
        "test_dataset_constructed": False,
        "test_set_accessed": False,
        "test_results_used_for_selection": False,
    }
    write_json(consumption_path, consumption)
    try:
        test_loader = make_fashionmnist_test_loader(
            permit,
            data_root=args.data_root,
            mean=protocol.normalization_mean,
            std=protocol.normalization_std,
            batch_size=plan["batch_size"],
            num_workers=plan["num_workers"],
        )
        consumption["status"] = "test_constructed_evaluating"
        consumption["test_dataset_constructed"] = True
        consumption["test_set_accessed"] = True
        write_json(consumption_path, consumption)

        rows: list[dict[str, Any]] = []
        partial_path = PROJECT_ROOT / "results/final_test/results.partial.json"
        for index, (spec, state) in enumerate(prepared, start=1):
            config = ExperimentConfig(
                **{
                    key: value
                    for key, value in spec["config"].items()
                    if key in ExperimentConfig.__dataclass_fields__
                }
            )
            model = SmallCNN(
                use_batchnorm=spec["use_batchnorm"],
                dropout_block=config.dropout_block,
                dropout_head=config.dropout_head,
            )
            model.load_state_dict(state)
            metrics = evaluate(model.to(device), test_loader, device)
            if metrics.samples != 10_000:
                raise ValueError("final test evaluation did not consume 10,000 samples")
            rows.append(
                {
                    "evaluation_id": spec["evaluation_id"],
                    "experiment": spec["experiment"],
                    "optimizer": spec["optimizer"],
                    "condition": spec["condition"],
                    "learning_rate": spec["learning_rate"],
                    "seed": spec["seed"],
                    "checkpoint_epoch": spec["checkpoint_epoch"],
                    "test_accuracy": metrics.accuracy,
                    "test_nll": metrics.loss,
                    "test_samples": metrics.samples,
                    "evaluation_seconds": metrics.seconds,
                }
            )
            write_json(
                partial_path,
                {
                    "schema_version": 1,
                    "status": "running" if index < len(prepared) else "completed",
                    "test_set_accessed": True,
                    "completed_evaluations": index,
                    "total_evaluations": len(prepared),
                    "rows": rows,
                },
            )
        summaries = aggregate_final_test_rows(rows)
        result = {
            "schema_version": 1,
            "status": "completed",
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "test_set_accessed": True,
            "test_results_used_for_selection": False,
            "selection_changed_after_test": False,
            "authorization_manifest_sha256": permit.manifest_sha256,
            "final_test_plan_sha256": permit.plan_sha256,
            "evaluation_count": len(rows),
            "rows": rows,
            "summaries": summaries,
        }
        result_path = PROJECT_ROOT / "results/final_test/results.json"
        write_json(result_path, result)
        _write_csv(PROJECT_ROOT / "results/final_test/test_metrics.csv", rows)
        _write_csv(PROJECT_ROOT / "results/final_test/test_summary.csv", summaries)
        consumption["status"] = "completed"
        consumption["completed_at"] = result["completed_at"]
        consumption["completed_evaluations"] = len(rows)
        consumption["result"] = str(result_path.relative_to(PROJECT_ROOT))
        consumption["result_sha256"] = file_sha256(result_path)
        write_json(consumption_path, consumption)
    except Exception as error:
        consumption = json.loads(consumption_path.read_text(encoding="utf-8"))
        consumption["status"] = "failed"
        consumption["failure"] = {"type": type(error).__name__, "message": str(error)}
        write_json(consumption_path, consumption)
        raise
    print(f"final test completed: {PROJECT_ROOT / 'results/final_test/results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
