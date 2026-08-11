#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from sf_research.access import file_sha256
from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge verified M2 artifacts into draft manifest")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.draft.json",
    )
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    protocol_path = (
        PROJECT_ROOT
        / "results"
        / "preregistration"
        / "fashionmnist_train_validation_protocol.json"
    )
    determinism_path = (
        PROJECT_ROOT / "results" / "preregistration" / "e1_determinism.json"
    )
    plan_path = PROJECT_ROOT / "results" / "preregistration" / "e1_run_plan.json"
    pilot_path = (
        PROJECT_ROOT
        / "results"
        / "pilots"
        / "fashionmnist_schedulefree_seed0_epoch1.json"
    )
    matrix_path = PROJECT_ROOT / "configs" / "e1_preregistered.json"
    manifest = load(args.manifest)
    if manifest.get("status") != "draft":
        raise ValueError("this updater is restricted to a draft manifest")
    if manifest.get("formal_experiments_authorized") is not False:
        raise ValueError("refusing to update a manifest that already authorizes formal runs")
    if manifest.get("test_set_accessed") is not False:
        raise ValueError("test access flag changed before preregistration lock")

    protocol = load(protocol_path)
    determinism = load(determinism_path)
    plan = load(plan_path)
    pilot = load(pilot_path)
    if pilot["run_kind"] != "pilot" or pilot["selectable_for_e1"] is not False:
        raise ValueError("pilot exclusion metadata is missing")
    if plan["run_count"] != 27:
        raise ValueError("E1 run plan does not contain 27 runs")

    manifest["data"].update(
        {
            "train_indices_sha256": protocol["train_indices_sha256"],
            "validation_indices_sha256": protocol["validation_indices_sha256"],
            "normalization_mean": protocol["normalization_mean"],
            "normalization_std": protocol["normalization_std"],
            "download_provenance": {
                "torchvision_primary_mirror_attempted": True,
                "official_dataset_repository_fallback": "https://github.com/zalandoresearch/fashion-mnist",
                "resource_md5_verified": {
                    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
                    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
                    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
                    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
                },
                "test_files_present_for_torchvision_integrity_check": True,
                "test_dataset_constructed": False,
                "test_examples_iterated": False,
            },
        }
    )
    manifest["model"]["initialization_sha256_by_seed"] = determinism[
        "initialization_sha256_by_seed"
    ]
    manifest["common_protocol"]["batch_order_sha256_by_seed_epoch"] = determinism[
        "batch_order_sha256_by_seed_epoch"
    ]
    manifest["e1_matrix_config_sha256"] = file_sha256(matrix_path)
    manifest["registered_artifacts"] = {
        "data_protocol": {
            "path": str(protocol_path.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(protocol_path),
        },
        "determinism": {
            "path": str(determinism_path.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(determinism_path),
        },
        "e1_run_plan": {
            "path": str(plan_path.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(plan_path),
        },
    }
    epoch = pilot["epochs"][0]
    manifest["fashionmnist_pilot"] = {
        "status": "passed",
        "run_kind": "pilot",
        "selectable_for_e1": False,
        "test_set_accessed": False,
        "optimizer": pilot["config"]["optimizer"],
        "learning_rate": pilot["config"]["learning_rate"],
        "seed": pilot["config"]["seed"],
        "planned_epochs": pilot["planned_epochs"],
        "executed_epochs": pilot["completed_epochs"],
        "warmup_steps_registered": pilot["config"]["warmup_steps"],
        "validation_accuracy": epoch["validation_x"]["accuracy"],
        "validation_nll": epoch["validation_x"]["loss"],
        "threshold_epoch": pilot["threshold"]["epoch"],
        "training_samples_per_second": epoch["train_y"]["samples_per_second"],
        "pure_training_seconds": pilot["timing"]["pure_training_seconds"],
        "end_to_end_seconds": pilot["timing"]["end_to_end_seconds"],
        "result": str(pilot_path.relative_to(PROJECT_ROOT)),
        "result_sha256": file_sha256(pilot_path),
    }
    manifest["milestone_2"] = {
        "status": "pilot_passed_awaiting_final_lock",
        "completed_date": "2026-08-11",
        "tests_passed": 23,
        "tests_failed": 0,
        "formal_experiments_started": False,
        "estimated_e1_wall_clock_hours": [4.0, 5.0],
    }
    manifest["manifest_sha256"] = None
    manifest["locked_config_digest"] = None
    write_json(args.manifest, manifest)
    print(f"updated draft manifest: {args.manifest}")
    print("formal_experiments_authorized: False")
    print("test_set_accessed: False")
    return 0


if __name__ == "__main__":
    sys.exit(main())
