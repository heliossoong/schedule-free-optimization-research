#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from sf_research.access import file_sha256, manifest_digest
from sf_research.config import ExperimentConfig, write_json
from sf_research.matrix import build_e2_run_plan
from sf_research.models import SmallCNN
from sf_research.reproducibility import model_state_hash, seed_everything


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the immutable formal E2 lock")
    parser.add_argument("--authorization", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "e2_preregistered.json",
    )
    parser.add_argument(
        "--e1-manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    parser.add_argument(
        "--selection-lock",
        type=Path,
        default=PROJECT_ROOT / "results" / "e1" / "selection.locked.json",
    )
    parser.add_argument(
        "--plan-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e2_run_plan.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e2.locked.json",
    )
    return parser.parse_args()


def implementation_files() -> list[Path]:
    relative = (
        "src/sf_research/access.py",
        "src/sf_research/batchnorm.py",
        "src/sf_research/checkpoint.py",
        "src/sf_research/config.py",
        "src/sf_research/data.py",
        "src/sf_research/device.py",
        "src/sf_research/e2.py",
        "src/sf_research/experiment.py",
        "src/sf_research/matrix.py",
        "src/sf_research/metrics.py",
        "src/sf_research/models.py",
        "src/sf_research/optimizers.py",
        "src/sf_research/reproducibility.py",
        "src/sf_research/training.py",
        "scripts/analyze_e2.py",
        "scripts/check_e2_status.py",
        "scripts/launch_e2.py",
        "scripts/lock_e2.py",
        "scripts/run_e2.py",
        "scripts/smoke_e2_mps.py",
        "configs/e2_preregistered.json",
    )
    paths = [PROJECT_ROOT / name for name in relative]
    if any(not path.is_file() for path in paths):
        missing = [str(path) for path in paths if not path.is_file()]
        raise FileNotFoundError(f"E2 implementation snapshot is incomplete: {missing}")
    return paths


def main() -> int:
    args = parse_args()
    if args.authorization != "跳过预测，启动 E2":
        raise ValueError("authorization must exactly match the user's instruction")
    if args.output.exists() or args.plan_output.exists():
        raise FileExistsError("E2 lock/plan already exists; refusing to overwrite")
    if sorted((PROJECT_ROOT / "results" / "e2" / "runs").glob("*.json")):
        raise FileExistsError("formal E2 results exist before E2 lock")

    e1 = json.loads(args.e1_manifest.read_text(encoding="utf-8"))
    selection = json.loads(args.selection_lock.read_text(encoding="utf-8"))
    if (
        e1.get("status") != "locked"
        or e1.get("test_set_accessed") is not False
        or e1.get("manifest_sha256") != manifest_digest(e1)
    ):
        raise ValueError("source E1 manifest is not a valid no-test lock")
    if (
        selection.get("status") != "locked"
        or selection.get("test_set_accessed") is not False
        or selection.get("manifest_sha256") != manifest_digest(selection)
    ):
        raise ValueError("E1 selection lock is invalid")

    config_payload = json.loads(args.config.read_text(encoding="utf-8"))
    plan = build_e2_run_plan(config_payload)
    expected_lrs = selection["e2_registered_learning_rates"]
    actual_lrs = {
        recipe["optimizer"]: recipe["learning_rate"]
        for recipe in config_payload["recipes"]
    }
    if actual_lrs != {
        "schedulefree": expected_lrs["schedulefree"],
        "adamw_constant": expected_lrs["adamw_constant_negative_control"],
    }:
        raise ValueError("E2 learning rates differ from the E1 selection lock")

    initialization_hashes: dict[str, str] = {}
    for seed in config_payload["seeds"]:
        seed_everything(seed)
        model = SmallCNN(
            use_batchnorm=True,
            dropout_block=config_payload["dropout_block"],
            dropout_head=config_payload["dropout_head"],
        )
        initialization_hashes[str(seed)] = model_state_hash(model)

    plan_payload = {
        "schema_version": 1,
        "status": "locked_not_started",
        "run_count": len(plan),
        "test_set_accessed": False,
        "runs": [spec.to_dict() for spec in plan],
    }
    write_json(args.plan_output, plan_payload)
    common = e1["common_protocol"]
    locked = {
        "schema_version": 1,
        "status": "locked",
        "formal_experiments_authorized": True,
        "test_set_accessed": False,
        "test_results_used_for_selection": False,
        "source_e1_manifest": str(args.e1_manifest.relative_to(PROJECT_ROOT)),
        "source_e1_manifest_file_sha256": file_sha256(args.e1_manifest),
        "source_e1_manifest_sha256": e1["manifest_sha256"],
        "source_e1_selection_lock": str(args.selection_lock.relative_to(PROJECT_ROOT)),
        "source_e1_selection_file_sha256": file_sha256(args.selection_lock),
        "source_e1_selection_sha256": selection["manifest_sha256"],
        "predictions": {
            "status": "skipped_by_user",
            "recorded_date": datetime.now().astimezone().date().isoformat(),
            "post_hoc_prediction_forbidden": True,
        },
        "data": {
            key: e1["data"][key]
            for key in (
                "dataset",
                "train_size",
                "validation_size",
                "split_seed",
                "train_indices_sha256",
                "validation_indices_sha256",
                "normalization_mean",
                "normalization_std",
            )
        },
        "common_protocol": {
            key: common[key]
            for key in (
                "seeds",
                "epochs",
                "batch_size",
                "steps_per_epoch",
                "total_steps",
                "weight_decay",
                "betas",
                "eps",
                "foreach",
                "validation_threshold",
                "num_workers",
                "batch_order_sha256_by_seed_epoch",
            )
        },
        "model": {
            "use_batchnorm": True,
            "initialization_sha256_by_seed": initialization_hashes,
            "same_initialization_across_methods_within_seed": True,
        },
        "recipes": {
            "schedulefree": {
                "role": "primary",
                "learning_rate": actual_lrs["schedulefree"],
                "warmup_steps": ExperimentConfig(
                    **{
                        key: value
                        for key, value in plan[0].config.items()
                        if key in ExperimentConfig.__dataclass_fields__
                    }
                ).warmup_steps,
                "external_scheduler": None,
            },
            "adamw_constant": {
                "role": "negative_control",
                "learning_rate": actual_lrs["adamw_constant"],
                "warmup_steps": 0,
                "external_scheduler": None,
            },
        },
        "bn_protocol": {
            "conditions": config_payload["bn_conditions"],
            "recalibration_data": config_payload["recalibration_data"],
            "recalibration_order": config_payload["recalibration_order"],
            "recalibration_momentum": config_payload["recalibration_momentum"],
            "parameter_weights_must_match": True,
            "non_bn_buffers_must_match": True,
            "correct_mode": "model eval; BatchNorm train; Dropout eval",
            "naive_mode": "model train; BatchNorm train; Dropout train",
            "optimizer_parameter_point": "x/eval before calibration",
            "autograd_enabled": False,
            "material_effect_accuracy_absolute": config_payload[
                "material_effect_accuracy_absolute"
            ],
            "material_effect_nll_absolute": config_payload[
                "material_effect_nll_absolute"
            ],
            "required_seed_direction_agreement": config_payload[
                "required_seed_direction_agreement"
            ],
        },
        "registered_artifacts": {
            "data_protocol": {
                "path": "results/preregistration/fashionmnist_train_validation_protocol.json",
                "sha256": file_sha256(
                    PROJECT_ROOT
                    / "results/preregistration/fashionmnist_train_validation_protocol.json"
                ),
            },
            "e2_config": {
                "path": str(args.config.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(args.config),
            },
            "e2_run_plan": {
                "path": str(args.plan_output.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(args.plan_output),
            },
            "e1_selection_lock": {
                "path": str(args.selection_lock.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(args.selection_lock),
            },
        },
        "implementation_files_sha256": {
            str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
            for path in implementation_files()
        },
        "lock_record": {
            "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "authorization": args.authorization,
            "bn_specific_lr_search_allowed": False,
            "test_set_accessed_at_lock": False,
        },
    }
    locked["manifest_sha256"] = manifest_digest(locked)
    write_json(args.output, locked)
    reloaded = json.loads(args.output.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("E2 lock failed its own digest check")
    args.plan_output.chmod(0o444)
    args.output.chmod(0o444)
    print(f"E2 plan: {args.plan_output}")
    print(f"E2 lock: {args.output}")
    print(f"manifest_sha256: {locked['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
