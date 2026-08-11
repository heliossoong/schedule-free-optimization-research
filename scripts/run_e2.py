#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

from sf_research.access import assert_formal_e2_allowed, file_sha256
from sf_research.config import ExperimentConfig, write_json
from sf_research.data import DataProtocolRecord, prepare_data_from_protocol
from sf_research.device import resolve_device
from sf_research.e2 import analyze_completed_e2_runs
from sf_research.experiment import FormalRunRegistration, run_train_validation_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute locked E2 training and BN calibration")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument(
        "--lock",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e2.locked.json",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e2_run_plan.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "preregistration"
        / "fashionmnist_train_validation_protocol.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    parser.add_argument(
        "--progress",
        type=Path,
        default=PROJECT_ROOT / "results" / "e2" / "progress.json",
    )
    return parser.parse_args()


def _config(spec: dict) -> ExperimentConfig:
    return ExperimentConfig(
        **{
            key: value
            for key, value in spec["config"].items()
            if key in ExperimentConfig.__dataclass_fields__
        }
    )


def main() -> int:
    args = parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("silent MPS fallback is forbidden")
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    plan_payload = json.loads(args.plan.read_text(encoding="utf-8"))
    if file_sha256(args.plan) != lock["registered_artifacts"]["e2_run_plan"]["sha256"]:
        raise ValueError("E2 run plan differs from the lock")
    plan = plan_payload.get("runs", [])
    if len(plan) != 6:
        raise ValueError("locked E2 plan must contain six runs")
    configs = [_config(spec) for spec in plan]
    for config in configs:
        assert_formal_e2_allowed(args.lock, config)

    protocol = DataProtocolRecord.from_json(args.protocol)
    bundle = prepare_data_from_protocol(protocol, args.data_root, download=False)
    device = resolve_device(args.device)
    progress = {
        "schema_version": 1,
        "status": "running",
        "stage": "training",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_runs": len(plan),
        "completed_runs": 0,
        "calibrated_runs": 0,
        "completed_run_ids": [],
        "active_run_id": None,
        "failure": None,
        "test_set_accessed": False,
        "source_e2_lock_sha256": lock["manifest_sha256"],
    }
    if args.progress.exists():
        prior = json.loads(args.progress.read_text(encoding="utf-8"))
        if prior.get("source_e2_lock_sha256") != lock["manifest_sha256"]:
            raise ValueError("existing E2 progress belongs to a different lock")
        progress.update(prior)
        progress["status"] = "running"
        progress["failure"] = None
    write_json(args.progress, progress)

    matrix_started = time.perf_counter()
    try:
        for index, (spec, config) in enumerate(zip(plan, configs, strict=True), start=1):
            output = PROJECT_ROOT / spec["result_path"]
            checkpoint_dir = PROJECT_ROOT / spec["checkpoint_dir"]
            checkpoint_available = (checkpoint_dir / "latest.pt").exists() or (
                checkpoint_dir / "latest.pending.pt"
            ).exists()
            resume = output.exists() and checkpoint_available
            if output.exists():
                prior = json.loads(output.read_text(encoding="utf-8"))
                if prior.get("status") == "completed":
                    if (
                        prior.get("config_digest") != config.digest
                        or prior.get("run_kind") != "e2_formal"
                        or prior.get("selectable_for_e2") is not True
                        or prior.get("test_set_accessed") is not False
                        or prior.get("completed_epochs") != config.epochs
                    ):
                        raise ValueError(f"completed E2 run metadata is invalid: {output}")
                    if spec["run_id"] not in progress["completed_run_ids"]:
                        progress["completed_run_ids"].append(spec["run_id"])
                    progress["completed_runs"] = len(progress["completed_run_ids"])
                    write_json(args.progress, progress)
                    print(f"[{index}/{len(plan)}] already complete: {spec['run_id']}")
                    continue
            if output.exists() and not resume:
                raise FileExistsError(f"orphaned E2 result prevents safe run: {output}")
            print(f"[{index}/{len(plan)}] running: {spec['run_id']} (resume={resume})")
            progress["stage"] = "training"
            progress["active_run_id"] = spec["run_id"]
            write_json(args.progress, progress)
            registration = FormalRunRegistration(
                train_indices_sha256=lock["data"]["train_indices_sha256"],
                validation_indices_sha256=lock["data"]["validation_indices_sha256"],
                initial_model_sha256=lock["model"]["initialization_sha256_by_seed"][
                    str(config.seed)
                ],
                batch_order_sha256_by_epoch=lock["common_protocol"][
                    "batch_order_sha256_by_seed_epoch"
                ][str(config.seed)],
            )
            run_train_validation_experiment(
                config,
                bundle,
                device,
                output,
                checkpoint_dir,
                run_kind="e2_formal",
                resume=resume,
                formal_registration=registration,
            )
            progress["completed_run_ids"].append(spec["run_id"])
            progress["completed_runs"] = len(progress["completed_run_ids"])
            progress["active_run_id"] = None
            write_json(args.progress, progress)

        progress["training_matrix_seconds_this_process"] = time.perf_counter() - matrix_started
        progress["stage"] = "calibrating"
        progress["active_run_id"] = None
        write_json(args.progress, progress)
        analysis = analyze_completed_e2_runs(
            plan_payload=plan_payload,
            bundle=bundle,
            device=device,
            project_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT / "results" / "e2",
            source_lock_sha256=lock["manifest_sha256"],
            progress_path=args.progress,
        )
        progress = json.loads(args.progress.read_text(encoding="utf-8"))
        progress["status"] = "completed"
        progress["stage"] = "completed"
        progress["active_run_id"] = None
        progress["analysis"] = "results/e2/analysis.json"
        progress["material_effects"] = analysis["material_effects"]
        write_json(args.progress, progress)
    except Exception as error:
        progress = json.loads(args.progress.read_text(encoding="utf-8"))
        progress["status"] = "failed"
        progress["failure"] = {
            "run_id": progress.get("active_run_id"),
            "type": type(error).__name__,
            "message": str(error),
        }
        write_json(args.progress, progress)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
