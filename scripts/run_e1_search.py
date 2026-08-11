#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from sf_research.access import assert_formal_e1_allowed
from sf_research.config import ExperimentConfig, write_json
from sf_research.data import DataProtocolRecord, prepare_data_from_protocol
from sf_research.device import resolve_device
from sf_research.experiment import FormalRunRegistration, run_train_validation_experiment
from sf_research.matrix import build_e1_run_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize or execute the 27-run locked E1 search"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "e1_preregistered.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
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
        "--plan-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e1_run_plan.json",
    )
    parser.add_argument(
        "--progress-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "e1" / "progress.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    matrix_payload = json.loads(args.matrix_config.read_text(encoding="utf-8"))
    plan = build_e1_run_plan(matrix_payload)
    write_json(
        args.plan_output,
        {
            "schema_version": 1,
            "status": "planned_not_started",
            "run_count": len(plan),
            "test_set_accessed": False,
            "runs": [spec.to_dict() for spec in plan],
        },
    )
    print(f"registered E1 runs: {len(plan)}")
    print(f"plan: {args.plan_output}")
    if not args.execute:
        print("formal execution: not requested")
        return 0

    configs: list[ExperimentConfig] = []
    locked_manifest: dict | None = None
    for spec in plan:
        allowed = set(ExperimentConfig.__dataclass_fields__)
        config = ExperimentConfig(
            **{key: value for key, value in spec.config.items() if key in allowed}
        )
        locked_manifest = assert_formal_e1_allowed(
            args.manifest, args.matrix_config, config
        )
        configs.append(config)
    assert locked_manifest is not None

    protocol = DataProtocolRecord.from_json(args.protocol)
    bundle = prepare_data_from_protocol(protocol, args.data_root, download=False)
    device = resolve_device(args.device)
    completed_run_ids: list[str] = []
    progress = {
        "schema_version": 1,
        "status": "running",
        "total_runs": len(plan),
        "completed_runs": 0,
        "completed_run_ids": completed_run_ids,
        "active_run_id": None,
        "failure": None,
        "test_set_accessed": False,
    }
    write_json(args.progress_output, progress)
    for index, (spec, config) in enumerate(zip(plan, configs, strict=True), start=1):
        output = PROJECT_ROOT / spec.result_path
        checkpoint_dir = PROJECT_ROOT / spec.checkpoint_dir
        checkpoint_available = (checkpoint_dir / "latest.pt").exists() or (
            checkpoint_dir / "latest.pending.pt"
        ).exists()
        resume = output.exists() and checkpoint_available
        if output.exists() and not resume:
            raise FileExistsError(f"orphaned result prevents safe run: {output}")
        if output.exists():
            prior = json.loads(output.read_text(encoding="utf-8"))
            if prior.get("status") == "completed":
                if (
                    prior.get("config_digest") != config.digest
                    or prior.get("run_kind") != "formal"
                    or prior.get("selectable_for_e1") is not True
                    or prior.get("test_set_accessed") is not False
                    or prior.get("completed_epochs") != config.epochs
                ):
                    raise ValueError(f"completed run metadata is invalid: {output}")
                print(f"[{index}/{len(plan)}] already complete: {spec.run_id}")
                completed_run_ids.append(spec.run_id)
                progress["completed_runs"] = len(completed_run_ids)
                write_json(args.progress_output, progress)
                continue
        print(f"[{index}/{len(plan)}] running: {spec.run_id} (resume={resume})")
        progress["active_run_id"] = spec.run_id
        write_json(args.progress_output, progress)
        registration = FormalRunRegistration(
            train_indices_sha256=locked_manifest["data"]["train_indices_sha256"],
            validation_indices_sha256=locked_manifest["data"][
                "validation_indices_sha256"
            ],
            initial_model_sha256=locked_manifest["model"][
                "initialization_sha256_by_seed"
            ][str(config.seed)],
            batch_order_sha256_by_epoch=locked_manifest["common_protocol"][
                "batch_order_sha256_by_seed_epoch"
            ][str(config.seed)],
        )
        try:
            run_train_validation_experiment(
                config,
                bundle,
                device,
                output,
                checkpoint_dir,
                run_kind="formal",
                resume=resume,
                formal_registration=registration,
            )
        except Exception as error:
            progress["status"] = "failed"
            progress["failure"] = {
                "run_id": spec.run_id,
                "type": type(error).__name__,
                "message": str(error),
            }
            write_json(args.progress_output, progress)
            raise
        completed_run_ids.append(spec.run_id)
        progress["completed_runs"] = len(completed_run_ids)
        progress["active_run_id"] = None
        write_json(args.progress_output, progress)
    progress["status"] = "completed"
    write_json(args.progress_output, progress)
    return 0


if __name__ == "__main__":
    sys.exit(main())
