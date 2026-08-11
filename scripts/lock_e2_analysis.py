#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import sys

import torch

from sf_research.access import file_sha256, manifest_digest
from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results/preregistration/e2_analysis.locked.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("E2 analysis lock already exists")
    execution_lock_path = PROJECT_ROOT / "results/preregistration/e2.locked.json"
    execution_lock = json.loads(execution_lock_path.read_text(encoding="utf-8"))
    if (
        execution_lock.get("manifest_sha256") != manifest_digest(execution_lock)
        or execution_lock.get("test_set_accessed") is not False
    ):
        raise ValueError("E2 execution lock is invalid")
    analysis_path = PROJECT_ROOT / "results/e2/analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if (
        analysis.get("status") != "completed"
        or analysis.get("run_count") != 6
        or analysis.get("test_set_accessed") is not False
    ):
        raise ValueError("E2 analysis is incomplete or test-contaminated")

    run_hashes: dict[str, str] = {}
    checkpoint_hashes: dict[str, str] = {}
    for run_path in sorted((PROJECT_ROOT / "results/e2/runs").glob("*.json")):
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if (
            run.get("status") != "completed"
            or run.get("run_kind") != "e2_formal"
            or run.get("completed_epochs") != 14
            or run.get("failure") is not None
            or run.get("test_set_accessed") is not False
        ):
            raise ValueError(f"invalid E2 run: {run_path.name}")
        for epoch in run["epochs"]:
            for scope in ("train_y", "train_eval_x", "validation_x"):
                if not all(
                    math.isfinite(float(epoch[scope][key]))
                    for key in ("loss", "accuracy", "seconds", "samples_per_second")
                ):
                    raise ValueError(f"non-finite E2 metric: {run_path.name}")
        checkpoint = Path(run["best"]["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = PROJECT_ROOT / checkpoint
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected_mode = "eval" if run["config"]["optimizer"] == "schedulefree" else "standard"
        if payload.get("optimizer_mode") != expected_mode:
            raise ValueError(f"unexpected checkpoint mode: {run_path.name}")
        run_hashes[run_path.stem] = file_sha256(run_path)
        checkpoint_hashes[run_path.stem] = file_sha256(checkpoint)
    if len(run_hashes) != 6 or len(checkpoint_hashes) != 6:
        raise ValueError("E2 analysis lock requires six runs and checkpoints")

    for record in analysis["run_records"]:
        conditions = record["conditions"]
        if len({item["parameter_sha256"] for item in conditions.values()}) != 1:
            raise ValueError("E2 condition parameter hashes differ")
        if len({item["non_bn_buffer_sha256"] for item in conditions.values()}) != 1:
            raise ValueError("E2 condition non-BN buffer hashes differ")
        if conditions["naive_recalibration"]["calibration"][
            "dropout_training_during_calibration"
        ] is not True:
            raise ValueError("naive calibration did not activate Dropout")
        if conditions["bn_only_recalibration"]["calibration"][
            "dropout_training_during_calibration"
        ] is not False:
            raise ValueError("BN-only calibration activated Dropout")

    artifacts = (
        "results/e2/analysis.json",
        "results/e2/calibration/run_conditions.json",
        "results/e2/tables/bn_conditions.csv",
        "results/e2/tables/condition_summary.csv",
        "results/e2/tables/paired_deltas.csv",
        "results/e2/figures/bn_calibration.png",
        "E2_ANALYSIS.md",
        "MILESTONE_04.md",
    )
    artifact_hashes = {
        relative: file_sha256(PROJECT_ROOT / relative) for relative in artifacts
    }
    locked = {
        "schema_version": 1,
        "status": "locked",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_set_accessed": False,
        "source_e2_execution_lock": "results/preregistration/e2.locked.json",
        "source_e2_execution_lock_file_sha256": file_sha256(execution_lock_path),
        "source_e2_execution_lock_sha256": execution_lock["manifest_sha256"],
        "run_results_sha256": run_hashes,
        "best_checkpoints_sha256": checkpoint_hashes,
        "analysis_artifacts_sha256": artifact_hashes,
        "analysis_implementation_sha256": {
            "src/sf_research/e2.py": file_sha256(PROJECT_ROOT / "src/sf_research/e2.py"),
            "scripts/analyze_e2.py": file_sha256(PROJECT_ROOT / "scripts/analyze_e2.py"),
            "scripts/lock_e2_analysis.py": file_sha256(
                PROJECT_ROOT / "scripts/lock_e2_analysis.py"
            ),
        },
        "material_effect_rule": execution_lock["bn_protocol"],
        "material_effects": analysis["material_effects"],
        "test_metrics_allowed": False,
    }
    locked["manifest_sha256"] = manifest_digest(locked)
    write_json(OUTPUT, locked)
    reloaded = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("E2 analysis lock failed its own digest check")
    OUTPUT.chmod(0o444)
    print(f"E2 analysis lock: {OUTPUT}")
    print(f"manifest_sha256: {locked['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(OUTPUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
