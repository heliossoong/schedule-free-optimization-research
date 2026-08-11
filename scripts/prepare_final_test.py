#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

from sf_research.access import file_sha256, manifest_digest
from sf_research.config import write_json
from sf_research.final_test import build_final_test_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN_OUTPUT = PROJECT_ROOT / "results/preregistration/final_test_plan.json"
READY_OUTPUT = PROJECT_ROOT / "results/preregistration/final_test.ready.json"


def implementation_files() -> list[Path]:
    relative = (
        "src/sf_research/access.py",
        "src/sf_research/batchnorm.py",
        "src/sf_research/config.py",
        "src/sf_research/data.py",
        "src/sf_research/device.py",
        "src/sf_research/final_test.py",
        "src/sf_research/metrics.py",
        "src/sf_research/models.py",
        "src/sf_research/reproducibility.py",
        "src/sf_research/training.py",
        "scripts/lock_final_test.py",
        "scripts/prepare_final_test.py",
        "scripts/run_final_test.py",
        "tests/test_final_test.py",
    )
    paths = [PROJECT_ROOT / name for name in relative]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("final-test implementation snapshot is incomplete")
    return paths


def _valid_lock(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("status") != "locked"
        or payload.get("test_set_accessed") is not False
        or payload.get("manifest_sha256") != manifest_digest(payload)
    ):
        raise ValueError(f"invalid prerequisite lock: {path}")
    return payload


def main() -> int:
    if PLAN_OUTPUT.exists() or READY_OUTPUT.exists():
        raise FileExistsError("final-test plan/ready manifest already exists")
    if (PROJECT_ROOT / "results/final_test/consumption.json").exists():
        raise FileExistsError("final test already has a consumption record")
    sources = {
        "e1_selection": PROJECT_ROOT / "results/e1/selection.locked.json",
        "e2_execution": PROJECT_ROOT / "results/preregistration/e2.locked.json",
        "e2_analysis": PROJECT_ROOT / "results/preregistration/e2_analysis.locked.json",
    }
    source_payloads = {name: _valid_lock(path) for name, path in sources.items()}
    plan = build_final_test_plan(PROJECT_ROOT)
    write_json(PLAN_OUTPUT, plan)

    registered = {
        name: {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(path),
            "manifest_sha256": source_payloads[name]["manifest_sha256"],
        }
        for name, path in sources.items()
    }
    registered["final_test_plan"] = {
        "path": str(PLAN_OUTPUT.relative_to(PROJECT_ROOT)),
        "sha256": file_sha256(PLAN_OUTPUT),
    }
    registered["data_protocol"] = {
        "path": "results/preregistration/fashionmnist_train_validation_protocol.json",
        "sha256": file_sha256(
            PROJECT_ROOT
            / "results/preregistration/fashionmnist_train_validation_protocol.json"
        ),
    }
    registered["final_test_protocol"] = {
        "path": "FINAL_TEST_PROTOCOL.md",
        "sha256": file_sha256(PROJECT_ROOT / "FINAL_TEST_PROTOCOL.md"),
    }
    ready = {
        "schema_version": 1,
        "status": "ready_awaiting_user_authorization",
        "prepared_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "final_test_authorized": False,
        "one_time_consumption": True,
        "test_set_accessed": False,
        "test_results_used_for_selection": False,
        "selection_and_analysis_frozen": True,
        "final_test_plan": str(PLAN_OUTPUT.relative_to(PROJECT_ROOT)),
        "final_test_plan_sha256": file_sha256(PLAN_OUTPUT),
        "evaluation_count": plan["evaluation_count"],
        "registered_artifacts": registered,
        "implementation_files_sha256": {
            str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
            for path in implementation_files()
        },
        "authorization_required": "锁定并一次性评估 test",
        "consumption_record": "results/final_test/consumption.json",
    }
    ready["manifest_sha256"] = manifest_digest(ready)
    write_json(READY_OUTPUT, ready)
    reloaded = json.loads(READY_OUTPUT.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("final-test ready manifest failed its digest check")
    PLAN_OUTPUT.chmod(0o444)
    READY_OUTPUT.chmod(0o444)
    print(f"final-test plan: {PLAN_OUTPUT}")
    print(f"ready manifest: {READY_OUTPUT}")
    print(f"evaluation_count: {plan['evaluation_count']}")
    print(f"manifest_sha256: {ready['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
