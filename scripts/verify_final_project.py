#!/usr/bin/env python3
"""Read-only audit of the completed project; never loads a dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sf_research.access import file_sha256, manifest_digest  # noqa: E402


EXPECTED_MANIFESTS = {
    "results/preregistration/manifest.locked.json": (
        "locked",
        "0e1276cceaa46486b0944e7046df5f94277cd00c0c3f9dddb1bd4042d18860bb",
    ),
    "results/e1/selection.locked.json": (
        "locked",
        "ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8",
    ),
    "results/preregistration/e2.locked.json": (
        "locked",
        "0fc0a0aa92655f79a9129863f8d37193a8190eb328181ef5d310aad909dcfb9a",
    ),
    "results/preregistration/e2_analysis.locked.json": (
        "locked",
        "ac4e3f47cfe496cbf7e09f75b5c1100e243b261cf7185c8da07570d3f23d908f",
    ),
    "results/preregistration/final_test.ready.json": (
        "ready_awaiting_user_authorization",
        "ccc33eca8150ad99f265f774d856f2267a91f6dd93e205d76cbc3074203415d9",
    ),
    "results/preregistration/final_test.locked.json": (
        "locked_for_test",
        "ac5a9fcd04b0532c1e808ff31d2903858a409fa7dbd6d886d6ed115d727e46c0",
    ),
    "results/preregistration/final_results.locked.json": (
        "test_consumed_locked",
        "8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803",
    ),
}

REQUIRED_DOCUMENTS = (
    "README.md",
    "REPORT.md",
    "ADVISOR_BRIEF.md",
    "LIMITATIONS.md",
    "UPSTREAM.md",
    "PROJECT_PLAN.md",
    "REPRODUCIBILITY.md",
    "PUBLIC_RELEASE.md",
    "FINAL_TEST_RESULTS.md",
    "results/e1/FAILURE_ANALYSIS.md",
    "results/final_test/complete_comparison.csv",
    "results/e1/figures/learning_curves.png",
    "results/e1/figures/threshold_wall_clock.png",
    "results/e2/figures/bn_calibration.png",
    "results/final_test/final_test_comparison.png",
    "results/final_test/bn_test_deltas.png",
)


def _load(relative: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"missing required artifact: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_finite(value: Any, context: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"non-finite numeric value at {context}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{context}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{context}.{key}")


def _verify_manifest(relative: str, status: str, expected_digest: str) -> dict[str, Any]:
    payload = _load(relative)
    if payload.get("status") != status:
        raise ValueError(f"unexpected status in {relative}: {payload.get('status')!r}")
    recorded = payload.get("manifest_sha256")
    if recorded != expected_digest or recorded != manifest_digest(payload):
        raise ValueError(f"manifest digest mismatch: {relative}")
    return payload


def _verify_registered_final_artifacts(final_lock: dict[str, Any]) -> None:
    for relative, expected_digest in final_lock["artifacts_sha256"].items():
        path = PROJECT_ROOT / relative
        if not path.is_file() or file_sha256(path) != expected_digest:
            raise ValueError(f"final artifact hash mismatch: {relative}")


def _verify_run_matrix(directory: str, expected_runs: int) -> tuple[int, int]:
    paths = sorted((PROJECT_ROOT / directory).glob("*.json"))
    if len(paths) != expected_runs:
        raise ValueError(f"{directory}: expected {expected_runs} runs, found {len(paths)}")
    epoch_count = 0
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "completed" or payload.get("test_set_accessed") is not False:
            raise ValueError(f"invalid completed run: {path.name}")
        epochs = payload.get("epochs", [])
        if len(epochs) != 14:
            raise ValueError(f"{path.name}: expected 14 epochs, found {len(epochs)}")
        _assert_finite(epochs, path.name)
        epoch_count += len(epochs)
    return len(paths), epoch_count


def _verify_e2_conditions() -> int:
    payload = _load("results/e2/calibration/run_conditions.json")
    if payload.get("status") != "completed" or payload.get("completed_runs") != 6:
        raise ValueError("E2 calibration record is incomplete")
    records = payload.get("records", [])
    expected_conditions = {"direct", "naive_recalibration", "bn_only_recalibration"}
    if len(records) != 6:
        raise ValueError("E2 calibration does not contain six paired records")
    for record in records:
        if set(record.get("conditions", {})) != expected_conditions:
            raise ValueError(f"incomplete E2 conditions: {record.get('run_id')}")
        parameter_hashes = {
            condition["parameter_sha256"] for condition in record["conditions"].values()
        }
        if len(parameter_hashes) != 1:
            raise ValueError(f"E2 condition weights differ: {record.get('run_id')}")
        _assert_finite(record["conditions"], str(record.get("run_id")))
    return len(records) * len(expected_conditions)


def _verify_final_test(final_lock: dict[str, Any]) -> int:
    consumption = _load("results/final_test/consumption.json")
    results_path = PROJECT_ROOT / "results/final_test/results.json"
    results = _load("results/final_test/results.json")
    if (
        consumption.get("status") != "completed"
        or consumption.get("test_set_accessed") is not True
        or consumption.get("test_results_used_for_selection") is not False
        or consumption.get("result_sha256") != file_sha256(results_path)
    ):
        raise ValueError("final-test consumption record is invalid")
    if (
        results.get("status") != "completed"
        or results.get("evaluation_count") != 21
        or results.get("test_results_used_for_selection") is not False
        or results.get("selection_changed_after_test") is not False
    ):
        raise ValueError("final-test result state is invalid")
    rows = results.get("rows", [])
    if len(rows) != 21 or len({row["evaluation_id"] for row in rows}) != 21:
        raise ValueError("final-test rows are incomplete or duplicated")
    for row in rows:
        if row.get("test_samples") != 10_000:
            raise ValueError(f"wrong test sample count: {row.get('evaluation_id')}")
        _assert_finite(row, str(row.get("evaluation_id")))
    if (
        final_lock.get("evaluation_count") != 21
        or final_lock.get("test_results_used_for_selection") is not False
        or final_lock.get("selection_changed_after_test") is not False
    ):
        raise ValueError("final-results lock permits post-test selection")
    return len(rows)


def _verify_documentation_lock_if_present() -> str | None:
    relative = "results/preregistration/final_documentation.locked.json"
    path = PROJECT_ROOT / relative
    if not path.exists():
        return None
    payload = _load(relative)
    if (
        payload.get("status") != "project_complete_docs_locked"
        or payload.get("manifest_sha256") != manifest_digest(payload)
    ):
        raise ValueError("final documentation lock is invalid")
    for artifact, expected_digest in payload.get("artifacts_sha256", {}).items():
        artifact_path = PROJECT_ROOT / artifact
        if not artifact_path.is_file() or file_sha256(artifact_path) != expected_digest:
            raise ValueError(f"documentation artifact hash mismatch: {artifact}")
    return str(payload["manifest_sha256"])


def verify() -> dict[str, Any]:
    manifests = {
        relative: _verify_manifest(relative, status, digest)
        for relative, (status, digest) in EXPECTED_MANIFESTS.items()
    }
    final_lock = manifests["results/preregistration/final_results.locked.json"]
    _verify_registered_final_artifacts(final_lock)
    e1_runs, e1_epochs = _verify_run_matrix("results/e1/runs", 27)
    e2_runs, e2_epochs = _verify_run_matrix("results/e2/runs", 6)
    e2_conditions = _verify_e2_conditions()
    test_evaluations = _verify_final_test(final_lock)
    missing = [relative for relative in REQUIRED_DOCUMENTS if not (PROJECT_ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"missing final deliverables: {missing}")
    docs_digest = _verify_documentation_lock_if_present()
    return {
        "status": "verified",
        "dataset_loaded": False,
        "manifest_count": len(manifests),
        "e1": {"runs": e1_runs, "epochs": e1_epochs},
        "e2": {"runs": e2_runs, "epochs": e2_epochs, "condition_evaluations": e2_conditions},
        "final_test": {
            "evaluations": test_evaluations,
            "samples_per_evaluation": 10_000,
            "test_results_used_for_selection": False,
            "selection_changed_after_test": False,
        },
        "final_results_manifest_sha256": final_lock["manifest_sha256"],
        "final_results_file_sha256": file_sha256(
            PROJECT_ROOT / "results/preregistration/final_results.locked.json"
        ),
        "documentation_manifest_sha256": docs_digest,
        "required_deliverables": len(REQUIRED_DOCUMENTS),
    }


def main() -> int:
    print(json.dumps(verify(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
