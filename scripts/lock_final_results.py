#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import sys

from sf_research.access import file_sha256, manifest_digest
from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "results/preregistration/final_results.locked.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("final-results lock already exists")
    authorization_path = PROJECT_ROOT / "results/preregistration/final_test.locked.json"
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (
        authorization.get("status") != "locked_for_test"
        or authorization.get("manifest_sha256") != manifest_digest(authorization)
    ):
        raise ValueError("final-test authorization lock is invalid")
    consumption_path = PROJECT_ROOT / "results/final_test/consumption.json"
    result_path = PROJECT_ROOT / "results/final_test/results.json"
    analysis_path = PROJECT_ROOT / "results/final_test/analysis.json"
    consumption = json.loads(consumption_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if (
        consumption.get("status") != "completed"
        or consumption.get("test_set_accessed") is not True
        or result.get("status") != "completed"
        or result.get("evaluation_count") != 21
        or result.get("test_set_accessed") is not True
        or result.get("test_results_used_for_selection") is not False
        or result.get("selection_changed_after_test") is not False
        or analysis.get("status") != "completed"
    ):
        raise ValueError("final test result/consumption state is invalid")
    if consumption.get("result_sha256") != file_sha256(result_path):
        raise ValueError("consumption record does not match final result")
    for row in result["rows"]:
        if row["test_samples"] != 10_000 or not all(
            math.isfinite(float(row[key]))
            for key in ("test_accuracy", "test_nll", "evaluation_seconds")
        ):
            raise ValueError("invalid final test metric row")

    artifacts = (
        "results/final_test/consumption.json",
        "results/final_test/results.json",
        "results/final_test/results.partial.json",
        "results/final_test/test_metrics.csv",
        "results/final_test/test_summary.csv",
        "results/final_test/analysis.json",
        "results/final_test/complete_comparison.csv",
        "results/final_test/final_test_comparison.png",
        "results/final_test/bn_test_deltas.png",
        "FINAL_TEST_RESULTS.md",
        "MILESTONE_05_TEST.md",
    )
    locked = {
        "schema_version": 1,
        "status": "test_consumed_locked",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_set_accessed": True,
        "test_results_used_for_selection": False,
        "selection_changed_after_test": False,
        "source_authorization_lock": "results/preregistration/final_test.locked.json",
        "source_authorization_lock_file_sha256": file_sha256(authorization_path),
        "source_authorization_lock_sha256": authorization["manifest_sha256"],
        "evaluation_count": result["evaluation_count"],
        "samples_per_evaluation": 10_000,
        "artifacts_sha256": {
            relative: file_sha256(PROJECT_ROOT / relative) for relative in artifacts
        },
        "analysis_implementation_sha256": {
            "scripts/analyze_final_test.py": file_sha256(
                PROJECT_ROOT / "scripts/analyze_final_test.py"
            ),
            "scripts/lock_final_results.py": file_sha256(
                PROJECT_ROOT / "scripts/lock_final_results.py"
            ),
        },
        "summaries": result["summaries"],
        "interpretation": analysis["interpretation"],
    }
    locked["manifest_sha256"] = manifest_digest(locked)
    write_json(OUTPUT, locked)
    reloaded = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("final-results lock failed its digest check")
    OUTPUT.chmod(0o444)
    print(f"final-results lock: {OUTPUT}")
    print(f"manifest_sha256: {locked['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(OUTPUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
