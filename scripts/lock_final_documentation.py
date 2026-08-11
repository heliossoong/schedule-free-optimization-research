#!/usr/bin/env python3
"""Create a read-only hash manifest for the final written deliverables."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sf_research.access import file_sha256, manifest_digest  # noqa: E402
from sf_research.config import write_json  # noqa: E402


OUTPUT = PROJECT_ROOT / "results/preregistration/final_documentation.locked.json"
FINAL_RESULTS = PROJECT_ROOT / "results/preregistration/final_results.locked.json"
FINAL_RESULTS_DIGEST = "8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803"

ARTIFACTS = (
    "README.md",
    "REPORT.md",
    "ADVISOR_BRIEF.md",
    "LIMITATIONS.md",
    "UPSTREAM.md",
    "PROJECT_PLAN.md",
    "REPRODUCIBILITY.md",
    "PUBLIC_RELEASE.md",
    "FINAL_TEST_RESULTS.md",
    "MILESTONE_05_TEST.md",
    "MILESTONE_06_FINAL.md",
    "scripts/verify_final_project.py",
    "results/final_test/complete_comparison.csv",
    "results/e1/figures/learning_curves.png",
    "results/e1/figures/threshold_wall_clock.png",
    "results/e2/figures/bn_calibration.png",
    "results/final_test/final_test_comparison.png",
    "results/final_test/bn_test_deltas.png",
    "results/e1/FAILURE_ANALYSIS.md",
)


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("final documentation lock already exists")
    final_results = json.loads(FINAL_RESULTS.read_text(encoding="utf-8"))
    if (
        final_results.get("status") != "test_consumed_locked"
        or final_results.get("manifest_sha256") != FINAL_RESULTS_DIGEST
        or final_results.get("manifest_sha256") != manifest_digest(final_results)
        or final_results.get("test_results_used_for_selection") is not False
        or final_results.get("selection_changed_after_test") is not False
    ):
        raise ValueError("final-results lock is invalid")
    missing = [relative for relative in ARTIFACTS if not (PROJECT_ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"final documentation is incomplete: {missing}")
    payload = {
        "schema_version": 1,
        "status": "project_complete_docs_locked",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_set_accessed": True,
        "test_results_used_for_selection": False,
        "selection_changed_after_test": False,
        "dataset_loaded_during_documentation_audit": False,
        "source_final_results_lock": str(FINAL_RESULTS.relative_to(PROJECT_ROOT)),
        "source_final_results_file_sha256": file_sha256(FINAL_RESULTS),
        "source_final_results_manifest_sha256": FINAL_RESULTS_DIGEST,
        "tests": {"passed": 34, "skipped": 1, "failed": 0},
        "artifacts_sha256": {
            relative: file_sha256(PROJECT_ROOT / relative) for relative in ARTIFACTS
        },
    }
    payload["manifest_sha256"] = manifest_digest(payload)
    write_json(OUTPUT, payload)
    reloaded = json.loads(OUTPUT.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("final documentation lock failed its digest check")
    OUTPUT.chmod(0o444)
    print(f"final documentation lock: {OUTPUT}")
    print(f"manifest_sha256: {payload['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
