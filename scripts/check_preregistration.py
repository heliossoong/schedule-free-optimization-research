#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from sf_research.access import file_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "results" / "preregistration" / "manifest.draft.json"


def main() -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert payload["status"] == "draft"
    assert payload["test_set_accessed"] is False
    assert payload["formal_experiments_authorized"] is False
    assert payload["e1_matrix"]["formal_run_count"] == 27
    assert payload["predictions"]["e1"]["status"] == "skipped_by_user"
    assert payload["manifest_sha256"] is None
    assert payload["locked_config_digest"] is None
    assert len(payload["common_protocol"]["seeds"]) == 3
    for recipe in payload["e1_matrix"].values():
        if isinstance(recipe, dict) and "learning_rates" in recipe:
            assert len(recipe["learning_rates"]) == 3
    matrix_path = PROJECT_ROOT / "configs" / "e1_preregistered.json"
    assert payload["e1_matrix_config_sha256"] == file_sha256(matrix_path)
    artifacts = payload["registered_artifacts"]
    for record in artifacts.values():
        artifact_path = PROJECT_ROOT / record["path"]
        assert artifact_path.exists()
        assert record["sha256"] == file_sha256(artifact_path)
    plan = json.loads(
        (PROJECT_ROOT / artifacts["e1_run_plan"]["path"]).read_text(encoding="utf-8")
    )
    assert plan["run_count"] == 27
    assert len({run["run_id"] for run in plan["runs"]}) == 27
    batch_hashes = payload["common_protocol"]["batch_order_sha256_by_seed_epoch"]
    flattened = [value for per_seed in batch_hashes.values() for value in per_seed.values()]
    assert len(flattened) == 42
    assert len(set(flattened)) == 42
    pilot = payload["fashionmnist_pilot"]
    assert pilot["run_kind"] == "pilot"
    assert pilot["selectable_for_e1"] is False
    assert pilot["test_set_accessed"] is False
    assert pilot["result_sha256"] == file_sha256(PROJECT_ROOT / pilot["result"])
    print("draft preregistration is internally consistent")


if __name__ == "__main__":
    main()
