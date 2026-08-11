from __future__ import annotations

import json
from pathlib import Path

import pytest

from sf_research.access import FinalTestAccessDenied, file_sha256, manifest_digest
from sf_research.final_test import (
    FinalTestPermit,
    aggregate_final_test_rows,
    assert_final_test_allowed,
    build_final_test_plan,
    make_fashionmnist_test_loader,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_final_test_plan_has_only_locked_evaluations() -> None:
    if (
        (PROJECT_ROOT / "PUBLIC_RELEASE.md").is_file()
        and not (PROJECT_ROOT / "results/e1/checkpoints").exists()
    ):
        pytest.skip("public release intentionally excludes checkpoint binaries")
    plan = build_final_test_plan(PROJECT_ROOT)
    assert plan["evaluation_count"] == 21
    assert sum(item["experiment"] == "E1" for item in plan["evaluations"]) == 9
    assert sum(item["experiment"] == "E2" for item in plan["evaluations"]) == 12
    assert {item["condition"] for item in plan["evaluations"] if item["experiment"] == "E2"} == {
        "direct",
        "bn_only_recalibration",
    }
    assert all(item["selection_frozen_before_test"] for item in plan["evaluations"])
    assert plan["test_set_accessed"] is False
    assert plan["test_results_may_change_selection"] is False


def _locked_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    implementation = tmp_path / "implementation.py"
    implementation.write_text("registered=True\n", encoding="utf-8")
    artifact = tmp_path / "artifact.json"
    artifact.write_text('{"registered":true}\n', encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text('{"evaluation_count":21}\n', encoding="utf-8")
    manifest = tmp_path / "results/preregistration/final_test.locked.json"
    manifest.parent.mkdir(parents=True)
    payload = {
        "status": "locked_for_test",
        "final_test_authorized": True,
        "test_set_accessed": False,
        "one_time_consumption": True,
        "final_test_plan_sha256": file_sha256(plan),
        "implementation_files_sha256": {
            "implementation.py": file_sha256(implementation)
        },
        "registered_artifacts": {
            "fixture": {"path": "artifact.json", "sha256": file_sha256(artifact)}
        },
    }
    payload["manifest_sha256"] = manifest_digest(payload)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest, plan, tmp_path / "consumption.json"


def test_final_test_guard_requires_flag_lock_and_unused_consumption(tmp_path: Path) -> None:
    manifest, plan, consumption = _locked_fixture(tmp_path)
    with pytest.raises(FinalTestAccessDenied, match="--allow-test"):
        assert_final_test_allowed(manifest, plan, consumption, allow_test=False)
    permit = assert_final_test_allowed(manifest, plan, consumption, allow_test=True)
    assert permit.plan_sha256 == file_sha256(plan)
    consumption.write_text("{}", encoding="utf-8")
    with pytest.raises(FinalTestAccessDenied, match="already exists"):
        assert_final_test_allowed(manifest, plan, consumption, allow_test=True)


def test_ready_manifest_cannot_construct_test(tmp_path: Path) -> None:
    manifest, plan, consumption = _locked_fixture(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["status"] = "ready_awaiting_user_authorization"
    payload["final_test_authorized"] = False
    payload["manifest_sha256"] = manifest_digest(payload)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FinalTestAccessDenied, match="locked authorization"):
        assert_final_test_allowed(manifest, plan, consumption, allow_test=True)


def test_test_loader_uses_official_test_constructor_only_with_permit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    class FakeDataset:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def __len__(self) -> int:
            return 10_000

        def __getitem__(self, index):
            raise AssertionError("loader construction must not iterate test samples")

    monkeypatch.setattr("sf_research.final_test.datasets.FashionMNIST", FakeDataset)
    loader = make_fashionmnist_test_loader(
        FinalTestPermit("manifest", "plan"),
        data_root=tmp_path,
        mean=(0.2,),
        std=(0.3,),
        batch_size=128,
        num_workers=0,
    )
    assert len(loader.dataset) == 10_000
    assert calls[0]["train"] is False
    assert calls[0]["download"] is False


def test_final_test_summary_is_per_seed_and_does_not_select() -> None:
    rows = [
        {
            "experiment": "E1",
            "optimizer": "schedulefree",
            "condition": "selected_checkpoint",
            "learning_rate": 0.005,
            "seed": seed,
            "test_accuracy": accuracy,
            "test_nll": nll,
        }
        for seed, accuracy, nll in ((0, 0.91, 0.2), (1, 0.92, 0.19), (2, 0.93, 0.18))
    ]
    summary = aggregate_final_test_rows(rows)
    assert len(summary) == 1
    assert summary[0]["seeds"] == [0, 1, 2]
    assert summary[0]["mean_test_accuracy"] == pytest.approx(0.92)
    assert "selected" not in summary[0]
