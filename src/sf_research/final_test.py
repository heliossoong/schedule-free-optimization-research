from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .access import FinalTestAccessDenied, file_sha256, manifest_digest


@dataclass(frozen=True)
class FinalTestPermit:
    manifest_sha256: str
    plan_sha256: str


def _relative_to_project(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(project_root.resolve()))
    except ValueError as error:
        raise ValueError(f"path escapes project root: {path}") from error


def build_final_test_plan(project_root: Path) -> dict[str, Any]:
    e1_selection_path = project_root / "results/e1/selection.locked.json"
    e2_analysis_path = project_root / "results/e2/analysis.json"
    e1_selection = json.loads(e1_selection_path.read_text(encoding="utf-8"))
    e2_analysis = json.loads(e2_analysis_path.read_text(encoding="utf-8"))
    if e1_selection.get("test_set_accessed") is not False:
        raise ValueError("E1 selection is test-contaminated")
    if e2_analysis.get("test_set_accessed") is not False:
        raise ValueError("E2 analysis is test-contaminated")

    evaluations: list[dict[str, Any]] = []
    for optimizer in ("adamw_constant", "adamw_cosine", "schedulefree"):
        recipe = e1_selection["selected_recipes"][optimizer]
        for checkpoint_record in sorted(recipe["checkpoints"], key=lambda item: item["seed"]):
            run_id = checkpoint_record["run_id"]
            result_path = project_root / f"results/e1/runs/{run_id}.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            checkpoint_path = project_root / checkpoint_record["path"]
            if file_sha256(checkpoint_path) != checkpoint_record["sha256"]:
                raise ValueError(f"E1 selected checkpoint differs: {run_id}")
            evaluations.append(
                {
                    "evaluation_id": f"e1_{run_id}",
                    "experiment": "E1",
                    "optimizer": optimizer,
                    "condition": "selected_checkpoint",
                    "seed": checkpoint_record["seed"],
                    "learning_rate": recipe["learning_rate"],
                    "use_batchnorm": False,
                    "run_result": _relative_to_project(result_path, project_root),
                    "run_result_sha256": file_sha256(result_path),
                    "checkpoint": checkpoint_record["path"],
                    "checkpoint_sha256": checkpoint_record["sha256"],
                    "checkpoint_epoch": checkpoint_record["epoch"],
                    "config": result["config"],
                    "config_digest": result["config_digest"],
                    "expected_optimizer_mode": checkpoint_record["optimizer_mode"],
                    "expected_parameter_sha256": None,
                    "expected_bn_buffer_sha256": None,
                    "selection_frozen_before_test": True,
                }
            )

    e2_records = sorted(
        e2_analysis["run_records"],
        key=lambda item: (
            0 if item["optimizer"] == "schedulefree" else 1,
            item["seed"],
        ),
    )
    for record in e2_records:
        run_id = record["run_id"]
        result_path = project_root / f"results/e2/runs/{run_id}.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        checkpoint_path = Path(record["checkpoint"])
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_root / checkpoint_path
        if file_sha256(checkpoint_path) != record["checkpoint_sha256"]:
            raise ValueError(f"E2 checkpoint differs: {run_id}")
        for condition in ("direct", "bn_only_recalibration"):
            condition_record = record["conditions"][condition]
            evaluations.append(
                {
                    "evaluation_id": f"e2_{run_id}_{condition}",
                    "experiment": "E2",
                    "optimizer": record["optimizer"],
                    "condition": condition,
                    "seed": record["seed"],
                    "learning_rate": record["learning_rate"],
                    "use_batchnorm": True,
                    "run_result": _relative_to_project(result_path, project_root),
                    "run_result_sha256": file_sha256(result_path),
                    "checkpoint": _relative_to_project(checkpoint_path, project_root),
                    "checkpoint_sha256": record["checkpoint_sha256"],
                    "checkpoint_epoch": record["checkpoint_epoch"],
                    "config": result["config"],
                    "config_digest": result["config_digest"],
                    "expected_optimizer_mode": record["checkpoint_optimizer_mode"],
                    "expected_parameter_sha256": condition_record["parameter_sha256"],
                    "expected_bn_buffer_sha256": condition_record["bn_buffer_sha256"],
                    "calibration_seed": 20_000 + record["seed"]
                    if condition == "bn_only_recalibration"
                    else None,
                    "calibration_data": "train-55000-only"
                    if condition == "bn_only_recalibration"
                    else None,
                    "selection_frozen_before_test": True,
                }
            )
    if len(evaluations) != 21 or len({item["evaluation_id"] for item in evaluations}) != 21:
        raise AssertionError("final test plan must contain 21 unique evaluations")
    return {
        "schema_version": 1,
        "status": "planned_not_consumed",
        "test_set_accessed": False,
        "test_results_may_change_selection": False,
        "dataset": "FashionMNIST",
        "official_test_size": 10_000,
        "normalization_source": "train-55000-only",
        "batch_size": 128,
        "num_workers": 0,
        "drop_last": False,
        "shuffle": False,
        "metric_aggregation": "sum per-sample NLL and correct count divided by samples",
        "evaluation_count": len(evaluations),
        "evaluations": evaluations,
    }


def assert_final_test_allowed(
    manifest_path: Path,
    plan_path: Path,
    consumption_path: Path,
    *,
    allow_test: bool,
) -> FinalTestPermit:
    if not allow_test:
        raise FinalTestAccessDenied("final test requires explicit --allow-test")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "locked_for_test":
        raise FinalTestAccessDenied("final test requires a locked authorization manifest")
    if manifest.get("final_test_authorized") is not True:
        raise FinalTestAccessDenied("final test has not been explicitly authorized")
    if manifest.get("test_set_accessed") is not False:
        raise FinalTestAccessDenied("authorization manifest is already test-contaminated")
    if manifest.get("one_time_consumption") is not True:
        raise FinalTestAccessDenied("manifest does not require one-time consumption")
    if consumption_path.exists():
        raise FinalTestAccessDenied("final test consumption record already exists")
    recorded = manifest.get("manifest_sha256")
    if not recorded or recorded != manifest_digest(manifest):
        raise FinalTestAccessDenied("final test manifest digest is invalid")
    plan_hash = file_sha256(plan_path)
    if plan_hash != manifest.get("final_test_plan_sha256"):
        raise FinalTestAccessDenied("final test plan differs from the lock")

    project_root = manifest_path.resolve().parents[2]
    implementation = manifest.get("implementation_files_sha256")
    if not isinstance(implementation, dict) or not implementation:
        raise FinalTestAccessDenied("final test implementation hashes are missing")
    for relative, expected in implementation.items():
        path = project_root / relative
        if not path.is_file() or file_sha256(path) != expected:
            raise FinalTestAccessDenied(f"final test implementation differs: {relative}")
    artifacts = manifest.get("registered_artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise FinalTestAccessDenied("final test registered artifacts are missing")
    for name, record in artifacts.items():
        path = project_root / record["path"]
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise FinalTestAccessDenied(f"final test artifact differs: {name}")
    return FinalTestPermit(manifest_sha256=recorded, plan_sha256=plan_hash)


def make_fashionmnist_test_loader(
    permit: FinalTestPermit,
    *,
    data_root: Path,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_size: int,
    num_workers: int,
) -> DataLoader[Any]:
    if not permit.manifest_sha256 or not permit.plan_sha256:
        raise FinalTestAccessDenied("invalid final-test permit")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    )
    dataset = datasets.FashionMNIST(
        root=str(data_root),
        train=False,
        download=False,
        transform=transform,
    )
    if len(dataset) != 10_000:
        raise ValueError("official FashionMNIST test size differs from 10,000")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )


def aggregate_final_test_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, float], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["experiment"],
            row["optimizer"],
            row["condition"],
            float(row["learning_rate"]),
        )
        groups.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for key, group in groups.items():
        if len(group) != 3:
            raise ValueError(f"final test summary requires three seeds: {key}")
        accuracies = [float(row["test_accuracy"]) for row in group]
        nlls = [float(row["test_nll"]) for row in group]
        summaries.append(
            {
                "experiment": key[0],
                "optimizer": key[1],
                "condition": key[2],
                "learning_rate": key[3],
                "seeds": sorted(int(row["seed"]) for row in group),
                "mean_test_accuracy": mean(accuracies),
                "std_test_accuracy": stdev(accuracies),
                "mean_test_nll": mean(nlls),
                "std_test_nll": stdev(nlls),
            }
        )
    return summaries
