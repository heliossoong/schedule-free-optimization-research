from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .access import file_sha256
from .batchnorm import (
    batchnorm_buffer_hash,
    non_batchnorm_buffer_hash,
    recalibrate_batchnorm,
)
from .config import ExperimentConfig, write_json
from .data import DatasetBundle, make_evaluation_loader
from .models import SmallCNN
from .reproducibility import parameter_hash, seed_everything
from .training import evaluate


CONDITION_ORDER = ("direct", "naive_recalibration", "bn_only_recalibration")
METHOD_ORDER = ("schedulefree", "adamw_constant")
METHOD_LABELS = {
    "schedulefree": "Schedule-Free",
    "adamw_constant": "AdamW constant control",
}
CONDITION_LABELS = {
    "direct": "Direct (stale BN)",
    "naive_recalibration": "Naive recalibration",
    "bn_only_recalibration": "BN-only recalibration",
}


def _load_checkpoint_model(
    config: ExperimentConfig,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SmallCNN, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported E2 checkpoint schema")
    if payload.get("config_digest") != config.digest:
        raise ValueError("E2 checkpoint/config digest mismatch")
    if config.optimizer == "schedulefree" and payload.get("optimizer_mode") != "eval":
        raise ValueError("Schedule-Free E2 checkpoint is not at the x/eval point")
    if config.optimizer != "schedulefree" and payload.get("optimizer_mode") != "standard":
        raise ValueError("standard optimizer checkpoint has unexpected mode")
    model = SmallCNN(
        use_batchnorm=True,
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    )
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device), payload


def evaluate_checkpoint_conditions(
    *,
    run_id: str,
    config: ExperimentConfig,
    checkpoint_path: Path,
    bundle: DatasetBundle,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate three BN-statistics treatments from one immutable x-point checkpoint."""

    validation_loader = make_evaluation_loader(
        bundle.validation, config.batch_size, config.num_workers
    )
    calibration_loader = make_evaluation_loader(
        bundle.train, config.batch_size, config.num_workers
    )

    direct_model, payload = _load_checkpoint_model(config, checkpoint_path, device)
    direct_weights = parameter_hash(direct_model)
    direct_non_bn = non_batchnorm_buffer_hash(direct_model)
    direct_metrics = evaluate(direct_model, validation_loader, device)
    conditions: dict[str, Any] = {
        "direct": {
            "validation": direct_metrics.to_dict(),
            "parameter_sha256": direct_weights,
            "bn_buffer_sha256": batchnorm_buffer_hash(direct_model),
            "non_bn_buffer_sha256": direct_non_bn,
            "calibration": None,
            "model_mode_during_validation": "eval",
            "optimizer_parameter_point": "x"
            if config.optimizer == "schedulefree"
            else "standard",
            "autograd_during_validation": False,
        }
    }

    calibration_seed = 20_000 + config.seed
    for mode in ("naive_recalibration", "bn_only_recalibration"):
        seed_everything(calibration_seed)
        clone, _ = _load_checkpoint_model(config, checkpoint_path, device)
        if parameter_hash(clone) != direct_weights:
            raise AssertionError("E2 condition clone changed checkpoint weights")
        if non_batchnorm_buffer_hash(clone) != direct_non_bn:
            raise AssertionError("E2 condition clone changed a non-BN buffer")
        calibration = recalibrate_batchnorm(clone, calibration_loader, device, mode)
        if calibration.samples != len(bundle.train):
            raise AssertionError("BN recalibration did not consume all training samples")
        if calibration.parameter_hash_after != direct_weights:
            raise AssertionError("BN recalibration changed checkpoint weights")
        if calibration.non_bn_buffer_hash_after != direct_non_bn:
            raise AssertionError("BN recalibration changed a non-BN buffer")
        validation = evaluate(clone, validation_loader, device)
        conditions[mode] = {
            "validation": validation.to_dict(),
            "parameter_sha256": calibration.parameter_hash_after,
            "bn_buffer_sha256": calibration.bn_buffer_hash,
            "non_bn_buffer_sha256": calibration.non_bn_buffer_hash_after,
            "calibration": calibration.to_dict(),
            "model_mode_during_validation": "eval",
            "optimizer_parameter_point": "x"
            if config.optimizer == "schedulefree"
            else "standard",
            "autograd_during_calibration": False,
            "autograd_during_validation": False,
            "calibration_seed": calibration_seed,
        }

    hashes = {record["parameter_sha256"] for record in conditions.values()}
    if hashes != {direct_weights}:
        raise AssertionError("E2 conditions do not share identical weights")
    non_bn_hashes = {record["non_bn_buffer_sha256"] for record in conditions.values()}
    if non_bn_hashes != {direct_non_bn}:
        raise AssertionError("E2 conditions differ outside BN buffers")

    direct = conditions["direct"]["validation"]
    naive = conditions["naive_recalibration"]["validation"]
    correct = conditions["bn_only_recalibration"]["validation"]
    return {
        "schema_version": 1,
        "run_id": run_id,
        "optimizer": config.optimizer,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(payload["epoch"]),
        "checkpoint_optimizer_mode": payload["optimizer_mode"],
        "checkpoint_parameter_sha256": direct_weights,
        "calibration_data": "train-55000-only",
        "validation_data": "validation-5000-only",
        "test_set_accessed": False,
        "conditions": conditions,
        "paired_deltas": {
            "bn_only_minus_direct_accuracy": correct["accuracy"] - direct["accuracy"],
            "bn_only_minus_direct_nll": correct["loss"] - direct["loss"],
            "naive_minus_direct_accuracy": naive["accuracy"] - direct["accuracy"],
            "naive_minus_direct_nll": naive["loss"] - direct["loss"],
            "naive_minus_bn_only_accuracy": naive["accuracy"] - correct["accuracy"],
            "naive_minus_bn_only_nll": naive["loss"] - correct["loss"],
        },
    }


def _sample_sd(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _direction(values: list[float]) -> tuple[str, int]:
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    if positive == len(values):
        return "increase", positive
    if negative == len(values):
        return "decrease", negative
    return "mixed_or_zero", max(positive, negative)


def summarize_conditions(records: list[dict[str, Any]]) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    material_effects: dict[str, Any] = {}
    for method in METHOD_ORDER:
        method_records = [record for record in records if record["optimizer"] == method]
        if len(method_records) != 3:
            raise ValueError(f"E2 requires three records for {method}")
        for condition in CONDITION_ORDER:
            accuracies = [
                record["conditions"][condition]["validation"]["accuracy"]
                for record in method_records
            ]
            nlls = [
                record["conditions"][condition]["validation"]["loss"]
                for record in method_records
            ]
            summaries.append(
                {
                    "optimizer": method,
                    "condition": condition,
                    "seeds": [record["seed"] for record in method_records],
                    "mean_validation_accuracy": mean(accuracies),
                    "std_validation_accuracy": _sample_sd(accuracies),
                    "mean_validation_nll": mean(nlls),
                    "std_validation_nll": _sample_sd(nlls),
                }
            )

        accuracy_deltas = [
            record["paired_deltas"]["bn_only_minus_direct_accuracy"]
            for record in method_records
        ]
        nll_deltas = [
            record["paired_deltas"]["bn_only_minus_direct_nll"]
            for record in method_records
        ]
        accuracy_direction, accuracy_agreement = _direction(accuracy_deltas)
        nll_direction, nll_agreement = _direction(nll_deltas)
        mean_accuracy_delta = mean(accuracy_deltas)
        mean_nll_delta = mean(nll_deltas)
        accuracy_material = (
            accuracy_agreement == 3 and abs(mean_accuracy_delta) >= 0.002
        )
        nll_material = nll_agreement == 3 and abs(mean_nll_delta) >= 0.01
        material_effects[method] = {
            "bn_only_minus_direct_accuracy_by_seed": accuracy_deltas,
            "mean_accuracy_delta": mean_accuracy_delta,
            "accuracy_direction": accuracy_direction,
            "accuracy_direction_agreement": accuracy_agreement,
            "accuracy_material": accuracy_material,
            "bn_only_minus_direct_nll_by_seed": nll_deltas,
            "mean_nll_delta": mean_nll_delta,
            "nll_direction": nll_direction,
            "nll_direction_agreement": nll_agreement,
            "nll_material": nll_material,
            "preregistered_material_effect": accuracy_material or nll_material,
        }
    return {"condition_summaries": summaries, "material_effects": material_effects}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_bn_conditions(summaries: list[dict[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x = np.arange(len(METHOD_ORDER), dtype=float)
    width = 0.24
    colors = ("#7A7A7A", "#D9822B", "#1F6F8B")
    for index, condition in enumerate(CONDITION_ORDER):
        condition_rows = [
            next(
                row
                for row in summaries
                if row["optimizer"] == method and row["condition"] == condition
            )
            for method in METHOD_ORDER
        ]
        offset = (index - 1) * width
        axes[0].bar(
            x + offset,
            [row["mean_validation_accuracy"] * 100 for row in condition_rows],
            width,
            yerr=[row["std_validation_accuracy"] * 100 for row in condition_rows],
            capsize=3,
            label=CONDITION_LABELS[condition],
            color=colors[index],
        )
        axes[1].bar(
            x + offset,
            [row["mean_validation_nll"] for row in condition_rows],
            width,
            yerr=[row["std_validation_nll"] for row in condition_rows],
            capsize=3,
            label=CONDITION_LABELS[condition],
            color=colors[index],
        )
    labels = [METHOD_LABELS[method] for method in METHOD_ORDER]
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].set_ylabel("Validation NLL")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("E2: identical weights, different BatchNorm statistics")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_e2_analysis(
    records: list[dict[str, Any]],
    output_root: Path,
    *,
    source_lock_sha256: str,
) -> dict[str, Any]:
    summary = summarize_conditions(records)
    condition_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    for record in records:
        for condition in CONDITION_ORDER:
            condition_record = record["conditions"][condition]
            condition_rows.append(
                {
                    "run_id": record["run_id"],
                    "optimizer": record["optimizer"],
                    "learning_rate": record["learning_rate"],
                    "seed": record["seed"],
                    "checkpoint_epoch": record["checkpoint_epoch"],
                    "condition": condition,
                    "validation_accuracy": condition_record["validation"]["accuracy"],
                    "validation_nll": condition_record["validation"]["loss"],
                    "parameter_sha256": condition_record["parameter_sha256"],
                    "bn_buffer_sha256": condition_record["bn_buffer_sha256"],
                }
            )
        delta_rows.append(
            {
                "run_id": record["run_id"],
                "optimizer": record["optimizer"],
                "learning_rate": record["learning_rate"],
                "seed": record["seed"],
                **record["paired_deltas"],
            }
        )

    tables = output_root / "tables"
    figures = output_root / "figures"
    _write_csv(tables / "bn_conditions.csv", condition_rows)
    _write_csv(tables / "paired_deltas.csv", delta_rows)
    _write_csv(tables / "condition_summary.csv", summary["condition_summaries"])
    plot_bn_conditions(summary["condition_summaries"], figures / "bn_calibration.png")
    analysis = {
        "schema_version": 1,
        "status": "completed",
        "test_set_accessed": False,
        "source_e2_lock_sha256": source_lock_sha256,
        "run_count": len(records),
        "conditions": list(CONDITION_ORDER),
        "condition_summaries": summary["condition_summaries"],
        "material_effects": summary["material_effects"],
        "run_records": records,
    }
    write_json(output_root / "analysis.json", analysis)
    return analysis


def analyze_completed_e2_runs(
    *,
    plan_payload: dict[str, Any],
    bundle: DatasetBundle,
    device: torch.device,
    project_root: Path,
    output_root: Path,
    source_lock_sha256: str,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    plan = plan_payload.get("runs", [])
    if len(plan) != 6:
        raise ValueError("E2 analysis requires the six-run locked plan")
    records: list[dict[str, Any]] = []
    raw_path = output_root / "calibration" / "run_conditions.json"
    for index, spec in enumerate(plan, start=1):
        config = ExperimentConfig(
            **{
                key: value
                for key, value in spec["config"].items()
                if key in ExperimentConfig.__dataclass_fields__
            }
        )
        result_path = project_root / spec["result_path"]
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("status") != "completed"
            or result.get("run_kind") != "e2_formal"
            or result.get("selectable_for_e2") is not True
            or result.get("test_set_accessed") is not False
            or result.get("config_digest") != config.digest
            or result.get("completed_epochs") != config.epochs
        ):
            raise ValueError(f"invalid completed E2 result: {spec['run_id']}")
        checkpoint_path = Path(result["best"]["checkpoint"])
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_root / checkpoint_path
        expected_checkpoint = project_root / spec["checkpoint_dir"] / "best.pt"
        if checkpoint_path.resolve() != expected_checkpoint.resolve():
            raise ValueError("E2 result points to an unexpected best checkpoint")
        record = evaluate_checkpoint_conditions(
            run_id=spec["run_id"],
            config=config,
            checkpoint_path=checkpoint_path,
            bundle=bundle,
            device=device,
        )
        records.append(record)
        write_json(
            raw_path,
            {
                "schema_version": 1,
                "status": "running" if index < len(plan) else "completed",
                "test_set_accessed": False,
                "completed_runs": index,
                "total_runs": len(plan),
                "records": records,
            },
        )
        if progress_path is not None:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            progress["stage"] = "calibrating"
            progress["calibrated_runs"] = index
            progress["active_run_id"] = spec["run_id"] if index < len(plan) else None
            write_json(progress_path, progress)
    return write_e2_analysis(
        records,
        output_root,
        source_lock_sha256=source_lock_sha256,
    )
