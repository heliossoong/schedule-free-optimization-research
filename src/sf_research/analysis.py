from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from .access import manifest_digest


METHOD_ORDER = ("adamw_constant", "adamw_cosine", "schedulefree")
METHOD_LABELS = {
    "adamw_constant": "AdamW constant",
    "adamw_cosine": "AdamW cosine",
    "schedulefree": "Schedule-Free",
}


@dataclass(frozen=True)
class RecipeSummary:
    optimizer: str
    learning_rate: float
    seeds: tuple[int, ...]
    run_count: int
    threshold_reached_count: int
    mean_best_validation_accuracy: float
    std_best_validation_accuracy: float
    mean_checkpoint_validation_nll: float
    mean_best_epoch: float
    mean_threshold_epoch: float | None
    std_threshold_epoch: float | None
    mean_threshold_seconds: float | None
    std_threshold_seconds: float | None
    mean_end_to_end_seconds: float
    std_end_to_end_seconds: float
    mean_training_throughput: float
    mean_optimizer_state_bytes: float
    max_gradient_l2: float
    max_positive_loss_jump: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        raise ValueError("cannot average an empty sequence")
    return statistics.mean(items)


def _sample_std(values: Iterable[float]) -> float:
    items = list(values)
    if len(items) < 2:
        return 0.0
    return statistics.stdev(items)


def _assert_finite_metrics(payload: Any, path: str = "root") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite_metrics(value, f"{path}.{key}")
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _assert_finite_metrics(value, f"{path}[{index}]")
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise FloatingPointError(f"non-finite metric at {path}")


def load_and_validate_e1_runs(
    runs_dir: str | Path,
    run_plan_path: str | Path,
    locked_manifest_path: str | Path,
) -> list[dict[str, Any]]:
    plan = json.loads(Path(run_plan_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(locked_manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") != "locked":
        raise ValueError("E1 analysis requires the locked manifest")
    if manifest.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError("locked manifest digest is invalid")
    if manifest.get("test_set_accessed") is not False:
        raise ValueError("E1 analysis cannot proceed after test access")
    if plan.get("run_count") != 27 or len(plan.get("runs", [])) != 27:
        raise ValueError("E1 plan must contain exactly 27 runs")

    loaded: list[dict[str, Any]] = []
    for spec in plan["runs"]:
        path = Path(runs_dir) / f"{spec['run_id']}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing E1 result: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if run.get("status") != "completed" or run.get("completed_epochs") != 14:
            raise ValueError(f"incomplete formal run: {spec['run_id']}")
        if run.get("run_kind") != "formal" or run.get("selectable_for_e1") is not True:
            raise ValueError(f"non-formal result in E1: {spec['run_id']}")
        if run.get("failure") is not None or run.get("test_set_accessed") is not False:
            raise ValueError(f"failed or test-contaminated E1 run: {spec['run_id']}")
        if run.get("config_digest") != spec["config_digest"]:
            raise ValueError(f"config digest mismatch: {spec['run_id']}")
        if len(run.get("epochs", [])) != config["epochs"]:
            raise ValueError(f"epoch count mismatch: {spec['run_id']}")
        if run.get("train_indices_sha256") != manifest["data"]["train_indices_sha256"]:
            raise ValueError(f"train split mismatch: {spec['run_id']}")
        if run.get("validation_indices_sha256") != manifest["data"][
            "validation_indices_sha256"
        ]:
            raise ValueError(f"validation split mismatch: {spec['run_id']}")
        seed = str(config["seed"])
        if run.get("initial_model_sha256") != manifest["model"][
            "initialization_sha256_by_seed"
        ][seed]:
            raise ValueError(f"initialization mismatch: {spec['run_id']}")
        registered_orders = manifest["common_protocol"][
            "batch_order_sha256_by_seed_epoch"
        ][seed]
        if run.get("epoch_batch_order_sha256") != registered_orders:
            raise ValueError(f"batch order mismatch: {spec['run_id']}")
        _assert_finite_metrics(run)
        run["run_id"] = spec["run_id"]
        run["result_path"] = str(path)
        loaded.append(run)
    if len({run["run_id"] for run in loaded}) != 27:
        raise ValueError("duplicate E1 run identifiers")
    return loaded


def flatten_run(run: dict[str, Any]) -> dict[str, Any]:
    config = run["config"]
    best = run["best"]
    threshold = run["threshold"]
    timing = run["timing"]
    epochs = run["epochs"]
    return {
        "run_id": run["run_id"],
        "optimizer": config["optimizer"],
        "learning_rate": config["learning_rate"],
        "seed": config["seed"],
        "best_validation_accuracy": best["validation_accuracy"],
        "checkpoint_validation_nll": best["validation_nll"],
        "best_epoch": best["epoch"],
        "threshold_reached": threshold["epoch"] is not None,
        "threshold_epoch": threshold["epoch"],
        "threshold_train_validation_seconds": threshold[
            "train_plus_validation_seconds"
        ],
        "pure_training_seconds": timing["pure_training_seconds"],
        "train_eval_diagnostic_seconds": timing["train_eval_diagnostic_seconds"],
        "validation_seconds": timing["validation_seconds"],
        "end_to_end_seconds": timing["end_to_end_seconds"],
        "mean_training_throughput": _mean(
            epoch["train_y"]["samples_per_second"] for epoch in epochs
        ),
        "optimizer_state_numel": epochs[-1]["train_y"]["optimizer_tensor_numel"],
        "optimizer_state_bytes": epochs[-1]["train_y"]["optimizer_tensor_bytes"],
        "optimizer_scalar_count": epochs[-1]["train_y"]["optimizer_scalar_count"],
        "max_gradient_l2": max(
            epoch["train_y"]["max_gradient_l2"] for epoch in epochs
        ),
        "max_positive_loss_jump": max(
            epoch["train_y"]["max_positive_loss_jump"] for epoch in epochs
        ),
        "max_parameter_l2": max(epoch["train_y"]["parameter_l2"] for epoch in epochs),
        "final_train_eval_accuracy": epochs[-1]["train_eval_x"]["accuracy"],
        "final_validation_accuracy": epochs[-1]["validation_x"]["accuracy"],
        "final_train_validation_accuracy_gap": epochs[-1][
            "train_validation_accuracy_gap"
        ],
        "checkpoint_path": best["checkpoint"],
        "config_digest": run["config_digest"],
        "result_path": run["result_path"],
        "test_set_accessed": run["test_set_accessed"],
    }


def flatten_epochs(run: dict[str, Any]) -> list[dict[str, Any]]:
    config = run["config"]
    rows: list[dict[str, Any]] = []
    for epoch in run["epochs"]:
        rows.append(
            {
                "run_id": run["run_id"],
                "optimizer": config["optimizer"],
                "learning_rate": config["learning_rate"],
                "seed": config["seed"],
                "epoch": epoch["epoch"],
                "learning_rate_start": epoch["learning_rate_start"],
                "learning_rate_end": epoch["learning_rate_end"],
                "train_y_nll": epoch["train_y"]["loss"],
                "train_y_accuracy": epoch["train_y"]["accuracy"],
                "train_eval_x_nll": epoch["train_eval_x"]["loss"],
                "train_eval_x_accuracy": epoch["train_eval_x"]["accuracy"],
                "validation_x_nll": epoch["validation_x"]["loss"],
                "validation_x_accuracy": epoch["validation_x"]["accuracy"],
                "train_validation_accuracy_gap": epoch[
                    "train_validation_accuracy_gap"
                ],
                "train_validation_nll_gap": epoch["train_validation_nll_gap"],
                "training_seconds": epoch["train_y"]["seconds"],
                "validation_seconds": epoch["validation_x"]["seconds"],
                "training_throughput": epoch["train_y"]["samples_per_second"],
                "max_gradient_l2": epoch["train_y"]["max_gradient_l2"],
                "mean_gradient_l2": epoch["train_y"]["mean_gradient_l2"],
                "parameter_l2_y": epoch["train_y"]["parameter_l2"],
                "parameter_l2_x": epoch["validation_x"]["parameter_l2"],
                "max_positive_loss_jump": epoch["train_y"][
                    "max_positive_loss_jump"
                ],
                "optimizer_state_numel": epoch["train_y"]["optimizer_tensor_numel"],
                "optimizer_state_bytes": epoch["train_y"]["optimizer_tensor_bytes"],
                "batch_order_sha256": epoch["batch_order_sha256"],
            }
        )
    return rows


def summarize_recipes(run_rows: list[dict[str, Any]]) -> list[RecipeSummary]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["optimizer"], row["learning_rate"])].append(row)
    summaries: list[RecipeSummary] = []
    for method in METHOD_ORDER:
        learning_rates = sorted(lr for candidate, lr in grouped if candidate == method)
        for learning_rate in learning_rates:
            rows = sorted(grouped[(method, learning_rate)], key=lambda row: row["seed"])
            if len(rows) != 3:
                raise ValueError(f"recipe must have three seeds: {method}/{learning_rate}")
            reached = [row for row in rows if row["threshold_reached"]]
            threshold_epochs = [row["threshold_epoch"] for row in reached]
            threshold_seconds = [
                row["threshold_train_validation_seconds"] for row in reached
            ]
            summaries.append(
                RecipeSummary(
                    optimizer=method,
                    learning_rate=learning_rate,
                    seeds=tuple(row["seed"] for row in rows),
                    run_count=len(rows),
                    threshold_reached_count=len(reached),
                    mean_best_validation_accuracy=_mean(
                        row["best_validation_accuracy"] for row in rows
                    ),
                    std_best_validation_accuracy=_sample_std(
                        row["best_validation_accuracy"] for row in rows
                    ),
                    mean_checkpoint_validation_nll=_mean(
                        row["checkpoint_validation_nll"] for row in rows
                    ),
                    mean_best_epoch=_mean(row["best_epoch"] for row in rows),
                    mean_threshold_epoch=(
                        None if not threshold_epochs else _mean(threshold_epochs)
                    ),
                    std_threshold_epoch=(
                        None if not threshold_epochs else _sample_std(threshold_epochs)
                    ),
                    mean_threshold_seconds=(
                        None if not threshold_seconds else _mean(threshold_seconds)
                    ),
                    std_threshold_seconds=(
                        None if not threshold_seconds else _sample_std(threshold_seconds)
                    ),
                    mean_end_to_end_seconds=_mean(
                        row["end_to_end_seconds"] for row in rows
                    ),
                    std_end_to_end_seconds=_sample_std(
                        row["end_to_end_seconds"] for row in rows
                    ),
                    mean_training_throughput=_mean(
                        row["mean_training_throughput"] for row in rows
                    ),
                    mean_optimizer_state_bytes=_mean(
                        row["optimizer_state_bytes"] for row in rows
                    ),
                    max_gradient_l2=max(row["max_gradient_l2"] for row in rows),
                    max_positive_loss_jump=max(
                        row["max_positive_loss_jump"] for row in rows
                    ),
                )
            )
    if len(summaries) != 9:
        raise ValueError("E1 must produce nine recipe summaries")
    return summaries


def select_recipe(
    summaries: list[RecipeSummary], close_accuracy_absolute: float = 0.001
) -> tuple[RecipeSummary, dict[str, Any]]:
    if not summaries:
        raise ValueError("cannot select from an empty recipe set")
    best_accuracy = max(summary.mean_best_validation_accuracy for summary in summaries)
    close = [
        summary
        for summary in summaries
        if best_accuracy - summary.mean_best_validation_accuracy
        <= close_accuracy_absolute + 1e-15
    ]
    selected = min(
        close,
        key=lambda summary: (
            summary.mean_checkpoint_validation_nll,
            summary.std_best_validation_accuracy,
            -summary.threshold_reached_count,
            math.inf
            if summary.mean_threshold_epoch is None
            else summary.mean_threshold_epoch,
            math.inf
            if summary.mean_threshold_seconds is None
            else summary.mean_threshold_seconds,
            summary.learning_rate,
        ),
    )
    audit = {
        "maximum_mean_best_validation_accuracy": best_accuracy,
        "close_accuracy_absolute": close_accuracy_absolute,
        "close_candidates": [
            {
                "optimizer": summary.optimizer,
                "learning_rate": summary.learning_rate,
                "mean_best_validation_accuracy": summary.mean_best_validation_accuracy,
                "mean_checkpoint_validation_nll": summary.mean_checkpoint_validation_nll,
            }
            for summary in close
        ],
        "tie_breakers": [
            "lowest mean checkpoint validation NLL",
            "lowest sample SD of best validation accuracy",
            "highest threshold reach count",
            "lowest mean threshold epoch",
            "lowest mean threshold train+validation seconds",
            "lower learning rate only as deterministic final fallback",
        ],
    }
    return selected, audit


def select_per_optimizer(
    summaries: list[RecipeSummary], close_accuracy_absolute: float = 0.001
) -> tuple[list[RecipeSummary], dict[str, Any]]:
    selected: list[RecipeSummary] = []
    audits: dict[str, Any] = {}
    for method in METHOD_ORDER:
        candidates = [summary for summary in summaries if summary.optimizer == method]
        choice, audit = select_recipe(candidates, close_accuracy_absolute)
        selected.append(choice)
        audits[method] = audit
    return selected, audits


def find_instability_case(run_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not run_rows:
        raise ValueError("cannot find instability case in empty results")
    row = max(run_rows, key=lambda item: item["max_positive_loss_jump"])
    return {
        "selection_rule": "largest recorded positive batch-loss jump; no non-finite runs",
        "run_id": row["run_id"],
        "optimizer": row["optimizer"],
        "learning_rate": row["learning_rate"],
        "seed": row["seed"],
        "max_positive_loss_jump": row["max_positive_loss_jump"],
        "max_gradient_l2": row["max_gradient_l2"],
        "best_validation_accuracy": row["best_validation_accuracy"],
        "checkpoint_validation_nll": row["checkpoint_validation_nll"],
    }
