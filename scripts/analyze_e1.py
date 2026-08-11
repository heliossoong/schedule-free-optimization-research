#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sf_research.access import file_sha256, manifest_digest
from sf_research.analysis import (
    METHOD_LABELS,
    METHOD_ORDER,
    RecipeSummary,
    find_instability_case,
    flatten_epochs,
    flatten_run,
    load_and_validate_e1_runs,
    select_per_optimizer,
    select_recipe,
    summarize_recipes,
)
from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "adamw_constant": "#0072B2",
    "adamw_cosine": "#D55E00",
    "schedulefree": "#009E73",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and lock completed E1 results")
    parser.add_argument(
        "--runs-dir", type=Path, default=PROJECT_ROOT / "results" / "e1" / "runs"
    )
    parser.add_argument(
        "--run-plan",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "e1_run_plan.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results" / "e1"
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checkpoint_record(
    run: dict[str, Any], output_root: Path
) -> dict[str, Any]:
    checkpoint = Path(run["best"]["checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["config_digest"] != run["config_digest"]:
        raise ValueError(f"checkpoint config mismatch: {run['run_id']}")
    if int(payload["epoch"]) != int(run["best"]["epoch"]):
        raise ValueError(f"checkpoint epoch mismatch: {run['run_id']}")
    if payload["metrics"]["validation_accuracy"] != run["best"][
        "validation_accuracy"
    ] or payload["metrics"]["validation_nll"] != run["best"]["validation_nll"]:
        raise ValueError(f"checkpoint metric mismatch: {run['run_id']}")
    optimizer = run["config"]["optimizer"]
    expected_mode = "eval" if optimizer == "schedulefree" else "standard"
    if payload["optimizer_mode"] != expected_mode:
        raise ValueError(f"checkpoint optimizer mode mismatch: {run['run_id']}")
    if optimizer == "schedulefree":
        groups = payload["optimizer_state_dict"]["param_groups"]
        if not groups or any(bool(group.get("train_mode", True)) for group in groups):
            raise ValueError(f"Schedule-Free checkpoint is not at x/eval: {run['run_id']}")
    try:
        relative = checkpoint.relative_to(PROJECT_ROOT)
    except ValueError:
        relative = checkpoint
    return {
        "seed": run["config"]["seed"],
        "run_id": run["run_id"],
        "path": str(relative),
        "sha256": file_sha256(checkpoint),
        "epoch": run["best"]["epoch"],
        "validation_accuracy": run["best"]["validation_accuracy"],
        "validation_nll": run["best"]["validation_nll"],
        "optimizer_mode": payload["optimizer_mode"],
        "parameter_point": "x",
    }


def selected_runs(
    runs: list[dict[str, Any]], selected: list[RecipeSummary]
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for summary in selected:
        output[summary.optimizer] = sorted(
            [
                run
                for run in runs
                if run["config"]["optimizer"] == summary.optimizer
                and run["config"]["learning_rate"] == summary.learning_rate
            ],
            key=lambda run: run["config"]["seed"],
        )
        if len(output[summary.optimizer]) != 3:
            raise ValueError("selected recipe does not have three run records")
    return output


def plot_learning_curves(
    chosen_runs: dict[str, list[dict[str, Any]]], path: Path
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    metrics = (
        ("validation_x", "accuracy", "Validation accuracy (%)"),
        ("validation_x", "loss", "Validation NLL"),
        ("train_y", "loss", "Train-y NLL"),
    )
    for method in METHOD_ORDER:
        runs = chosen_runs[method]
        epochs = np.arange(1, len(runs[0]["epochs"]) + 1)
        for axis, (scope, key, label) in zip(axes, metrics, strict=True):
            values = np.asarray(
                [[epoch[scope][key] for epoch in run["epochs"]] for run in runs],
                dtype=float,
            )
            if key == "accuracy":
                values *= 100.0
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1)
            axis.plot(
                epochs,
                mean,
                color=COLORS[method],
                linewidth=2,
                marker="o",
                markersize=3,
                label=METHOD_LABELS[method],
            )
            axis.fill_between(
                epochs, mean - std, mean + std, color=COLORS[method], alpha=0.14
            )
            axis.set_xlabel("Epoch")
            axis.set_ylabel(label)
            axis.set_xticks((1, 3, 5, 7, 9, 11, 14))
    axes[0].axhline(90.0, color="#555555", linestyle="--", linewidth=1, label="90% threshold")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("E1 selected recipes: mean ± sample SD across three seeds")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_threshold_wall_clock(selected: list[RecipeSummary], path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    labels = [METHOD_LABELS[summary.optimizer] for summary in selected]
    colors = [COLORS[summary.optimizer] for summary in selected]
    x = np.arange(len(selected))
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    panels = (
        (
            [summary.mean_threshold_epoch for summary in selected],
            [summary.std_threshold_epoch for summary in selected],
            "Epoch to 90%",
        ),
        (
            [summary.mean_threshold_seconds for summary in selected],
            [summary.std_threshold_seconds for summary in selected],
            "Train + validation time to 90% (s)",
        ),
        (
            [summary.mean_end_to_end_seconds for summary in selected],
            [summary.std_end_to_end_seconds for summary in selected],
            "Full 14-epoch end-to-end time (s)",
        ),
    )
    for axis, (values, errors, ylabel) in zip(axes, panels, strict=True):
        bars = axis.bar(
            x,
            values,
            yerr=errors,
            capsize=4,
            color=colors,
            edgecolor="#333333",
            linewidth=0.6,
        )
        axis.set_xticks(x, labels, rotation=18, ha="right")
        axis.set_ylabel(ylabel)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    figure.suptitle("Optimization speed and full-budget wall-clock (mean ± sample SD)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_stability(run_rows: list[dict[str, Any]], path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for method in METHOD_ORDER:
        for lr in sorted(
            {row["learning_rate"] for row in run_rows if row["optimizer"] == method}
        ):
            grouped[(method, lr)] = sorted(
                [
                    row
                    for row in run_rows
                    if row["optimizer"] == method and row["learning_rate"] == lr
                ],
                key=lambda row: row["seed"],
            )
    keys = list(grouped)
    labels = [f"{METHOD_LABELS[method]}\n{lr:g}" for method, lr in keys]
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    for index, (method, lr) in enumerate(keys):
        rows = grouped[(method, lr)]
        offsets = (-0.12, 0.0, 0.12)
        axes[0].scatter(
            [index + offset for offset in offsets],
            [row["max_positive_loss_jump"] for row in rows],
            color=COLORS[method],
            marker="o",
            s=42,
        )
        axes[1].scatter(
            [index + offset for offset in offsets],
            [row["max_gradient_l2"] for row in rows],
            color=COLORS[method],
            marker="o",
            s=42,
        )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Maximum positive batch-loss jump (log scale)")
    axes[1].set_ylabel("Maximum pre-update global gradient L2")
    for axis in axes:
        axis.set_xticks(range(len(keys)), labels, rotation=42, ha="right")
        axis.set_xlabel("Optimizer and learning rate")
    figure.suptitle("E1 stability diagnostics; each point is one seed")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    table_dir = args.output_root / "tables"
    figure_dir = args.output_root / "figures"
    selection_lock = args.output_root / "selection.locked.json"
    if selection_lock.exists():
        raise FileExistsError("E1 selection lock already exists; refusing to overwrite")

    runs = load_and_validate_e1_runs(args.runs_dir, args.run_plan, args.manifest)
    run_rows = [flatten_run(run) for run in runs]
    epoch_rows = [row for run in runs for row in flatten_epochs(run)]
    summaries = summarize_recipes(run_rows)
    selected, selection_audits = select_per_optimizer(summaries)
    validation_preferred, validation_audit = select_recipe(selected)
    instability_case = find_instability_case(run_rows)
    chosen_runs = selected_runs(runs, selected)

    runs_csv = table_dir / "runs.csv"
    epochs_csv = table_dir / "epoch_metrics.csv"
    summary_csv = table_dir / "recipe_summary.csv"
    selected_csv = table_dir / "selected_recipes.csv"
    summary_rows = [
        {**summary.to_dict(), "seeds": ";".join(map(str, summary.seeds))}
        for summary in summaries
    ]
    selected_rows = [
        {
            **summary.to_dict(),
            "seeds": ";".join(map(str, summary.seeds)),
            "selection_scope": "within_optimizer",
        }
        for summary in selected
    ]
    write_csv(runs_csv, run_rows)
    write_csv(epochs_csv, epoch_rows)
    write_csv(summary_csv, summary_rows)
    write_csv(selected_csv, selected_rows)

    learning_curve = figure_dir / "learning_curves.png"
    threshold_wall_clock = figure_dir / "threshold_wall_clock.png"
    stability = figure_dir / "stability_diagnostics.png"
    plot_learning_curves(chosen_runs, learning_curve)
    plot_threshold_wall_clock(selected, threshold_wall_clock)
    plot_stability(run_rows, stability)

    launch = json.loads((args.output_root / "launch.json").read_text(encoding="utf-8"))
    progress = json.loads((args.output_root / "progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "completed" or progress.get("completed_runs") != 27:
        raise ValueError("matrix progress is not complete")
    analysis_path = args.output_root / "analysis.json"
    analysis = {
        "schema_version": 1,
        "status": "completed",
        "test_set_accessed": False,
        "source_manifest_sha256": json.loads(args.manifest.read_text(encoding="utf-8"))[
            "manifest_sha256"
        ],
        "run_count": len(runs),
        "epoch_row_count": len(epoch_rows),
        "matrix_started_at": launch["started_at"],
        "matrix_wall_clock_seconds": sum(row["end_to_end_seconds"] for row in run_rows),
        "all_metrics_finite": True,
        "failures": [],
        "recipe_summaries": [summary.to_dict() for summary in summaries],
        "selected_per_optimizer": [summary.to_dict() for summary in selected],
        "selection_audits": selection_audits,
        "validation_preferred_recipe": validation_preferred.to_dict(),
        "validation_preferred_audit": validation_audit,
        "instability_case": instability_case,
        "interpretation_boundary": {
            "rq1": "validation-only optimization speed; test not accessed",
            "rq2": "best validation accuracy/NLL and full-budget cost only; final generalization pending",
            "rq3": "not addressed by E1; requires E2 BatchNorm ablation",
        },
    }
    write_json(analysis_path, analysis)

    checkpoints: dict[str, list[dict[str, Any]]] = {}
    for method in METHOD_ORDER:
        checkpoints[method] = [
            checkpoint_record(run, args.output_root) for run in chosen_runs[method]
        ]
    artifact_paths = (
        runs_csv,
        epochs_csv,
        summary_csv,
        selected_csv,
        analysis_path,
        learning_curve,
        threshold_wall_clock,
        stability,
    )
    lock_payload = {
        "schema_version": 1,
        "status": "locked",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_set_accessed": False,
        "source_e1_manifest": str(args.manifest.relative_to(PROJECT_ROOT)),
        "source_e1_manifest_file_sha256": file_sha256(args.manifest),
        "source_e1_manifest_sha256": json.loads(args.manifest.read_text(encoding="utf-8"))[
            "manifest_sha256"
        ],
        "selection_rule": {
            "primary": "mean best validation accuracy",
            "close_accuracy_absolute": 0.001,
            "tie_breakers": [
                "mean checkpoint validation NLL",
                "sample SD of best validation accuracy",
                "threshold reach count",
                "mean threshold epoch",
                "mean threshold train+validation seconds",
            ],
            "test_metrics_allowed": False,
        },
        "input_results_sha256": {
            run["run_id"]: file_sha256(run["result_path"]) for run in runs
        },
        "selected_recipes": {
            summary.optimizer: {
                "learning_rate": summary.learning_rate,
                "summary": summary.to_dict(),
                "checkpoints": checkpoints[summary.optimizer],
            }
            for summary in selected
        },
        "validation_preferred_recipe": validation_preferred.to_dict(),
        "validation_preferred_audit": validation_audit,
        "e2_registered_learning_rates": {
            "schedulefree": next(
                summary.learning_rate
                for summary in selected
                if summary.optimizer == "schedulefree"
            ),
            "adamw_constant_negative_control": next(
                summary.learning_rate
                for summary in selected
                if summary.optimizer == "adamw_constant"
            ),
        },
        "instability_case": instability_case,
        "analysis_artifacts_sha256": {
            str(path.relative_to(PROJECT_ROOT)): file_sha256(path) for path in artifact_paths
        },
        "analysis_implementation_sha256": {
            "src/sf_research/analysis.py": file_sha256(
                PROJECT_ROOT / "src" / "sf_research" / "analysis.py"
            ),
            "scripts/analyze_e1.py": file_sha256(Path(__file__)),
        },
        "manifest_sha256": None,
    }
    lock_payload["manifest_sha256"] = manifest_digest(lock_payload)
    write_json(selection_lock, lock_payload)
    selection_lock.chmod(0o444)
    print(f"validated runs: {len(runs)}")
    print(f"epoch rows: {len(epoch_rows)}")
    print(
        "selected: "
        + ", ".join(
            f"{summary.optimizer}=lr{summary.learning_rate:g}" for summary in selected
        )
    )
    print(f"validation preferred: {validation_preferred.optimizer}")
    print(f"instability case: {instability_case['run_id']}")
    print(f"selection lock: {selection_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
