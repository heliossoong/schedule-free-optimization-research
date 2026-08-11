#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = ("adamw_constant", "adamw_cosine", "schedulefree")
METHOD_LABELS = {
    "adamw_constant": "AdamW constant",
    "adamw_cosine": "AdamW cosine",
    "schedulefree": "Schedule-Free",
}
COLORS = {
    "adamw_constant": "#7A7A7A",
    "adamw_cosine": "#3A78B4",
    "schedulefree": "#D9822B",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    e1 = json.loads((PROJECT_ROOT / "results/e1/analysis.json").read_text())
    e2 = json.loads((PROJECT_ROOT / "results/e2/analysis.json").read_text())
    test = json.loads((PROJECT_ROOT / "results/final_test/results.json").read_text())
    if test.get("status") != "completed" or test.get("test_set_accessed") is not True:
        raise ValueError("final test is incomplete")
    if test.get("selection_changed_after_test") is not False:
        raise ValueError("test unexpectedly changed selection")

    test_summaries = {
        (row["experiment"], row["optimizer"], row["condition"]): row
        for row in test["summaries"]
    }
    complete_rows: list[dict] = []
    for summary in e1["selected_per_optimizer"]:
        test_summary = test_summaries[
            ("E1", summary["optimizer"], "selected_checkpoint")
        ]
        complete_rows.append(
            {
                "experiment": "E1",
                "optimizer": summary["optimizer"],
                "condition": "selected_checkpoint",
                "learning_rate": summary["learning_rate"],
                "mean_validation_accuracy": summary["mean_best_validation_accuracy"],
                "std_validation_accuracy": summary["std_best_validation_accuracy"],
                "mean_validation_nll": summary["mean_checkpoint_validation_nll"],
                "mean_threshold_epoch": summary["mean_threshold_epoch"],
                "mean_threshold_seconds": summary["mean_threshold_seconds"],
                "mean_full_end_to_end_seconds": summary["mean_end_to_end_seconds"],
                "mean_test_accuracy": test_summary["mean_test_accuracy"],
                "std_test_accuracy": test_summary["std_test_accuracy"],
                "mean_test_nll": test_summary["mean_test_nll"],
                "std_test_nll": test_summary["std_test_nll"],
                "selection_scope": "fair E1 comparison; selected before test",
            }
        )
    for condition_summary in e2["condition_summaries"]:
        if condition_summary["condition"] not in {"direct", "bn_only_recalibration"}:
            continue
        key = (
            "E2",
            condition_summary["optimizer"],
            condition_summary["condition"],
        )
        test_summary = test_summaries[key]
        complete_rows.append(
            {
                "experiment": "E2",
                "optimizer": condition_summary["optimizer"],
                "condition": condition_summary["condition"],
                "learning_rate": test_summary["learning_rate"],
                "mean_validation_accuracy": condition_summary[
                    "mean_validation_accuracy"
                ],
                "std_validation_accuracy": condition_summary[
                    "std_validation_accuracy"
                ],
                "mean_validation_nll": condition_summary["mean_validation_nll"],
                "mean_threshold_epoch": "NA",
                "mean_threshold_seconds": "NA",
                "mean_full_end_to_end_seconds": "NA",
                "mean_test_accuracy": test_summary["mean_test_accuracy"],
                "std_test_accuracy": test_summary["std_test_accuracy"],
                "mean_test_nll": test_summary["mean_test_nll"],
                "std_test_nll": test_summary["std_test_nll"],
                "selection_scope": "BN ablation; no BN-specific LR search",
            }
        )
    _write_csv(
        PROJECT_ROOT / "results/final_test/complete_comparison.csv", complete_rows
    )

    rows = test["rows"]
    bn_deltas: dict[str, dict] = {}
    for optimizer in ("schedulefree", "adamw_constant"):
        direct = {
            row["seed"]: row
            for row in rows
            if row["experiment"] == "E2"
            and row["optimizer"] == optimizer
            and row["condition"] == "direct"
        }
        recal = {
            row["seed"]: row
            for row in rows
            if row["experiment"] == "E2"
            and row["optimizer"] == optimizer
            and row["condition"] == "bn_only_recalibration"
        }
        accuracy = [
            recal[seed]["test_accuracy"] - direct[seed]["test_accuracy"]
            for seed in sorted(direct)
        ]
        nll = [
            recal[seed]["test_nll"] - direct[seed]["test_nll"]
            for seed in sorted(direct)
        ]
        bn_deltas[optimizer] = {
            "accuracy_by_seed": accuracy,
            "mean_accuracy_delta": mean(accuracy),
            "nll_by_seed": nll,
            "mean_nll_delta": mean(nll),
            "accuracy_material_at_validation_threshold": abs(mean(accuracy)) >= 0.002,
            "nll_material_at_validation_threshold": abs(mean(nll)) >= 0.01,
        }

    e1_summaries = [
        test_summaries[("E1", method, "selected_checkpoint")]
        for method in METHOD_ORDER
    ]
    x = np.arange(3)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors = [COLORS[method] for method in METHOD_ORDER]
    axes[0].bar(
        x,
        [item["mean_test_accuracy"] * 100 for item in e1_summaries],
        yerr=[item["std_test_accuracy"] * 100 for item in e1_summaries],
        color=colors,
        capsize=4,
    )
    axes[1].bar(
        x,
        [item["mean_test_nll"] for item in e1_summaries],
        yerr=[item["std_test_nll"] for item in e1_summaries],
        color=colors,
        capsize=4,
    )
    labels = [METHOD_LABELS[method] for method in METHOD_ORDER]
    for axis in axes:
        axis.set_xticks(x, labels, rotation=16, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_ylabel("Test NLL")
    figure.suptitle("E1 locked checkpoints: final FashionMNIST test")
    figure.tight_layout()
    figure.savefig(
        PROJECT_ROOT / "results/final_test/final_test_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    methods = ("schedulefree", "adamw_constant")
    positions = np.arange(2)
    for seed, marker in zip((0, 1, 2), ("o", "s", "^"), strict=True):
        axes[0].scatter(
            positions,
            [bn_deltas[method]["accuracy_by_seed"][seed] * 100 for method in methods],
            label=f"seed {seed}",
            marker=marker,
            s=55,
        )
        axes[1].scatter(
            positions,
            [bn_deltas[method]["nll_by_seed"][seed] for method in methods],
            label=f"seed {seed}",
            marker=marker,
            s=55,
        )
    for axis in axes:
        axis.axhline(0, color="#555555", linewidth=1)
        axis.set_xticks(positions, [METHOD_LABELS[method] for method in methods])
        axis.grid(axis="y", alpha=0.25)
    axes[0].axhline(0.2, color="#A33", linestyle="--", linewidth=1)
    axes[0].axhline(-0.2, color="#A33", linestyle="--", linewidth=1)
    axes[1].axhline(0.01, color="#A33", linestyle="--", linewidth=1)
    axes[1].axhline(-0.01, color="#A33", linestyle="--", linewidth=1)
    axes[0].set_ylabel("BN-only − direct test accuracy (pp)")
    axes[1].set_ylabel("BN-only − direct test NLL")
    axes[0].legend(frameon=False)
    figure.suptitle("E2 paired test deltas; dashed lines show registered magnitude thresholds")
    figure.tight_layout()
    figure.savefig(
        PROJECT_ROOT / "results/final_test/bn_test_deltas.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    analysis = {
        "schema_version": 1,
        "status": "completed",
        "test_set_accessed": True,
        "test_results_used_for_selection": False,
        "selection_changed_after_test": False,
        "e1_test_summaries": e1_summaries,
        "e2_bn_test_deltas": bn_deltas,
        "interpretation": {
            "rq1": "Schedule-Free remains fastest to the validation threshold.",
            "rq2": "Faster threshold attainment did not imply the best mean test accuracy; cosine ranked highest on test accuracy.",
            "rq3": "BN-only test deltas remained below the registered validation effect magnitudes for both optimizers.",
        },
    }
    write_json(PROJECT_ROOT / "results/final_test/analysis.json", analysis)
    print(json.dumps(analysis["interpretation"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
