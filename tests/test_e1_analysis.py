from __future__ import annotations

from pathlib import Path

from sf_research.analysis import (
    RecipeSummary,
    flatten_run,
    load_and_validate_e1_runs,
    select_per_optimizer,
    select_recipe,
    summarize_recipes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def summary(lr: float, accuracy: float, nll: float, sd: float) -> RecipeSummary:
    return RecipeSummary(
        optimizer="schedulefree",
        learning_rate=lr,
        seeds=(0, 1, 2),
        run_count=3,
        threshold_reached_count=3,
        mean_best_validation_accuracy=accuracy,
        std_best_validation_accuracy=sd,
        mean_checkpoint_validation_nll=nll,
        mean_best_epoch=10.0,
        mean_threshold_epoch=3.0,
        std_threshold_epoch=0.0,
        mean_threshold_seconds=30.0,
        std_threshold_seconds=1.0,
        mean_end_to_end_seconds=190.0,
        std_end_to_end_seconds=2.0,
        mean_training_throughput=4900.0,
        mean_optimizer_state_bytes=3_372_368.0,
        max_gradient_l2=34.0,
        max_positive_loss_jump=0.5,
    )


def test_close_accuracy_rule_uses_nll_before_standard_deviation() -> None:
    higher_accuracy = summary(0.001, 0.9300, 0.230, 0.001)
    close_better_nll = summary(0.0025, 0.9295, 0.205, 0.010)
    selected, audit = select_recipe([higher_accuracy, close_better_nll], 0.001)
    assert selected.learning_rate == 0.0025
    assert len(audit["close_candidates"]) == 2


def test_accuracy_outside_close_band_remains_primary() -> None:
    higher_accuracy = summary(0.001, 0.9300, 0.250, 0.010)
    lower_accuracy = summary(0.0025, 0.9289, 0.190, 0.001)
    selected, _ = select_recipe([higher_accuracy, lower_accuracy], 0.001)
    assert selected.learning_rate == 0.001


def test_actual_e1_integrity_and_registered_selection() -> None:
    runs = load_and_validate_e1_runs(
        PROJECT_ROOT / "results" / "e1" / "runs",
        PROJECT_ROOT / "results" / "preregistration" / "e1_run_plan.json",
        PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    rows = [flatten_run(run) for run in runs]
    summaries = summarize_recipes(rows)
    selected, _ = select_per_optimizer(summaries)
    assert len(runs) == 27
    assert [(item.optimizer, item.learning_rate) for item in selected] == [
        ("adamw_constant", 0.001),
        ("adamw_cosine", 0.003),
        ("schedulefree", 0.005),
    ]
