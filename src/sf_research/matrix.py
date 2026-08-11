from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import ExperimentConfig


@dataclass(frozen=True)
class E1RunSpec:
    run_id: str
    optimizer: str
    learning_rate: float
    seed: int
    config: dict[str, Any]
    config_digest: str
    result_path: str
    checkpoint_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class E2RunSpec:
    run_id: str
    optimizer: str
    role: str
    learning_rate: float
    seed: int
    config: dict[str, Any]
    config_digest: str
    result_path: str
    checkpoint_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _learning_rate_token(value: float) -> str:
    return format(value, ".8g").replace(".", "p").replace("-", "m")


def build_e1_run_plan(payload: dict[str, Any]) -> list[E1RunSpec]:
    allowed = set(ExperimentConfig.__dataclass_fields__)
    base = {
        key: value
        for key, value in payload.items()
        if key in allowed and key not in {"optimizer", "learning_rate", "seed"}
    }
    seeds = payload["seeds"]
    grid = payload["learning_rate_grid"]
    expected_methods = ("adamw_constant", "adamw_cosine", "schedulefree")
    if tuple(grid) != expected_methods:
        raise ValueError("E1 optimizer order/grid differs from preregistration")
    if len(set(seeds)) != len(seeds):
        raise ValueError("E1 seed list contains duplicates")
    candidate_counts = {method: len(grid[method]) for method in expected_methods}
    if len(set(candidate_counts.values())) != 1:
        raise ValueError("E1 methods must receive equal learning-rate candidate counts")

    plan: list[E1RunSpec] = []
    for method in expected_methods:
        for learning_rate in grid[method]:
            for seed in seeds:
                config = ExperimentConfig(
                    **base,
                    optimizer=method,
                    learning_rate=learning_rate,
                    seed=seed,
                )
                config.validate()
                run_id = f"{method}_lr{_learning_rate_token(learning_rate)}_seed{seed}"
                plan.append(
                    E1RunSpec(
                        run_id=run_id,
                        optimizer=method,
                        learning_rate=learning_rate,
                        seed=seed,
                        config=config.to_dict(),
                        config_digest=config.digest,
                        result_path=f"results/e1/runs/{run_id}.json",
                        checkpoint_dir=f"results/e1/checkpoints/{run_id}",
                    )
                )
    if len({spec.run_id for spec in plan}) != len(plan):
        raise AssertionError("E1 run IDs are not unique")
    return plan


def build_e2_run_plan(payload: dict[str, Any]) -> list[E2RunSpec]:
    allowed = set(ExperimentConfig.__dataclass_fields__)
    base = {
        key: value
        for key, value in payload.items()
        if key in allowed and key not in {"optimizer", "learning_rate", "seed"}
    }
    if base.get("use_batchnorm") is not True:
        raise ValueError("E2 must enable BatchNorm")
    seeds = payload["seeds"]
    if seeds != [0, 1, 2] or len(set(seeds)) != 3:
        raise ValueError("E2 requires the registered seeds 0, 1, 2")
    recipes = payload["recipes"]
    expected = (
        ("schedulefree", "primary"),
        ("adamw_constant", "negative_control"),
    )
    actual = tuple((recipe["optimizer"], recipe["role"]) for recipe in recipes)
    if actual != expected:
        raise ValueError("E2 recipe order or roles differ from preregistration")

    plan: list[E2RunSpec] = []
    for recipe in recipes:
        method = recipe["optimizer"]
        learning_rate = float(recipe["learning_rate"])
        for seed in seeds:
            config = ExperimentConfig(
                **base,
                optimizer=method,
                learning_rate=learning_rate,
                seed=seed,
            )
            config.validate()
            run_id = f"{method}_bn_lr{_learning_rate_token(learning_rate)}_seed{seed}"
            plan.append(
                E2RunSpec(
                    run_id=run_id,
                    optimizer=method,
                    role=recipe["role"],
                    learning_rate=learning_rate,
                    seed=seed,
                    config=config.to_dict(),
                    config_digest=config.digest,
                    result_path=f"results/e2/runs/{run_id}.json",
                    checkpoint_dir=f"results/e2/checkpoints/{run_id}",
                )
            )
    if len(plan) != 6 or len({spec.run_id for spec in plan}) != 6:
        raise AssertionError("E2 must contain exactly six unique runs")
    return plan
