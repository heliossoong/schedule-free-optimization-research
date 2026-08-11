from __future__ import annotations

import json
from pathlib import Path

from sf_research.matrix import build_e1_run_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_e1_plan_has_equal_budget_and_27_unique_registered_runs() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "configs" / "e1_preregistered.json").read_text(
            encoding="utf-8"
        )
    )
    plan = build_e1_run_plan(payload)
    assert len(plan) == 27
    assert len({spec.run_id for spec in plan}) == 27
    counts = {
        method: sum(spec.optimizer == method for spec in plan)
        for method in ("adamw_constant", "adamw_cosine", "schedulefree")
    }
    assert counts == {
        "adamw_constant": 9,
        "adamw_cosine": 9,
        "schedulefree": 9,
    }
    assert all(spec.config["use_batchnorm"] is False for spec in plan)
    assert all(spec.config["epochs"] == 14 for spec in plan)
    assert all(spec.config["warmup_steps"] == 0 for spec in plan[:9])
    assert all(spec.config["warmup_steps"] == 301 for spec in plan[9:])
