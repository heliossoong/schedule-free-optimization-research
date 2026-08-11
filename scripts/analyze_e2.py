#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from sf_research.access import assert_formal_e2_allowed
from sf_research.config import ExperimentConfig
from sf_research.data import DataProtocolRecord, prepare_data_from_protocol
from sf_research.device import resolve_device
from sf_research.e2 import analyze_completed_e2_runs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_ROOT = PROJECT_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recompute E2 BN-condition analysis")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument(
        "--lock",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/e2.locked.json",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/e2_run_plan.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT
        / "results/preregistration/fashionmnist_train_validation_protocol.json",
    )
    parser.add_argument("--data-root", type=Path, default=LEARNING_ROOT / "data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    for spec in plan["runs"]:
        config = ExperimentConfig(
            **{
                key: value
                for key, value in spec["config"].items()
                if key in ExperimentConfig.__dataclass_fields__
            }
        )
        assert_formal_e2_allowed(args.lock, config)
    protocol = DataProtocolRecord.from_json(args.protocol)
    bundle = prepare_data_from_protocol(protocol, args.data_root, download=False)
    analysis = analyze_completed_e2_runs(
        plan_payload=plan,
        bundle=bundle,
        device=resolve_device(args.device),
        project_root=PROJECT_ROOT,
        output_root=PROJECT_ROOT / "results/e2",
        source_lock_sha256=lock["manifest_sha256"],
    )
    print(json.dumps(analysis["material_effects"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
