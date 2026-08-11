#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from sf_research.access import assert_formal_e2_allowed, file_sha256
from sf_research.config import ExperimentConfig, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch locked E2 as a detached process")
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
    return parser.parse_args()


def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> int:
    args = parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("silent MPS fallback is forbidden")
    launch_path = PROJECT_ROOT / "results/e2/launch.json"
    if launch_path.exists():
        prior = json.loads(launch_path.read_text(encoding="utf-8"))
        if process_is_alive(int(prior["pid"])):
            raise RuntimeError(f"E2 process is already active with PID {prior['pid']}")
        raise FileExistsError("stale E2 launch record exists; inspect before relaunch")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    first = plan["runs"][0]
    config = ExperimentConfig(
        **{
            key: value
            for key, value in first["config"].items()
            if key in ExperimentConfig.__dataclass_fields__
        }
    )
    lock = assert_formal_e2_allowed(args.lock, config)
    log_path = PROJECT_ROOT / "results/e2/e2.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(PROJECT_ROOT / "scripts/run_e2.py"),
        "--device",
        args.device,
        "--lock",
        str(args.lock),
        "--plan",
        str(args.plan),
    ]
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("a", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write_json(
        launch_path,
        {
            "schema_version": 1,
            "status": "started",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "pid": process.pid,
            "device": args.device,
            "command": command,
            "e2_lock": str(args.lock.relative_to(PROJECT_ROOT)),
            "e2_lock_file_sha256": file_sha256(args.lock),
            "e2_lock_sha256": lock["manifest_sha256"],
            "log": str(log_path.relative_to(PROJECT_ROOT)),
            "test_set_accessed": False,
        },
    )
    print(f"E2 started with PID {process.pid}")
    print(f"launch record: {launch_path}")
    print(f"log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
