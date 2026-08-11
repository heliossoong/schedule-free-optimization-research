#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from sf_research.access import assert_formal_e1_allowed, file_sha256
from sf_research.config import ExperimentConfig, write_json
from sf_research.matrix import build_e1_run_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch locked E1 as a detached process")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "e1_preregistered.json",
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
    launch_path = PROJECT_ROOT / "results" / "e1" / "launch.json"
    if launch_path.exists():
        prior = json.loads(launch_path.read_text(encoding="utf-8"))
        if process_is_alive(int(prior["pid"])):
            raise RuntimeError(f"E1 process is already active with PID {prior['pid']}")
        raise FileExistsError("stale launch record exists; inspect it before relaunch")

    matrix_payload = json.loads(args.matrix_config.read_text(encoding="utf-8"))
    first_spec = build_e1_run_plan(matrix_payload)[0]
    allowed = set(ExperimentConfig.__dataclass_fields__)
    first_config = ExperimentConfig(
        **{key: value for key, value in first_spec.config.items() if key in allowed}
    )
    locked = assert_formal_e1_allowed(args.manifest, args.matrix_config, first_config)

    log_path = PROJECT_ROOT / "results" / "e1" / "e1.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(PROJECT_ROOT / "scripts" / "run_e1_search.py"),
        "--execute",
        "--device",
        args.device,
        "--manifest",
        str(args.manifest),
        "--matrix-config",
        str(args.matrix_config),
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
            "manifest": str(args.manifest.relative_to(PROJECT_ROOT)),
            "manifest_file_sha256": file_sha256(args.manifest),
            "manifest_sha256": locked["manifest_sha256"],
            "log": str(log_path.relative_to(PROJECT_ROOT)),
            "test_set_accessed": False,
        },
    )
    print(f"E1 started with PID {process.pid}")
    print(f"launch record: {launch_path}")
    print(f"log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
