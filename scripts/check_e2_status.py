#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> None:
    launch_path = PROJECT_ROOT / "results/e2/launch.json"
    progress_path = PROJECT_ROOT / "results/e2/progress.json"
    if not launch_path.exists():
        print(json.dumps({"status": "not_launched"}, indent=2))
        return
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    summary = {
        "status": "running" if process_is_alive(int(launch["pid"])) else "not_running",
        "pid": launch["pid"],
        "started_at": launch["started_at"],
        "device": launch["device"],
        "test_set_accessed": False,
    }
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        summary["e2"] = progress
        active = progress.get("active_run_id")
        if progress.get("stage") == "training" and active:
            result_path = PROJECT_ROOT / "results/e2/runs" / f"{active}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                summary["active_run_epochs_completed"] = len(result.get("epochs", []))
                summary["active_run_latest_validation"] = (
                    result["epochs"][-1]["validation_x"]
                    if result.get("epochs")
                    else None
                )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
