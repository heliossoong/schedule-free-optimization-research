#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from sf_research.access import file_sha256, manifest_digest
from sf_research.config import write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the immutable E1 locked manifest")
    parser.add_argument(
        "--draft",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.draft.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "preregistration" / "manifest.locked.json",
    )
    parser.add_argument("--authorization", required=True)
    return parser.parse_args()


def implementation_files() -> list[Path]:
    paths = [
        *sorted((PROJECT_ROOT / "src").rglob("*.py")),
        *sorted((PROJECT_ROOT / "scripts").glob("*.py")),
        *sorted((PROJECT_ROOT / "configs").glob("*.json")),
        *sorted((PROJECT_ROOT / "tests").glob("*.py")),
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "requirements-dev.txt",
    ]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("implementation snapshot contains a missing file")
    return paths


def main() -> int:
    args = parse_args()
    if args.authorization != "锁定并启动 E1":
        raise ValueError("authorization phrase must exactly match the user's instruction")
    if args.output.exists():
        raise FileExistsError("locked manifest already exists; refusing to overwrite it")
    draft = json.loads(args.draft.read_text(encoding="utf-8"))
    if draft.get("status") != "draft":
        raise ValueError("source manifest is not a draft")
    if draft.get("formal_experiments_authorized") is not False:
        raise ValueError("draft formal authorization state is unexpected")
    if draft.get("test_set_accessed") is not False:
        raise ValueError("cannot lock E1 after test access")
    if draft.get("predictions", {}).get("e1", {}).get("status") != "skipped_by_user":
        raise ValueError("E1 prediction/skip record is missing")
    if draft.get("milestone_2", {}).get("status") != "pilot_passed_awaiting_final_lock":
        raise ValueError("M2 pilot has not reached the lock gate")
    existing_runs = sorted((PROJECT_ROOT / "results" / "e1" / "runs").glob("*.json"))
    if existing_runs:
        raise FileExistsError("formal E1 result files exist before manifest lock")

    for name, record in draft["registered_artifacts"].items():
        path = PROJECT_ROOT / record["path"]
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise ValueError(f"registered artifact differs before lock: {name}")
    matrix_path = PROJECT_ROOT / "configs" / "e1_preregistered.json"
    if file_sha256(matrix_path) != draft["e1_matrix_config_sha256"]:
        raise ValueError("E1 matrix differs before lock")

    locked = dict(draft)
    locked["status"] = "locked"
    locked["formal_experiments_authorized"] = True
    locked["preregistration_confirmation"] = dict(
        locked["preregistration_confirmation"]
    )
    locked["preregistration_confirmation"].update(
        {
            "status": "locked_for_e1",
            "formal_matrix_still_requires_lock": False,
        }
    )
    locked["milestone_2"] = dict(locked["milestone_2"])
    locked["milestone_2"]["status"] = "passed_and_locked"
    locked["implementation_files_sha256"] = {
        str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
        for path in implementation_files()
    }
    locked["lock_record"] = {
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "authorization": args.authorization,
        "source_draft": str(args.draft.relative_to(PROJECT_ROOT)),
        "source_draft_sha256": file_sha256(args.draft),
        "matrix_changes_after_lock_allowed": False,
        "test_set_accessed_at_lock": False,
    }
    locked["manifest_sha256"] = manifest_digest(locked)
    write_json(args.output, locked)
    reloaded = json.loads(args.output.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("locked manifest failed its own digest check")
    args.output.chmod(0o444)
    print(f"locked manifest: {args.output}")
    print(f"manifest_sha256: {locked['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
