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
    parser = argparse.ArgumentParser(description="Authorize one-time final test access")
    parser.add_argument("--authorization", required=True)
    parser.add_argument(
        "--ready",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/final_test.ready.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/preregistration/final_test.locked.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.authorization != "锁定并一次性评估 test":
        raise ValueError("authorization phrase must exactly match the user's instruction")
    if args.output.exists():
        raise FileExistsError("final-test authorization lock already exists")
    consumption = PROJECT_ROOT / "results/final_test/consumption.json"
    if consumption.exists():
        raise FileExistsError("final test already has a consumption record")
    ready = json.loads(args.ready.read_text(encoding="utf-8"))
    if (
        ready.get("status") != "ready_awaiting_user_authorization"
        or ready.get("final_test_authorized") is not False
        or ready.get("test_set_accessed") is not False
        or ready.get("manifest_sha256") != manifest_digest(ready)
    ):
        raise ValueError("final-test ready manifest is invalid")
    if ready.get("authorization_required") != args.authorization:
        raise ValueError("ready manifest requires a different authorization phrase")
    for relative, expected in ready["implementation_files_sha256"].items():
        path = PROJECT_ROOT / relative
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"final-test implementation differs: {relative}")
    for name, record in ready["registered_artifacts"].items():
        path = PROJECT_ROOT / record["path"]
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise ValueError(f"final-test artifact differs: {name}")

    locked = dict(ready)
    locked.update(
        {
            "status": "locked_for_test",
            "final_test_authorized": True,
            "source_ready_manifest": str(args.ready.relative_to(PROJECT_ROOT)),
            "source_ready_manifest_file_sha256": file_sha256(args.ready),
            "source_ready_manifest_sha256": ready["manifest_sha256"],
            "lock_record": {
                "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "authorization": args.authorization,
                "test_set_accessed_at_lock": False,
                "selection_changes_after_test_allowed": False,
            },
        }
    )
    locked["manifest_sha256"] = manifest_digest(locked)
    write_json(args.output, locked)
    reloaded = json.loads(args.output.read_text(encoding="utf-8"))
    if reloaded["manifest_sha256"] != manifest_digest(reloaded):
        raise AssertionError("final-test lock failed its own digest check")
    args.output.chmod(0o444)
    print(f"final-test lock: {args.output}")
    print(f"manifest_sha256: {locked['manifest_sha256']}")
    print(f"file_sha256: {file_sha256(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
