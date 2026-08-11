from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any


class FinalTestAccessDenied(PermissionError):
    pass


class FormalExperimentAccessDenied(PermissionError):
    pass


def manifest_digest(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    encoded = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_e1_run_registered(config: Any, manifest: dict[str, Any]) -> None:
    """Check one concrete run against the locked E1 matrix without importing config."""

    common = manifest["common_protocol"]
    exact_fields = {
        "seed": common["seeds"],
        "epochs": common["epochs"],
        "batch_size": common["batch_size"],
        "weight_decay": common["weight_decay"],
        "beta1": common["betas"][0],
        "beta2": common["betas"][1],
        "eps": common["eps"],
        "foreach": common["foreach"],
        "validation_threshold": common["validation_threshold"],
        "num_workers": common["num_workers"],
    }
    for field, expected in exact_fields.items():
        actual = getattr(config, field)
        if field == "seed":
            if actual not in expected:
                raise FormalExperimentAccessDenied(f"unregistered E1 seed: {actual}")
        elif actual != expected:
            raise FormalExperimentAccessDenied(
                f"E1 config field {field}={actual!r} differs from {expected!r}"
            )
    data = manifest["data"]
    for field in ("dataset", "train_size", "validation_size", "split_seed"):
        if getattr(config, field) != data[field]:
            raise FormalExperimentAccessDenied(f"E1 data field {field} is unregistered")
    if config.use_batchnorm:
        raise FormalExperimentAccessDenied("E1 is registered without BatchNorm")
    method = manifest["e1_matrix"].get(config.optimizer)
    if method is None or config.learning_rate not in method["learning_rates"]:
        raise FormalExperimentAccessDenied("optimizer/learning-rate pair is not in E1")
    if config.warmup_steps != method["warmup_steps"]:
        raise FormalExperimentAccessDenied("warmup steps differ from the registered E1 recipe")


def assert_formal_e1_allowed(
    manifest_path: str | Path,
    matrix_config_path: str | Path,
    config: Any,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") != "locked":
        raise FormalExperimentAccessDenied("formal E1 requires a locked manifest")
    if manifest.get("formal_experiments_authorized") is not True:
        raise FormalExperimentAccessDenied("formal E1 has not been explicitly authorized")
    if manifest.get("test_set_accessed") is not False:
        raise FormalExperimentAccessDenied("formal E1 cannot start after unregistered test access")
    registered_matrix_hash = manifest.get("e1_matrix_config_sha256")
    if not registered_matrix_hash or registered_matrix_hash != file_sha256(matrix_config_path):
        raise FormalExperimentAccessDenied("E1 matrix file hash is missing or differs")
    project_root = Path(matrix_config_path).resolve().parent.parent
    artifacts = manifest.get("registered_artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise FormalExperimentAccessDenied("registered E1 artifacts are missing")
    for name, record in artifacts.items():
        artifact_path = Path(record["path"])
        if not artifact_path.is_absolute():
            artifact_path = project_root / artifact_path
        if not artifact_path.is_file() or file_sha256(artifact_path) != record["sha256"]:
            raise FormalExperimentAccessDenied(
                f"registered artifact is missing or differs: {name}"
            )
    implementation_hashes = manifest.get("implementation_files_sha256")
    if not isinstance(implementation_hashes, dict) or not implementation_hashes:
        raise FormalExperimentAccessDenied("locked implementation file hashes are missing")
    for relative_path, expected_hash in implementation_hashes.items():
        implementation_path = project_root / relative_path
        if (
            not implementation_path.is_file()
            or file_sha256(implementation_path) != expected_hash
        ):
            raise FormalExperimentAccessDenied(
                f"locked implementation file is missing or differs: {relative_path}"
            )
    recorded = manifest.get("manifest_sha256")
    if not recorded or recorded != manifest_digest(manifest):
        raise FormalExperimentAccessDenied("locked manifest hash is missing or invalid")
    assert_e1_run_registered(config, manifest)
    return manifest


def assert_formal_e2_allowed(
    lock_path: str | Path,
    config: Any,
) -> dict[str, Any]:
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if lock.get("status") != "locked":
        raise FormalExperimentAccessDenied("formal E2 requires a locked E2 manifest")
    if lock.get("formal_experiments_authorized") is not True:
        raise FormalExperimentAccessDenied("formal E2 has not been explicitly authorized")
    if lock.get("test_set_accessed") is not False:
        raise FormalExperimentAccessDenied("formal E2 cannot use a lock after test access")
    if lock.get("predictions", {}).get("status") != "skipped_by_user":
        raise FormalExperimentAccessDenied("E2 prediction or skip record is missing")
    recorded = lock.get("manifest_sha256")
    if not recorded or recorded != manifest_digest(lock):
        raise FormalExperimentAccessDenied("E2 lock hash is missing or invalid")

    project_root = Path(lock_path).resolve().parents[2]
    implementation_hashes = lock.get("implementation_files_sha256")
    if not isinstance(implementation_hashes, dict) or not implementation_hashes:
        raise FormalExperimentAccessDenied("locked E2 implementation hashes are missing")
    for relative_path, expected_hash in implementation_hashes.items():
        path = project_root / relative_path
        if not path.is_file() or file_sha256(path) != expected_hash:
            raise FormalExperimentAccessDenied(
                f"locked E2 implementation differs: {relative_path}"
            )
    registered_artifacts = lock.get("registered_artifacts")
    if not isinstance(registered_artifacts, dict) or not registered_artifacts:
        raise FormalExperimentAccessDenied("registered E2 artifacts are missing")
    for name, record in registered_artifacts.items():
        path = project_root / record["path"]
        if not path.is_file() or file_sha256(path) != record["sha256"]:
            raise FormalExperimentAccessDenied(
                f"registered E2 artifact differs: {name}"
            )

    common = lock["common_protocol"]
    exact_fields = {
        "seed": common["seeds"],
        "epochs": common["epochs"],
        "batch_size": common["batch_size"],
        "weight_decay": common["weight_decay"],
        "beta1": common["betas"][0],
        "beta2": common["betas"][1],
        "eps": common["eps"],
        "foreach": common["foreach"],
        "validation_threshold": common["validation_threshold"],
        "num_workers": common["num_workers"],
    }
    for field, expected in exact_fields.items():
        actual = getattr(config, field)
        if field == "seed":
            if actual not in expected:
                raise FormalExperimentAccessDenied(f"unregistered E2 seed: {actual}")
        elif actual != expected:
            raise FormalExperimentAccessDenied(
                f"E2 config field {field}={actual!r} differs from {expected!r}"
            )
    for field in ("dataset", "train_size", "validation_size", "split_seed"):
        if getattr(config, field) != lock["data"][field]:
            raise FormalExperimentAccessDenied(f"E2 data field {field} is unregistered")
    if config.use_batchnorm is not True:
        raise FormalExperimentAccessDenied("E2 requires BatchNorm")
    recipe = lock["recipes"].get(config.optimizer)
    if recipe is None or config.learning_rate != recipe["learning_rate"]:
        raise FormalExperimentAccessDenied("optimizer/learning-rate pair is not in E2")
    if config.warmup_steps != recipe["warmup_steps"]:
        raise FormalExperimentAccessDenied("warmup steps differ from locked E2 recipe")
    return lock


def assert_test_access_allowed(
    manifest_path: str | Path,
    allow_test: bool,
    expected_config_digest: str,
) -> dict[str, Any]:
    if not allow_test:
        raise FinalTestAccessDenied("test access requires explicit --allow-test")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") != "locked":
        raise FinalTestAccessDenied("test access requires a locked manifest")
    if manifest.get("locked_config_digest") != expected_config_digest:
        raise FinalTestAccessDenied("config digest differs from the locked manifest")
    recorded = manifest.get("manifest_sha256")
    if not recorded or recorded != manifest_digest(manifest):
        raise FinalTestAccessDenied("manifest hash is missing or invalid")
    return manifest
