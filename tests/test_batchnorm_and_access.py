from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from sf_research.access import (
    FinalTestAccessDenied,
    FormalExperimentAccessDenied,
    assert_formal_e1_allowed,
    assert_test_access_allowed,
    file_sha256,
    manifest_digest,
)
from sf_research.config import ExperimentConfig
from sf_research.batchnorm import recalibrate_batchnorm
from sf_research.models import SmallCNN
from sf_research.reproducibility import clone_state_dict_cpu, parameter_hash


def test_bn_recalibration_preserves_weights_and_controls_dropout() -> None:
    generator = torch.Generator().manual_seed(3)
    images = torch.randn(24, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (24,), generator=generator)
    loader = DataLoader(TensorDataset(images, labels), batch_size=6, shuffle=False)
    base = SmallCNN(use_batchnorm=True)
    raw_state = clone_state_dict_cpu(base.state_dict())

    naive = SmallCNN(use_batchnorm=True)
    naive.load_state_dict(raw_state)
    naive_before = parameter_hash(naive)
    naive_result = recalibrate_batchnorm(
        naive, loader, torch.device("cpu"), "naive_recalibration"
    )
    assert naive_result.dropout_training_during_calibration is True
    assert naive_before == parameter_hash(naive)
    assert naive_result.non_bn_buffer_hash_before == naive_result.non_bn_buffer_hash_after

    correct = SmallCNN(use_batchnorm=True)
    correct.load_state_dict(raw_state)
    correct_before = parameter_hash(correct)
    correct_result = recalibrate_batchnorm(
        correct, loader, torch.device("cpu"), "bn_only_recalibration"
    )
    assert correct_result.dropout_training_during_calibration is False
    assert correct_before == parameter_hash(correct)
    assert correct_result.bn_buffer_hash != naive_result.bn_buffer_hash
    assert correct_result.non_bn_buffer_hash_before == correct_result.non_bn_buffer_hash_after


def test_test_access_requires_flag_lock_config_and_hash(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    draft = {"status": "draft", "locked_config_digest": "abc"}
    manifest_path.write_text(json.dumps(draft), encoding="utf-8")
    for allow in (False, True):
        try:
            assert_test_access_allowed(manifest_path, allow, "abc")
        except FinalTestAccessDenied:
            pass
        else:
            raise AssertionError("draft manifest allowed test access")

    locked = {"status": "locked", "locked_config_digest": "abc"}
    locked["manifest_sha256"] = manifest_digest(locked)
    manifest_path.write_text(json.dumps(locked), encoding="utf-8")
    assert_test_access_allowed(manifest_path, True, "abc")
    try:
        assert_test_access_allowed(manifest_path, True, "different")
    except FinalTestAccessDenied:
        pass
    else:
        raise AssertionError("mismatched config digest allowed test access")


def test_formal_e1_rejects_draft_even_when_run_is_registered(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.json"
    matrix.write_text("{}\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"status": "draft", "formal_experiments_authorized": False}),
        encoding="utf-8",
    )
    config = ExperimentConfig()
    try:
        assert_formal_e1_allowed(manifest, matrix, config)
    except FormalExperimentAccessDenied as error:
        assert "locked" in str(error)
    else:
        raise AssertionError("draft manifest authorized a formal E1 run")


def test_formal_e1_accepts_only_hash_valid_registered_matrix(tmp_path: Path) -> None:
    matrix = tmp_path / "configs" / "matrix.json"
    matrix.parent.mkdir()
    matrix.write_text('{"registered": true}\n', encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    artifact = tmp_path / "artifact.json"
    artifact.write_text('{"registered": true}\n', encoding="utf-8")
    config = ExperimentConfig()
    manifest = {
        "status": "locked",
        "formal_experiments_authorized": True,
        "test_set_accessed": False,
        "e1_matrix_config_sha256": file_sha256(matrix),
        "registered_artifacts": {
            "fixture": {"path": "artifact.json", "sha256": file_sha256(artifact)}
        },
        "implementation_files_sha256": {
            "artifact.json": file_sha256(artifact)
        },
        "data": {
            "dataset": "FashionMNIST",
            "train_size": 55000,
            "validation_size": 5000,
            "split_seed": 0,
        },
        "common_protocol": {
            "seeds": [0, 1, 2],
            "epochs": 14,
            "batch_size": 128,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "foreach": False,
            "validation_threshold": 0.9,
            "num_workers": 0,
        },
        "e1_matrix": {
            "schedulefree": {
                "learning_rates": [0.001, 0.0025, 0.005],
                "warmup_steps": 301,
            }
        },
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert_formal_e1_allowed(manifest_path, matrix, config)

    matrix.write_text('{"registered": false}\n', encoding="utf-8")
    try:
        assert_formal_e1_allowed(manifest_path, matrix, config)
    except FormalExperimentAccessDenied as error:
        assert "matrix file hash" in str(error)
    else:
        raise AssertionError("tampered E1 matrix was accepted")
