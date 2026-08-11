from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ExperimentConfig, write_json
from .data import DatasetBundle, make_epoch_loader, make_evaluation_loader
from .device import synchronize
from .models import SmallCNN, trainable_parameter_count
from .optimizers import build_optimizer
from .reproducibility import model_state_hash, seed_everything
from .training import checkpoint_is_better, evaluate, train_one_epoch


RunKind = Literal["pilot", "formal", "e2_formal"]


@dataclass(frozen=True)
class FormalRunRegistration:
    train_indices_sha256: str
    validation_indices_sha256: str
    initial_model_sha256: str
    batch_order_sha256_by_epoch: dict[str, str]


def _validate_bundle(config: ExperimentConfig, bundle: DatasetBundle) -> None:
    if len(bundle.train) != config.train_size:
        raise ValueError("training bundle size differs from experiment config")
    if len(bundle.validation) != config.validation_size:
        raise ValueError("validation bundle size differs from experiment config")
    if bundle.split.split_seed != config.split_seed:
        raise ValueError("data split seed differs from experiment config")


def _empty_result(
    config: ExperimentConfig,
    device: torch.device,
    run_kind: RunKind,
    initial_model_hash: str,
    max_epochs: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "running",
        "run_kind": run_kind,
        "selectable_for_e1": run_kind == "formal",
        "selectable_for_e2": run_kind == "e2_formal",
        "test_set_accessed": False,
        "device": str(device),
        "config": config.to_dict(),
        "config_digest": config.digest,
        "planned_epochs": config.epochs,
        "execution_epoch_limit": max_epochs,
        "initial_model_sha256": initial_model_hash,
        "parameter_count": None,
        "train_indices_sha256": None,
        "validation_indices_sha256": None,
        "epoch_batch_order_sha256": {},
        "epochs": [],
        "best": None,
        "threshold": {
            "accuracy": config.validation_threshold,
            "epoch": None,
            "train_plus_validation_seconds": None,
        },
        "timing": {
            "pure_training_seconds": 0.0,
            "train_eval_diagnostic_seconds": 0.0,
            "validation_seconds": 0.0,
            "train_plus_validation_seconds": 0.0,
            "end_to_end_seconds": 0.0,
        },
        "failure": None,
    }


def run_train_validation_experiment(
    config: ExperimentConfig,
    bundle: DatasetBundle,
    device: torch.device,
    output_path: str | Path,
    checkpoint_dir: str | Path,
    *,
    run_kind: RunKind,
    max_epochs: int | None = None,
    resume: bool = False,
    formal_registration: FormalRunRegistration | None = None,
) -> dict[str, Any]:
    """Run one registered train/validation recipe without any test-set interface."""

    config.validate()
    _validate_bundle(config, bundle)
    epoch_limit = config.epochs if max_epochs is None else max_epochs
    if not 1 <= epoch_limit <= config.epochs:
        raise ValueError("max_epochs must be in [1, config.epochs]")
    is_formal = run_kind in {"formal", "e2_formal"}
    if is_formal and epoch_limit != config.epochs:
        raise ValueError("formal runs must execute the full registered epoch budget")
    if is_formal and formal_registration is None:
        raise ValueError("formal runs require locked data/init/batch hash registration")
    if formal_registration is not None:
        if bundle.split.train_hash != formal_registration.train_indices_sha256:
            raise ValueError("training split hash differs from locked registration")
        if bundle.split.validation_hash != formal_registration.validation_indices_sha256:
            raise ValueError("validation split hash differs from locked registration")
        expected_epochs = {str(epoch) for epoch in range(config.epochs)}
        if set(formal_registration.batch_order_sha256_by_epoch) != expected_epochs:
            raise ValueError("locked batch-order registration does not cover all epochs")

    output = Path(output_path)
    checkpoint_root = Path(checkpoint_dir)
    latest_checkpoint = checkpoint_root / "latest.pt"
    pending_checkpoint = checkpoint_root / "latest.pending.pt"
    best_checkpoint = checkpoint_root / "best.pt"

    seed_everything(config.seed)
    model = SmallCNN(
        use_batchnorm=config.use_batchnorm,
        dropout_block=config.dropout_block,
        dropout_head=config.dropout_head,
    )
    initial_model_hash = model_state_hash(model)
    if (
        formal_registration is not None
        and initial_model_hash != formal_registration.initial_model_sha256
    ):
        raise ValueError("initial model hash differs from locked registration")
    model = model.to(device)
    optimizer, scheduler, controller = build_optimizer(model, config)

    start_epoch = 0
    if resume:
        if not output.exists():
            raise FileNotFoundError("resume requires an existing result JSON")
        result = json.loads(output.read_text(encoding="utf-8"))
        if result["config_digest"] != config.digest or result["run_kind"] != run_kind:
            raise ValueError("resume result metadata differs from current run")
        if pending_checkpoint.exists():
            pending_payload = torch.load(
                pending_checkpoint, map_location="cpu", weights_only=True
            )
            if (
                pending_payload.get("config_digest") == config.digest
                and int(pending_payload.get("epoch", -1)) == len(result["epochs"])
            ):
                pending_checkpoint.replace(latest_checkpoint)
        if not latest_checkpoint.exists():
            raise FileNotFoundError("resume has no checkpoint matching the result JSON")
        loaded = load_checkpoint(
            latest_checkpoint,
            model,
            optimizer,
            controller,
            scheduler,
            expected_config_digest=config.digest,
            map_location=device,
        )
        start_epoch = loaded.epoch
        if start_epoch != len(result["epochs"]):
            raise ValueError("result/checkpoint epoch counts differ")
        initial_model_hash = str(result["initial_model_sha256"])
        result["status"] = "running"
        result["failure"] = None
        result["execution_epoch_limit"] = epoch_limit
    else:
        if output.exists() or latest_checkpoint.exists() or best_checkpoint.exists():
            raise FileExistsError("refusing to overwrite an existing run; use resume")
        result = _empty_result(
            config, device, run_kind, initial_model_hash, epoch_limit
        )

    result["parameter_count"] = trainable_parameter_count(model)
    result["train_indices_sha256"] = bundle.split.train_hash
    result["validation_indices_sha256"] = bundle.split.validation_hash
    train_eval_loader = make_evaluation_loader(
        bundle.train, config.batch_size, config.num_workers
    )
    validation_loader = make_evaluation_loader(
        bundle.validation, config.batch_size, config.num_workers
    )

    synchronize(device)
    wall_started = time.perf_counter()
    prior_end_to_end = float(result["timing"]["end_to_end_seconds"])
    try:
        for zero_based_epoch in range(start_epoch, epoch_limit):
            epoch_number = zero_based_epoch + 1
            train_loader, sampler = make_epoch_loader(
                bundle.train,
                config.batch_size,
                config.seed,
                zero_based_epoch,
                config.num_workers,
            )
            if formal_registration is not None:
                registered_order = formal_registration.batch_order_sha256_by_epoch[
                    str(zero_based_epoch)
                ]
                if sampler.order_hash != registered_order:
                    raise ValueError("epoch batch order differs from locked registration")
            learning_rate_start = float(optimizer.param_groups[0]["lr"])
            train_y = train_one_epoch(
                model, train_loader, optimizer, controller, device, scheduler
            )
            train_eval_x = evaluate(model, train_eval_loader, device, controller)
            validation_x = evaluate(model, validation_loader, device, controller)
            learning_rate_end = float(optimizer.param_groups[0]["lr"])

            result["timing"]["pure_training_seconds"] += train_y.seconds
            result["timing"]["train_eval_diagnostic_seconds"] += train_eval_x.seconds
            result["timing"]["validation_seconds"] += validation_x.seconds
            result["timing"]["train_plus_validation_seconds"] += (
                train_y.seconds + validation_x.seconds
            )
            threshold = result["threshold"]
            if threshold["epoch"] is None and validation_x.accuracy >= config.validation_threshold:
                threshold["epoch"] = epoch_number
                threshold["train_plus_validation_seconds"] = result["timing"][
                    "train_plus_validation_seconds"
                ]

            epoch_record = {
                "epoch": epoch_number,
                "learning_rate_start": learning_rate_start,
                "learning_rate_end": learning_rate_end,
                "batch_order_sha256": sampler.order_hash,
                "train_y": train_y.to_dict(),
                "train_eval_x": train_eval_x.to_dict(),
                "validation_x": validation_x.to_dict(),
                "train_validation_accuracy_gap": (
                    train_eval_x.accuracy - validation_x.accuracy
                ),
                "train_validation_nll_gap": train_eval_x.loss - validation_x.loss,
            }
            result["epochs"].append(epoch_record)
            result["epoch_batch_order_sha256"][str(zero_based_epoch)] = sampler.order_hash

            incumbent = result["best"]
            better = checkpoint_is_better(
                validation_x.accuracy,
                validation_x.loss,
                epoch_number,
                None if incumbent is None else incumbent["validation_accuracy"],
                None if incumbent is None else incumbent["validation_nll"],
                None if incumbent is None else incumbent["epoch"],
            )
            if better:
                result["best"] = {
                    "epoch": epoch_number,
                    "validation_accuracy": validation_x.accuracy,
                    "validation_nll": validation_x.loss,
                    "checkpoint": str(best_checkpoint),
                }
                save_checkpoint(
                    best_checkpoint,
                    model,
                    optimizer,
                    controller,
                    scheduler,
                    epoch=epoch_number,
                    metrics=result["best"],
                    sampler_state=sampler.state_dict(),
                    config_digest=config.digest,
                )
            save_checkpoint(
                pending_checkpoint,
                model,
                optimizer,
                controller,
                scheduler,
                epoch=epoch_number,
                metrics={
                    "validation_accuracy": validation_x.accuracy,
                    "validation_nll": validation_x.loss,
                    "best": result["best"],
                },
                sampler_state=sampler.state_dict(),
                config_digest=config.digest,
            )
            synchronize(device)
            result["timing"]["end_to_end_seconds"] = (
                prior_end_to_end + time.perf_counter() - wall_started
            )
            write_json(output, result)
            pending_checkpoint.replace(latest_checkpoint)
    except Exception as error:
        synchronize(device)
        result["status"] = "failed"
        result["failure"] = {"type": type(error).__name__, "message": str(error)}
        result["timing"]["end_to_end_seconds"] = (
            prior_end_to_end + time.perf_counter() - wall_started
        )
        write_json(output, result)
        raise

    result["status"] = "completed"
    result["completed_epochs"] = len(result["epochs"])
    if run_kind == "pilot":
        result["selectable_for_e1"] = False
        result["selectable_for_e2"] = False
        result["exclusion_reason"] = "engineering/time pilot; not a formal E1 run"
    write_json(output, result)
    return result
