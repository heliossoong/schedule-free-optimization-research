from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Literal

import torch
from torch import nn
from torch.utils.data import DataLoader

from .reproducibility import named_tensor_hash, parameter_hash
from .device import synchronize


CalibrationMode = Literal["naive_recalibration", "bn_only_recalibration"]


@dataclass(frozen=True)
class CalibrationResult:
    mode: CalibrationMode
    batches: int
    samples: int
    parameter_hash_before: str
    parameter_hash_after: str
    bn_buffer_hash_before: str
    bn_buffer_hash: str
    non_bn_buffer_hash_before: str
    non_bn_buffer_hash_after: str
    dropout_training_during_calibration: bool
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def batchnorm_modules(model: nn.Module) -> list[nn.modules.batchnorm._BatchNorm]:
    return [
        module
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]


def dropout_modules(model: nn.Module) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d))
    ]


def batchnorm_buffer_hash(model: nn.Module) -> str:
    names = batchnorm_buffer_names(model)
    buffers = {name: value for name, value in model.named_buffers() if name in names}
    return named_tensor_hash(buffers)


def batchnorm_buffer_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue
        prefix = f"{module_name}." if module_name else ""
        names.update(prefix + name for name, _ in module.named_buffers(recurse=False))
    return names


def non_batchnorm_buffer_hash(model: nn.Module) -> str:
    bn_names = batchnorm_buffer_names(model)
    buffers = {
        name: value for name, value in model.named_buffers() if name not in bn_names
    }
    return named_tensor_hash(buffers)


def recalibrate_batchnorm(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    mode: CalibrationMode,
) -> CalibrationResult:
    bn_layers = batchnorm_modules(model)
    if not bn_layers:
        raise ValueError("model has no BatchNorm layers")
    if mode not in {"naive_recalibration", "bn_only_recalibration"}:
        raise ValueError(f"unsupported BN calibration mode: {mode}")

    before = parameter_hash(model)
    bn_before = batchnorm_buffer_hash(model)
    non_bn_before = non_batchnorm_buffer_hash(model)
    original_momenta = {id(layer): layer.momentum for layer in bn_layers}
    for layer in bn_layers:
        layer.reset_running_stats()
        layer.momentum = None

    if mode == "naive_recalibration":
        model.train()
    else:
        model.eval()
        for layer in bn_layers:
            layer.train()

    dropout_training = any(module.training for module in dropout_modules(model))
    batches = 0
    samples = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            inputs = inputs.to(device)
            model(inputs)
            batches += 1
            samples += int(inputs.shape[0])
    synchronize(device)
    seconds = time.perf_counter() - started

    for layer in bn_layers:
        layer.momentum = original_momenta[id(layer)]
    model.eval()
    after = parameter_hash(model)
    if before != after:
        raise AssertionError("BN recalibration changed trainable parameters")
    non_bn_after = non_batchnorm_buffer_hash(model)
    if non_bn_before != non_bn_after:
        raise AssertionError("BN recalibration changed a non-BN buffer")
    return CalibrationResult(
        mode=mode,
        batches=batches,
        samples=samples,
        parameter_hash_before=before,
        parameter_hash_after=after,
        bn_buffer_hash_before=bn_before,
        bn_buffer_hash=batchnorm_buffer_hash(model),
        non_bn_buffer_hash_before=non_bn_before,
        non_bn_buffer_hash_after=non_bn_after,
        dropout_training_during_calibration=dropout_training,
        seconds=seconds,
    )
