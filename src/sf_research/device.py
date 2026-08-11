from __future__ import annotations

import os

import torch


class DeviceConfigurationError(RuntimeError):
    pass


def reject_silent_mps_fallback() -> None:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise DeviceConfigurationError(
            "PYTORCH_ENABLE_MPS_FALLBACK=1 is forbidden for formal timing. "
            "Select --device cpu explicitly if MPS cannot run the workload."
        )


def resolve_device(requested: str = "auto") -> torch.device:
    reject_silent_mps_fallback()
    if requested == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps":
        if not torch.backends.mps.is_built():
            raise DeviceConfigurationError("This PyTorch build has no MPS support")
        if not torch.backends.mps.is_available():
            raise DeviceConfigurationError("MPS is built but unavailable on this machine")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    if requested.startswith("cuda"):
        raise DeviceConfigurationError("CUDA is outside this project's registered scope")
    raise DeviceConfigurationError(f"Unsupported device: {requested}")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()

