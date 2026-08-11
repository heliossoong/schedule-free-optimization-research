from __future__ import annotations

import importlib.metadata as metadata
import os
import platform
import sys
from typing import Any

import torch


def environment_record() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in (
        "torch",
        "torchvision",
        "schedulefree",
        "numpy",
        "matplotlib",
        "pytest",
        "typing_extensions",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }

