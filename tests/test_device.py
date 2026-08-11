from __future__ import annotations

import os

from sf_research.device import DeviceConfigurationError, reject_silent_mps_fallback


def test_silent_mps_fallback_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        reject_silent_mps_fallback()
    except DeviceConfigurationError as error:
        assert "forbidden" in str(error)
    else:
        raise AssertionError("silent MPS fallback was accepted")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    reject_silent_mps_fallback()

