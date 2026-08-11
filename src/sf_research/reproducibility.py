from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import random
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch.utils.data import Sampler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def tensor_digest(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    header = f"{value.dtype}|{tuple(value.shape)}|".encode("utf-8")
    return header + value.reshape(-1).view(torch.uint8).numpy().tobytes()


def named_tensor_hash(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = sha256()
    for name in sorted(tensors):
        digest.update(name.encode("utf-8"))
        digest.update(tensor_digest(tensors[name]))
    return digest.hexdigest()


def model_state_hash(model: torch.nn.Module) -> str:
    return named_tensor_hash(model.state_dict())


def parameter_hash(model: torch.nn.Module) -> str:
    return named_tensor_hash(dict(model.named_parameters()))


def clone_state_dict_cpu(
    state_dict: Mapping[str, torch.Tensor],
) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, value.detach().cpu().clone()) for name, value in state_dict.items()
    )


def hash_indices(indices: torch.Tensor) -> str:
    return sha256(indices.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def epoch_sampler_base_seed(experiment_seed: int) -> int:
    """Reserve a non-overlapping epoch namespace for each registered seed."""

    if experiment_seed < 0:
        raise ValueError("experiment seed must be non-negative")
    return 10_000 + experiment_seed * 1_000_000


class EpochPermutationSampler(Sampler[int]):
    """Deterministic per-epoch ordering, independent of global RNG state."""

    def __init__(self, length: int, base_seed: int, epoch: int = 0) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.base_seed = base_seed
        self.epoch = epoch

    def indices(self) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.base_seed + self.epoch)
        return torch.randperm(self.length, generator=generator)

    @property
    def order_hash(self) -> str:
        return hash_indices(self.indices())

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices().tolist())

    def __len__(self) -> int:
        return self.length

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def state_dict(self) -> dict[str, int]:
        return {
            "length": self.length,
            "base_seed": self.base_seed,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["length"]) != self.length or int(state["base_seed"]) != self.base_seed:
            raise ValueError("Sampler state does not match current dataset/seed")
        self.set_epoch(int(state["epoch"]))


def capture_torch_rng_state() -> dict[str, torch.Tensor]:
    state = {"cpu": torch.get_rng_state().cpu()}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state().cpu()
    return state


def restore_torch_rng_state(state: Mapping[str, torch.Tensor]) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())
