from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .reproducibility import (
    EpochPermutationSampler,
    epoch_sampler_base_seed,
    hash_indices,
)


@dataclass(frozen=True)
class SplitRecord:
    train_indices: torch.Tensor
    validation_indices: torch.Tensor
    split_seed: int

    @property
    def train_hash(self) -> str:
        return hash_indices(self.train_indices)

    @property
    def validation_hash(self) -> str:
        return hash_indices(self.validation_indices)


@dataclass(frozen=True)
class DatasetBundle:
    train: Dataset[Any]
    validation: Dataset[Any]
    split: SplitRecord
    mean: tuple[float, ...]
    std: tuple[float, ...]
    source_size: int


@dataclass(frozen=True)
class DataProtocolRecord:
    """Immutable evidence needed to reconstruct the train/validation protocol."""

    schema_version: int
    dataset: str
    official_constructor: str
    source_size: int
    train_size: int
    validation_size: int
    split_seed: int
    split_method: str
    train_indices_sha256: str
    validation_indices_sha256: str
    normalization_mean: tuple[float, ...]
    normalization_std: tuple[float, ...]
    normalization_source: str
    test_dataset_constructed: bool
    test_set_accessed: bool

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported data protocol schema")
        if self.dataset not in {"MNIST", "FashionMNIST"}:
            raise ValueError(f"unsupported dataset in protocol: {self.dataset}")
        if self.official_constructor != f"{self.dataset}(train=True)":
            raise ValueError("data protocol must use the official training constructor")
        if self.train_size <= 0 or self.validation_size <= 0:
            raise ValueError("protocol split sizes must be positive")
        if self.train_size + self.validation_size > self.source_size:
            raise ValueError("protocol split exceeds the source training split")
        if self.split_method != "torch.randperm":
            raise ValueError("unsupported split method")
        if len(self.train_indices_sha256) != 64 or len(self.validation_indices_sha256) != 64:
            raise ValueError("protocol split hashes must be SHA256 hex digests")
        if len(self.normalization_mean) != len(self.normalization_std):
            raise ValueError("normalization mean/std channel counts differ")
        if not self.normalization_mean or any(value <= 0 for value in self.normalization_std):
            raise ValueError("invalid normalization statistics")
        if self.test_dataset_constructed or self.test_set_accessed:
            raise ValueError("train/validation protocol cannot contain test access")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "DataProtocolRecord":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["normalization_mean"] = tuple(payload["normalization_mean"])
        payload["normalization_std"] = tuple(payload["normalization_std"])
        record = cls(**payload)
        record.validate()
        return record


class NormalizedSubset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        dataset: Dataset[Any],
        indices: torch.Tensor,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> None:
        self.dataset = dataset
        self.indices = indices.to(torch.int64).clone()
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        if torch.any(self.std <= 0):
            raise ValueError("normalization std must be positive")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.dataset[int(self.indices[index])]
        if not isinstance(image, torch.Tensor) or image.ndim != 3:
            raise AssertionError("Expected image tensor with shape [C,H,W]")
        if image.shape[-2:] != (28, 28):
            raise AssertionError(f"Expected 28x28 image, got {tuple(image.shape)}")
        return (image - self.mean) / self.std, int(label)


def split_training_indices(
    dataset_size: int,
    train_size: int,
    validation_size: int,
    split_seed: int,
) -> SplitRecord:
    if train_size <= 0 or validation_size <= 0:
        raise ValueError("split sizes must be positive")
    if train_size + validation_size > dataset_size:
        raise ValueError("requested split exceeds the official training split")
    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(dataset_size, generator=generator)
    train_indices = permutation[:train_size].clone()
    validation_indices = permutation[train_size : train_size + validation_size].clone()
    if torch.isin(train_indices, validation_indices).any():
        raise AssertionError("train and validation splits overlap")
    return SplitRecord(train_indices, validation_indices, split_seed)


def compute_channel_statistics(
    dataset: Dataset[Any],
    indices: torch.Tensor,
    batch_size: int = 512,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    channel_sum: torch.Tensor | None = None
    channel_square_sum: torch.Tensor | None = None
    pixels_per_channel = 0
    for images, _ in loader:
        values = images.to(torch.float64)
        if values.ndim != 4:
            raise AssertionError("Expected batched images [N,C,H,W]")
        batch_sum = values.sum(dim=(0, 2, 3))
        batch_square_sum = values.square().sum(dim=(0, 2, 3))
        channel_sum = batch_sum if channel_sum is None else channel_sum + batch_sum
        channel_square_sum = (
            batch_square_sum
            if channel_square_sum is None
            else channel_square_sum + batch_square_sum
        )
        pixels_per_channel += values.shape[0] * values.shape[2] * values.shape[3]
    if channel_sum is None or channel_square_sum is None or pixels_per_channel == 0:
        raise ValueError("cannot estimate normalization from an empty subset")
    mean = channel_sum / pixels_per_channel
    variance = channel_square_sum / pixels_per_channel - mean.square()
    std = variance.clamp_min(0).sqrt()
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std <= 0):
        raise FloatingPointError("invalid normalization statistics")
    return tuple(mean.tolist()), tuple(std.tolist())


def load_official_training_split(
    dataset_name: str,
    root: str | Path,
    download: bool = True,
) -> Dataset[Any]:
    """Load only train=True. Final test access intentionally lives elsewhere."""

    dataset_classes = {
        "MNIST": datasets.MNIST,
        "FashionMNIST": datasets.FashionMNIST,
    }
    if dataset_name not in dataset_classes:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return dataset_classes[dataset_name](
        root=str(root),
        train=True,
        download=download,
        transform=transforms.ToTensor(),
    )


def prepare_train_validation_data(
    dataset_name: str,
    root: str | Path,
    train_size: int,
    validation_size: int,
    split_seed: int,
    download: bool = True,
) -> DatasetBundle:
    source = load_official_training_split(dataset_name, root, download=download)
    return prepare_train_validation_from_source(
        source=source,
        train_size=train_size,
        validation_size=validation_size,
        split_seed=split_seed,
    )


def prepare_train_validation_from_source(
    source: Dataset[Any],
    train_size: int,
    validation_size: int,
    split_seed: int,
) -> DatasetBundle:
    split = split_training_indices(len(source), train_size, validation_size, split_seed)
    mean, std = compute_channel_statistics(source, split.train_indices)
    return DatasetBundle(
        train=NormalizedSubset(source, split.train_indices, mean, std),
        validation=NormalizedSubset(source, split.validation_indices, mean, std),
        split=split,
        mean=mean,
        std=std,
        source_size=len(source),
    )


def data_protocol_from_bundle(
    dataset_name: str,
    bundle: DatasetBundle,
) -> DataProtocolRecord:
    record = DataProtocolRecord(
        schema_version=1,
        dataset=dataset_name,
        official_constructor=f"{dataset_name}(train=True)",
        source_size=bundle.source_size,
        train_size=len(bundle.train),
        validation_size=len(bundle.validation),
        split_seed=bundle.split.split_seed,
        split_method="torch.randperm",
        train_indices_sha256=bundle.split.train_hash,
        validation_indices_sha256=bundle.split.validation_hash,
        normalization_mean=bundle.mean,
        normalization_std=bundle.std,
        normalization_source=f"train-{len(bundle.train)}-only",
        test_dataset_constructed=False,
        test_set_accessed=False,
    )
    record.validate()
    return record


def prepare_data_from_protocol(
    protocol: DataProtocolRecord,
    root: str | Path,
    download: bool = False,
) -> DatasetBundle:
    """Reconstruct a registered split without recomputing or changing its statistics."""

    protocol.validate()
    source = load_official_training_split(protocol.dataset, root, download=download)
    if len(source) != protocol.source_size:
        raise ValueError("official training split size differs from registered protocol")
    split = split_training_indices(
        len(source), protocol.train_size, protocol.validation_size, protocol.split_seed
    )
    if split.train_hash != protocol.train_indices_sha256:
        raise ValueError("training split hash differs from registered protocol")
    if split.validation_hash != protocol.validation_indices_sha256:
        raise ValueError("validation split hash differs from registered protocol")
    return DatasetBundle(
        train=NormalizedSubset(
            source, split.train_indices, protocol.normalization_mean, protocol.normalization_std
        ),
        validation=NormalizedSubset(
            source,
            split.validation_indices,
            protocol.normalization_mean,
            protocol.normalization_std,
        ),
        split=split,
        mean=protocol.normalization_mean,
        std=protocol.normalization_std,
        source_size=len(source),
    )


def make_epoch_loader(
    dataset: Dataset[Any],
    batch_size: int,
    seed: int,
    epoch: int,
    num_workers: int = 0,
) -> tuple[DataLoader[Any], EpochPermutationSampler]:
    sampler = EpochPermutationSampler(
        len(dataset), base_seed=epoch_sampler_base_seed(seed), epoch=epoch
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=False,
    )
    return loader, sampler


def make_evaluation_loader(
    dataset: Dataset[Any], batch_size: int, num_workers: int = 0
) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
