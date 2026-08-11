from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from sf_research.data import (
    DataProtocolRecord,
    compute_channel_statistics,
    data_protocol_from_bundle,
    prepare_data_from_protocol,
    prepare_train_validation_from_source,
    split_training_indices,
)
from sf_research.reproducibility import EpochPermutationSampler, epoch_sampler_base_seed


def test_split_is_disjoint_deterministic_and_train_first() -> None:
    first = split_training_indices(100, 80, 20, split_seed=0)
    second = split_training_indices(100, 80, 20, split_seed=0)
    assert torch.equal(first.train_indices, second.train_indices)
    assert torch.equal(first.validation_indices, second.validation_indices)
    assert not torch.isin(first.train_indices, first.validation_indices).any()
    assert first.train_hash == second.train_hash
    assert first.validation_hash == second.validation_hash


def test_normalization_uses_only_passed_training_indices() -> None:
    images = torch.zeros(6, 1, 2, 2)
    images[0] = 0.0
    images[1] = 1.0
    images[2] = 2.0
    images[3] = 3.0
    images[4:] = 100.0
    labels = torch.zeros(6, dtype=torch.long)
    dataset = TensorDataset(images, labels)
    mean, std = compute_channel_statistics(dataset, torch.tensor([0, 1, 2, 3]))
    assert mean == (1.5,)
    assert abs(std[0] - (1.25**0.5)) < 1e-12


def test_epoch_sampler_is_method_independent_and_resume_stable() -> None:
    sampler_a = EpochPermutationSampler(
        101, base_seed=epoch_sampler_base_seed(2), epoch=4
    )
    sampler_b = EpochPermutationSampler(
        101, base_seed=epoch_sampler_base_seed(2), epoch=4
    )
    assert list(sampler_a) == list(sampler_b)
    assert sampler_a.order_hash == sampler_b.order_hash
    state = sampler_a.state_dict()
    resumed = EpochPermutationSampler(101, base_seed=epoch_sampler_base_seed(2))
    resumed.load_state_dict(state)
    assert resumed.order_hash == sampler_a.order_hash
    resumed.set_epoch(5)
    assert resumed.order_hash != sampler_a.order_hash


def test_seed_epoch_namespaces_do_not_collide() -> None:
    hashes = {
        EpochPermutationSampler(
            101, base_seed=epoch_sampler_base_seed(seed), epoch=epoch
        ).order_hash
        for seed in (0, 1, 2)
        for epoch in range(14)
    }
    assert len(hashes) == 3 * 14


def test_data_protocol_round_trip_reuses_registered_train_statistics(
    tmp_path, monkeypatch
) -> None:
    images = torch.arange(12 * 28 * 28, dtype=torch.float32).reshape(12, 1, 28, 28)
    images /= images.max()
    labels = torch.arange(12) % 10
    source = TensorDataset(images, labels)
    bundle = prepare_train_validation_from_source(source, 9, 3, split_seed=4)
    protocol = data_protocol_from_bundle("FashionMNIST", bundle)
    monkeypatch.setattr(
        "sf_research.data.load_official_training_split",
        lambda dataset_name, root, download=False: source,
    )
    reconstructed = prepare_data_from_protocol(protocol, tmp_path)
    assert reconstructed.split.train_hash == bundle.split.train_hash
    assert reconstructed.mean == bundle.mean
    assert reconstructed.std == bundle.std
    torch.testing.assert_close(reconstructed.train[0][0], bundle.train[0][0])

    payload = protocol.to_dict()
    payload["train_indices_sha256"] = "0" * 64
    tampered = DataProtocolRecord(**payload)
    try:
        prepare_data_from_protocol(tampered, tmp_path)
    except ValueError as error:
        assert "training split hash" in str(error)
    else:
        raise AssertionError("tampered data protocol was accepted")
