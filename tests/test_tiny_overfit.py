from __future__ import annotations

import torch

from sf_research.models import SmallCNN
from sf_research.reproducibility import seed_everything


def test_small_cnn_can_overfit_128_easy_samples() -> None:
    seed_everything(11)
    images = torch.zeros(128, 1, 28, 28)
    labels = torch.arange(128) % 2
    images[labels == 0, :, :14, :14] = 1.0
    images[labels == 1, :, 14:, 14:] = 1.0
    images += 0.02 * torch.randn_like(images)

    model = SmallCNN(use_batchnorm=False, dropout_block=0.0, dropout_head=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    initial_loss: float | None = None
    final_loss = float("inf")
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if initial_loss is None:
            initial_loss = float(loss.detach())
        loss.backward()
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        optimizer.step()
        final_loss = float(loss.detach())
    with torch.inference_mode():
        accuracy = float((model(images).argmax(1) == labels).float().mean())
    assert initial_loss is not None
    assert final_loss < initial_loss * 0.05
    assert accuracy == 1.0

