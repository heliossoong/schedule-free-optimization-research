from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    """Registered FashionMNIST/MNIST CNN with optional corresponding BN layers."""

    def __init__(
        self,
        use_batchnorm: bool = False,
        dropout_block: float = 0.10,
        dropout_head: float = 0.30,
    ) -> None:
        super().__init__()
        norm1: nn.Module = nn.BatchNorm2d(32) if use_batchnorm else nn.Identity()
        norm2: nn.Module = nn.BatchNorm2d(64) if use_batchnorm else nn.Identity()
        self.use_batchnorm = use_batchnorm
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            norm1,
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout_block),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            norm2,
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_head),
            nn.Linear(128, 10),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                if module.out_features == 10:
                    nn.init.xavier_uniform_(module.weight)
                else:
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if module.affine:
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1:] != (1, 28, 28):
            raise AssertionError(
                f"SmallCNN expects [N,1,28,28], got {tuple(inputs.shape)}"
            )
        features = self.features(inputs)
        if features.shape[1:] != (64, 7, 7):
            raise AssertionError(f"Unexpected feature shape: {tuple(features.shape)}")
        logits = self.classifier(features.flatten(1))
        if logits.shape != (inputs.shape[0], 10):
            raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
        return logits


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

