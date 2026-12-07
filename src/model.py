"""Convolutional Neural Network architecture for Fashion-MNIST image classification."""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Reusable convolutional block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FashionCNN(nn.Module):
    """Three-stage CNN with batch normalization, pooling, and dropout regularization.

    Input shape: (N, 1, 28, 28)
    After 3 MaxPool2d(2, 2) stages: (N, 128, 3, 3) -> flattened to 1152 features.
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
