"""Dataset loading, train/validation splitting, and data augmentation for Fashion-MNIST."""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

FASHION_MNIST_CLASSES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

# Mean and standard deviation of the Fashion-MNIST training set
FASHION_MNIST_MEAN = (0.2860,)
FASHION_MNIST_STD = (0.3530,)


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Create training (augmented) and evaluation (deterministic) image transforms.

    Returns:
        A tuple of (train_transform, eval_transform).
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomResizedCrop(size=28, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(FASHION_MNIST_MEAN, FASHION_MNIST_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(FASHION_MNIST_MEAN, FASHION_MNIST_STD),
        ]
    )

    return train_transform, eval_transform


def get_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_split: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Load Fashion-MNIST and return train, validation, and test DataLoaders.

    Uses separate dataset instances for training and validation subsets so that
    data augmentation is applied strictly to the training split.

    Args:
        data_dir: Directory where Fashion-MNIST will be downloaded/cached.
        batch_size: Mini-batch size for all loaders.
        val_split: Fraction of the 60,000 training images reserved for validation.
        seed: Random seed for reproducible train/validation splitting.
        num_workers: Number of subprocesses for data loading.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}")

    data_path = Path(data_dir)
    train_transform, eval_transform = build_transforms()

    full_train_aug = datasets.FashionMNIST(
        root=data_path, train=True, download=True, transform=train_transform
    )
    full_train_eval = datasets.FashionMNIST(
        root=data_path, train=True, download=False, transform=eval_transform
    )
    test_dataset = datasets.FashionMNIST(
        root=data_path, train=False, download=True, transform=eval_transform
    )

    num_samples = len(full_train_aug)
    indices = np.arange(num_samples)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_size = int(num_samples * val_split)
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()

    train_subset = Subset(full_train_aug, train_indices)
    val_subset = Subset(full_train_eval, val_indices)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
