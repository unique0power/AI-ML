"""CLI entrypoint to train and evaluate the Fashion-MNIST CNN classifier."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from src.dataset import get_dataloaders
from src.evaluate import evaluate_model
from src.model import FashionCNN
from src.trainer import train_model


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CNN from scratch on Fashion-MNIST."
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Artifacts directory.")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs.")
    parser.add_argument("--min-epochs", type=int, default=10, help="Minimum epochs before early stopping.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 weight decay.")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience.")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout probability.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
    )

    model = FashionCNN(num_classes=10, dropout_rate=args.dropout).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized FashionCNN with {total_params:,} trainable parameters.")

    checkpoint_path = Path(args.output_dir) / "best_model.pt"
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_epochs=args.min_epochs,
        checkpoint_path=checkpoint_path,
    )

    evaluate_model(
        model=model,
        test_loader=test_loader,
        history=history,
        device=device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
