"""Training loop, validation monitoring, and early stopping utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainingHistory:
    """Tracks per-epoch training and validation metrics."""

    train_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


class EarlyStopping:
    """Monitors validation loss and stops training when improvement stalls."""

    def __init__(
        self,
        patience: int = 4,
        min_delta: float = 1e-4,
        min_epochs: int = 10,
        checkpoint_path: str | Path = "outputs/best_model.pt",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float, epoch: int, model: nn.Module) -> bool:
        """Update early stopping state after an epoch.

        Returns:
            True if this epoch achieved a new best validation loss.
        """
        improved = val_loss < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)
            return True

        if epoch >= self.min_epochs:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return False


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """Run a single training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    min_epochs: int = 10,
    checkpoint_path: str | Path = "outputs/best_model.pt",
) -> TrainingHistory:
    """Train the CNN with Adam, ReduceLROnPlateau, and early stopping."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    early_stopper = EarlyStopping(
        patience=patience, min_epochs=min_epochs, checkpoint_path=checkpoint_path
    )

    history = TrainingHistory()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        is_best = early_stopper.step(val_loss, epoch, model)

        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        best_marker = " *" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.2e}{best_marker}"
        )

        if early_stopper.should_stop:
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best validation loss {early_stopper.best_loss:.4f} at epoch {early_stopper.best_epoch}."
            )
            break

    history.best_epoch = early_stopper.best_epoch
    history.best_val_loss = early_stopper.best_loss

    # Restore best weights before returning
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return history
