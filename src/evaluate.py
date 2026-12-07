"""Model evaluation, classification report generation, and visualization utilities."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.dataset import FASHION_MNIST_CLASSES, FASHION_MNIST_MEAN, FASHION_MNIST_STD
from src.trainer import TrainingHistory


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred) numpy arrays."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    return np.concatenate(all_targets), np.concatenate(all_preds)


def plot_training_curves(history: TrainingHistory, output_path: Path) -> None:
    """Plot training/validation loss and accuracy curves and save to disk."""
    epochs = range(1, len(history.train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history.train_loss, label="Train Loss", marker="o", markersize=4)
    axes[0].plot(epochs, history.val_loss, label="Val Loss", marker="s", markersize=4)
    if history.best_epoch > 0:
        axes[0].axvline(
            history.best_epoch,
            color="crimson",
            linestyle="--",
            alpha=0.7,
            label=f"Best Epoch ({history.best_epoch})",
        )
    axes[0].set_title("Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.train_acc, label="Train Accuracy", marker="o", markersize=4)
    axes[1].plot(epochs, history.val_acc, label="Val Accuracy", marker="s", markersize=4)
    if history.best_epoch > 0:
        axes[1].axvline(
            history.best_epoch,
            color="crimson",
            linestyle="--",
            alpha=0.7,
            label=f"Best Epoch ({history.best_epoch})",
        )
    axes[1].set_title("Accuracy Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> np.ndarray:
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FASHION_MNIST_CLASSES,
        yticklabels=FASHION_MNIST_CLASSES,
        ax=ax,
    )
    ax.set_title("Fashion-MNIST Test Set Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return cm


def plot_sample_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_path: Path,
    num_samples: int = 12,
) -> None:
    """Visualize a grid of test images with true and predicted class labels."""
    model.eval()
    images, targets = next(iter(loader))
    images_slice = images[:num_samples].to(device)
    targets_slice = targets[:num_samples]

    with torch.no_grad():
        preds = model(images_slice).argmax(dim=1).cpu()

    mean = np.array(FASHION_MNIST_MEAN)
    std = np.array(FASHION_MNIST_STD)

    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3 * rows))
    axes = axes.flatten()

    for idx in range(num_samples):
        img = images[idx].squeeze(0).numpy()
        img = np.clip(img * std[0] + mean[0], 0.0, 1.0)
        true_lbl = FASHION_MNIST_CLASSES[targets_slice[idx].item()]
        pred_lbl = FASHION_MNIST_CLASSES[preds[idx].item()]
        color = "forestgreen" if true_lbl == pred_lbl else "crimson"

        axes[idx].imshow(img, cmap="gray")
        axes[idx].set_title(f"True: {true_lbl}\nPred: {pred_lbl}", color=color, fontsize=9)
        axes[idx].axis("off")

    for idx in range(num_samples, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    history: TrainingHistory,
    device: torch.device,
    output_dir: str | Path = "outputs",
) -> Dict[str, object]:
    """Evaluate the model on the test set and save report, metrics, and plots."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    y_true, y_pred = collect_predictions(model, test_loader, device)
    test_acc = float(accuracy_score(y_true, y_pred))

    report_text = classification_report(
        y_true, y_pred, target_names=list(FASHION_MNIST_CLASSES), digits=4
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=list(FASHION_MNIST_CLASSES), output_dict=True
    )

    print("\n=== Test Set Evaluation ===")
    print(f"Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report:")
    print(report_text)

    (out_path / "classification_report.txt").write_text(
        f"Test Accuracy: {test_acc:.4f}\n\n{report_text}", encoding="utf-8"
    )

    metrics_payload = {
        "test_accuracy": test_acc,
        "best_epoch": history.best_epoch,
        "best_val_loss": history.best_val_loss,
        "epochs_trained": len(history.train_loss),
        "classification_report": report_dict,
    }
    (out_path / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    plot_training_curves(history, out_path / "training_curves.png")
    plot_confusion_matrix(y_true, y_pred, out_path / "confusion_matrix.png")
    plot_sample_predictions(model, test_loader, device, out_path / "sample_predictions.png")

    return metrics_payload
