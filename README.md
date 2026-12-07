# Fashion-MNIST Image Classification CNN

A PyTorch Convolutional Neural Network (CNN) built from scratch for multi-class image classification on the **Fashion-MNIST** dataset (60,000 training images + 10,000 test images across 10 apparel classes).

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── dataset.py      # Dataset loading, seeded train/val split, data augmentation
│   ├── model.py        # 3-stage CNN architecture (Conv2d + BatchNorm + ReLU + MaxPool)
│   ├── trainer.py      # Training loop, LR scheduling, and EarlyStopping
│   └── evaluate.py     # Test evaluation, classification report, and plots
├── train.py            # CLI entrypoint
├── requirements.txt    # Pinned dependencies
└── outputs/            # Saved checkpoint, metrics, and visualizations
```

## Architecture (`FashionCNN`)

- **3 Convolutional Stages** (`ConvBlock`):
  1. `Conv2d(1 → 32, 3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)` (`28×28` → `14×14`)
  2. `Conv2d(32 → 64, 3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)` (`14×14` → `7×7`)
  3. `Conv2d(64 → 128, 3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)` (`7×7` → `3×3`)
- **Fully Connected Classifier**:
  - `Flatten` (`1,152` features) → `Dropout(0.3)` → `Linear(1152 → 256)` → `ReLU` → `Dropout(0.4)` → `Linear(256 → 10)`
- **Total Trainable Parameters**: `390,634`

## Data Augmentation & Regularization

- Applied strictly to the training split (`54,000` images; `6,000` held out for validation):
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=10)`
  - `RandomResizedCrop(size=28, scale=(0.85, 1.0), ratio=(0.9, 1.1))`
  - Channel normalization (`mean=0.2860`, `std=0.3530`)
- Additional regularization: `BatchNorm2d`, `Dropout`, L2 weight decay (`1e-4`), `ReduceLROnPlateau`, and `EarlyStopping` monitoring validation loss (with `min_epochs=10`, `patience=4`).

## Setup & Usage

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python train.py --epochs 15 --min-epochs 10 --patience 4
```

## Results

Trained for **15 epochs** (best validation loss `0.2024` and validation accuracy `92.72%` at epoch 15):

- **Test Accuracy**: **91.99%** (10,000 test images)
- **Macro Avg Precision / Recall / F1**: `0.9201` / `0.9199` / `0.9199`

Generated artifacts in `outputs/`:
- `outputs/best_model.pt` — Best model weights
- `outputs/classification_report.txt` & `outputs/metrics.json` — Per-class precision, recall, F1-score, and support
- `outputs/confusion_matrix.png` — Test set confusion matrix heatmap
- `outputs/training_curves.png` — Train/validation loss and accuracy curves
- `outputs/sample_predictions.png` — Sample test predictions grid
