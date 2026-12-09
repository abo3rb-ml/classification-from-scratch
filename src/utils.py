"""Shared helpers: project paths, data loading and evaluation metrics."""
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

# Resolve paths relative to the project root so scripts work from any directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
CLASS_NAMES = ["malignant", "benign"]  # 0 = malignant, 1 = benign


def load_processed():
    """Return (X_train, X_test, y_train, y_test) produced by 01_data_prep.py."""
    names = ("X_train", "X_test", "y_train", "y_test")
    paths = [DATA_DIR / f"{name}.npy" for name in names]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed data {missing} in {DATA_DIR}. "
            "Run `python src/01_data_prep.py` first."
        )
    return tuple(np.load(p) for p in paths)


def print_metrics(y_true, y_pred):
    """Print accuracy plus malignant-class recall/precision and the confusion matrix.

    In a medical setting, missing a malignant tumour (false negative for class 0)
    is far more costly than a false alarm, so accuracy alone is not enough.
    """
    acc = accuracy_score(y_true, y_pred)
    rec_m = recall_score(y_true, y_pred, pos_label=0)
    prec_m = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(
        f"Accuracy: {acc * 100:.2f}% | Malignant recall: {rec_m * 100:.2f}% "
        f"| Malignant precision: {prec_m * 100:.2f}%"
    )
    print("Confusion matrix (rows = true, cols = predicted; order = malignant, benign):")
    print(cm)
    return acc
