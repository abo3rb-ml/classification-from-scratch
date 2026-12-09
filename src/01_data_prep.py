"""Step 1: Load the Breast Cancer dataset, split it (stratified) and scale it."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import DATA_DIR, RANDOM_STATE


def main():
    print("Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    print(f"Original data shape: {X.shape}")
    print(f"Classes: {[str(c) for c in data.target_names]}  (0 = malignant, 1 = benign)")

    # stratify=y keeps the same class proportions in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")

    # Fit the scaler on the training set ONLY, to avoid leaking test statistics.
    # Gradient descent needs scaled features; trees are scale-invariant, so
    # using the scaled data for them is harmless (thresholds are in z-score units).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DATA_DIR / "X_train.npy", X_train_scaled)
    np.save(DATA_DIR / "X_test.npy", X_test_scaled)
    np.save(DATA_DIR / "y_train.npy", y_train)
    np.save(DATA_DIR / "y_test.npy", y_test)

    print(f"\nData preparation complete. Saved to {DATA_DIR}")
    for name, labels in (("Train", y_train), ("Test", y_test)):
        print(
            f"Class balance in {name}: benign={np.sum(labels == 1)}, "
            f"malignant={np.sum(labels == 0)}"
        )


if __name__ == "__main__":
    main()
