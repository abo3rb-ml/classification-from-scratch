"""Step 2: Logistic Regression from scratch vs. scikit-learn."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from models import LogisticRegressionScratch
from utils import load_processed, print_metrics


def main():
    X_train, X_test, y_train, y_test = load_processed()

    # A) Plain gradient descent, no regularization (the original experiment)
    print("--- Logistic Regression (From Scratch, no regularization) ---")
    t0 = time.perf_counter()
    scratch = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000)
    scratch.fit(X_train, y_train)
    print(f"Training time: {time.perf_counter() - t0:.4f} s")
    print(f"Final loss: {scratch.loss_history_[-1]:.4f}")
    print_metrics(y_test, scratch.predict(X_test))

    # B) Same objective as sklearn's default (L2, C=1.0 -> l2 = 1/C = 1.0)
    print("\n--- Logistic Regression (From Scratch, L2 = 1.0, same objective as sklearn) ---")
    t0 = time.perf_counter()
    scratch_l2 = LogisticRegressionScratch(
        learning_rate=0.1, n_iterations=20000, l2=1.0, tol=1e-10
    )
    scratch_l2.fit(X_train, y_train)
    print(f"Training time: {time.perf_counter() - t0:.4f} s ({len(scratch_l2.loss_history_)} iterations)")
    print(f"Final loss: {scratch_l2.loss_history_[-1]:.4f}")
    print_metrics(y_test, scratch_l2.predict(X_test))

    # C) scikit-learn reference (sklearn adds the intercept itself)
    print("\n--- Scikit-Learn LogisticRegression (default: L2, C=1.0) ---")
    t0 = time.perf_counter()
    sk_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    print(f"Training time: {time.perf_counter() - t0:.4f} s")
    print_metrics(y_test, sk_model.predict(X_test))

    # Sanity check: with the same objective, the learned weights should match.
    max_diff = np.max(np.abs(scratch_l2.weights_ - sk_model.coef_.ravel()))
    agree = np.mean(scratch_l2.predict(X_test) == sk_model.predict(X_test))
    print(f"\nMax |w_scratch(L2) - w_sklearn|: {max_diff:.4f}")
    print(f"Prediction agreement on test set: {agree * 100:.2f}%")


if __name__ == "__main__":
    main()
