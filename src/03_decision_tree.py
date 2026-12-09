"""Step 3: Recursive Decision Tree (Gini) from scratch vs. scikit-learn."""
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from models import DecisionTreeScratch
from utils import CLASS_NAMES, RANDOM_STATE, load_processed, print_metrics

FINAL_DEPTH = 3


def main():
    X_train, X_test, y_train, y_test = load_processed()
    feature_names = list(load_breast_cancer().feature_names)

    # 1. Depth sweep: same max_depth for both implementations (fair comparison)
    #    and train vs test accuracy to show overfitting as depth grows.
    print("--- Depth sweep: scratch vs scikit-learn (same max_depth) ---")
    header = f"{'max_depth':>9} | {'leaves':>6} | {'scratch train':>13} | {'scratch test':>12} | {'sklearn test':>12} | {'agree':>6}"
    print(header)
    print("-" * len(header))
    for depth in (1, 2, 3, 4, 5, None):
        ours = DecisionTreeScratch(max_depth=depth).fit(X_train, y_train)
        sk = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(X_train, y_train)
        pred_ours = ours.predict(X_test)
        pred_sk = sk.predict(X_test)
        print(
            f"{str(depth):>9} | {ours.get_n_leaves():>6} | "
            f"{accuracy_score(y_train, ours.predict(X_train)) * 100:>12.2f}% | "
            f"{accuracy_score(y_test, pred_ours) * 100:>11.2f}% | "
            f"{accuracy_score(y_test, pred_sk) * 100:>11.2f}% | "
            f"{np.mean(pred_ours == pred_sk) * 100:>5.1f}%"
        )

    # 2. Detailed look at the final model
    print(f"\n--- Decision Tree from Scratch (max_depth={FINAL_DEPTH}) ---")
    t0 = time.perf_counter()
    tree = DecisionTreeScratch(max_depth=FINAL_DEPTH).fit(X_train, y_train)
    print(f"Training time: {time.perf_counter() - t0:.4f} s")
    print(f"Depth: {tree.get_depth()}, leaves: {tree.get_n_leaves()}")
    print_metrics(y_test, tree.predict(X_test))

    print("\nLearned rules (thresholds are in standardized / z-score units):")
    print(tree.export_text(feature_names=feature_names, class_names=CLASS_NAMES))

    print(f"\n--- Scikit-Learn DecisionTreeClassifier (max_depth={FINAL_DEPTH}) ---")
    sk_tree = DecisionTreeClassifier(max_depth=FINAL_DEPTH, random_state=RANDOM_STATE)
    sk_tree.fit(X_train, y_train)
    print_metrics(y_test, sk_tree.predict(X_test))


if __name__ == "__main__":
    main()
