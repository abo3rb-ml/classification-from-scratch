"""Step 4: Plot the Logistic Regression training loss for several learning rates.

Usage:
    python src/04_loss_curve.py          # save the figure only
    python src/04_loss_curve.py --show   # also open an interactive window
"""
import argparse

import matplotlib

from models import LogisticRegressionScratch
from utils import REPORTS_DIR, load_processed

LEARNING_RATES = [(0.01, "tab:orange"), (0.1, "purple"), (0.5, "tab:green")]
N_ITERATIONS = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="display the plot window")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # headless backend: never blocks, works without a display
    import matplotlib.pyplot as plt

    X_train, _, y_train, _ = load_processed()

    print("Tracking loss for Logistic Regression...")
    fig, ax = plt.subplots(figsize=(10, 6))
    for lr, color in LEARNING_RATES:
        model = LogisticRegressionScratch(learning_rate=lr, n_iterations=N_ITERATIONS)
        model.fit(X_train, y_train)
        final = model.loss_history_[-1]
        print(f"  lr={lr:<5} final loss = {final:.4f}")
        ax.plot(model.loss_history_, color=color, linewidth=2, label=f"lr = {lr} (final {final:.4f})")

    ax.set_title("Logistic Regression: Cross-Entropy Loss over Iterations", fontsize=14)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss (Cross-Entropy)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "logistic_loss_curve.png"
    fig.savefig(out, dpi=150)
    print(f"Loss curve saved to {out}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
