# Classification from Scratch: Logistic Regression vs. Decision Tree

This project demonstrates the mechanics of binary classification algorithms implemented purely with NumPy, evaluated on the Breast Cancer dataset (455 train / 114 test, stratified).

## 📉 Logistic Regression Loss Curve
![Loss Curve](reports/logistic_loss_curve.png)

**Means:** For every learning rate the Cross-Entropy loss drops smoothly and monotonically, proving that Gradient Descent converges. A larger step size converges faster (final loss after 1000 iterations: 0.0987 for lr=0.01, 0.0566 for lr=0.1, 0.0453 for lr=0.5).

## ✅ Validating the Scratch Logistic Regression
- **No regularization:** 97.37% accuracy.
- **With L2 (`l2 = 1/C = 1.0`)**, i.e. the exact objective scikit-learn optimizes by default: 98.25% accuracy, weights within 0.013 of scikit-learn's, and **100% prediction agreement**. The small gap in the first experiment is explained by scikit-learn's built-in regularization, not by a bug.
- scikit-learn (L-BFGS) is ~100× faster than plain gradient descent, which needed ~16k iterations to fully converge.

## 🌳 Decision Tree: Depth and Overfitting
| max_depth | leaves | train acc | test acc (scratch) | test acc (sklearn) |
|---|---|---|---|---|
| 1 | 2 | 92.31% | 92.11% | 92.11% |
| 2 | 4 | 95.82% | 89.47% | 89.47% |
| 3 | 7 | 97.58% | 93.86% | 93.86% |
| 4 | 11 | 98.68% | 94.74% | 93.86% |
| 5 | 15 | 99.34% | 92.11% | 92.11% |
| None | 19 | 100.00% | 91.23% | 91.23% |

**Means:** Training accuracy keeps rising to 100% while test accuracy peaks around depth 3–4 and then falls. This confirms the pre-data prediction that unconstrained trees overfit. The only disagreement with scikit-learn (depth 4) comes from tie-breaking between equally good splits.

The depth-3 tree is easy to read: its root split is on `worst radius`, followed by `worst concave points` and `texture error`. Some leaves hold only 1–5 samples, which is another sign of overfitting; `min_samples_leaf` can prevent it.

## ⚖️ Trade-off
- **Logistic Regression** (98.25%, malignant recall 97.62%) is the better model here: the data is close to linearly separable, and the model outputs calibrated probabilities.
- **Decision Tree** (93.86%, malignant recall 90.48%) is less accurate and misses more malignant tumours (4 vs 1), but its rules are fully interpretable.
- In a medical setting **malignant recall** matters more than accuracy. A missed cancer costs far more than a false alarm, so the decision threshold could be tuned to favour recall.
