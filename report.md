# Classification from Scratch: Logistic Regression vs. Decision Tree

This project demonstrates the mechanics of binary classification algorithms implemented purely with NumPy.

## 📉 Logistic Regression Loss Curve
![Loss Curve](reports/logistic_loss_curve.png)
**Means:** The Cross-Entropy loss drops smoothly and stabilizes, proving that Gradient Descent successfully minimized the error.

## 🌳 Decision Tree vs. Logistic Regression

- **Logistic Regression (Scratch):** Achieved ~97.4% accuracy. It is excellent for linear boundaries and outputs well-calibrated probabilities.
- **Decision Tree (Stump):** A 1-level tree achieved ~92.1% accuracy, showing how a single strong feature can split the data effectively. 
- **Trade-off:** Logistic Regression is more stable, while Decision Trees are highly interpretable but prone to overfitting if depth is not controlled.
