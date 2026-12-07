# Classification from Scratch (NumPy)

A deep dive into the mathematical foundations of classification. This project implements Logistic Regression and a simplified Decision Tree from scratch using pure NumPy.

## 📌 Project Overview
- **Logistic Regression:** Custom Sigmoid, Cross-Entropy loss, and Gradient Descent.
- **Decision Tree:** Custom Gini Impurity calculation and 1-level split (Stump).
- **Comparison:** Benchmarked against Scikit-Learn implementations.

## 📂 Project Structure
- \`src/01_data_prep.py\`: Loads Breast Cancer dataset, scales it, and splits it.
- \`src/02_logistic_regression.py\`: Custom Logistic Regression with Cross-Entropy.
- \`src/03_decision_tree.py\`: Custom Gini-based Decision Stump.
- \`src/04_loss_curve.py\`: Visualizes the training loss over time.
- \`reports/\`: Stores generated charts.

## 🚀 How to Run
1. Install dependencies: \`pip install -r requirements.txt\`
2. Run data prep: \`python src/01_data_prep.py\`
3. Run Logistic Regression: \`python src/02_logistic_regression.py\`
4. Run Decision Tree: \`python src/03_decision_tree.py\`
