# Project 4: Logistic Regression & Decision Tree from Scratch — Plan

## 1. The Problem
Build two classification algorithms from scratch using NumPy to understand their core mathematical mechanisms, and compare them against Scikit-Learn.

## 2. Required Implementations
- **Logistic Regression:** Implement the Sigmoid function, Cross-Entropy Loss, and Gradient Descent from scratch.
- **Decision Tree:** Implement Gini Impurity, recursive splitting, and a stopping criterion (max_depth).
- **Comparison:** Benchmark custom implementations against `sklearn.linear_model.LogisticRegression` and `sklearn.tree.DecisionTreeClassifier`.

## 3. Success Metrics
- Custom Logistic Regression achieves > 90% accuracy (similar to Scikit-Learn).
- Decision Tree achieves > 90% accuracy and visually explains the splits.
- Plot the Loss Curve for Logistic Regression to prove convergence.

## 4. Pre-Data Predictions
- Logistic Regression will be faster and perform better on linearly separable data.
- Decision Tree will be prone to overfitting if we don't limit its depth.
- The default Scikit-Learn implementations will have slight differences due to built-in regularization and optimized stopping criteria.

## 5. Data
- **Dataset:** Breast Cancer Dataset (available in `sklearn.datasets`).
- **Target:** Binary Classification (0 = Malignant, 1 = Benign).
