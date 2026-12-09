# Classification from Scratch (NumPy)

A deep dive into the mathematical foundations of classification. This project implements **Logistic Regression** and a **recursive CART Decision Tree** from scratch using pure NumPy, and benchmarks both against scikit-learn on the Breast Cancer dataset.

## 📌 Project Overview
- **Logistic Regression:** numerically stable Sigmoid, Cross-Entropy loss, batch Gradient Descent, optional L2 regularization (`l2 = 1/C`, same objective as scikit-learn).
- **Decision Tree:** Gini impurity, recursive splitting with `max_depth` / `min_samples_split` / `min_samples_leaf`, midpoint thresholds, and a text export of the learned rules.
- **Comparison:** same hyper-parameters as `sklearn.linear_model.LogisticRegression` and `sklearn.tree.DecisionTreeClassifier`, evaluated with accuracy, malignant recall/precision and confusion matrices.

## 📂 Project Structure
```
src/
├── models.py                 # LogisticRegressionScratch, DecisionTreeScratch (NumPy only)
├── utils.py                  # paths, data loading, evaluation metrics
├── 01_data_prep.py           # load, stratified split, scale (fit on train only)
├── 02_logistic_regression.py # scratch vs scikit-learn logistic regression
├── 03_decision_tree.py       # depth sweep + learned rules, scratch vs scikit-learn
└── 04_loss_curve.py          # loss curves for several learning rates
tests/                        # pytest suite comparing scratch models to scikit-learn
reports/                      # generated charts
```

## 🚀 How to Run
```bash
pip install -r requirements.txt
python src/01_data_prep.py
python src/02_logistic_regression.py
python src/03_decision_tree.py
python src/04_loss_curve.py          # add --show to open the plot window
```
Scripts resolve paths relative to the project root, so they can be run from any directory.

## 🧪 Tests
The test suite checks the scratch models against scikit-learn (matching weights, leaves and predictions), plus numerical stability, stopping criteria and multi-class support.
```bash
pip install -r requirements-dev.txt
pytest -q
```

## 📊 Results (test set, 114 samples)
| Model | Accuracy | Malignant recall |
|---|---|---|
| Logistic Regression — scratch (no regularization) | 97.37% | 97.62% |
| Logistic Regression — scratch (L2, `l2=1.0`) | 98.25% | 97.62% |
| Logistic Regression — scikit-learn (`C=1.0`) | 98.25% | 97.62% |
| Decision Tree — scratch (`max_depth=3`) | 93.86% | 90.48% |
| Decision Tree — scikit-learn (`max_depth=3`) | 93.86% | 90.48% |

The scratch implementations agree with scikit-learn on 99–100% of test predictions. See [report.md](report.md) for the analysis.
