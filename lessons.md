# Lessons Learned - Classification from Scratch

## 💡 Things I Learned

1. **Cross-Entropy vs. MSE:** I learned why MSE is a bad choice for classification (non-convex loss landscape, vanishing gradients). Cross-Entropy penalizes confident wrong predictions heavily.
2. **The Sigmoid Function:** I learned how to map infinite linear outputs to probabilities (0 to 1) and how the gradient of the Sigmoid simplifies the backpropagation mathematically.
3. **Gini Impurity:** I learned how Decision Trees evaluate splits by looking for the lowest weighted Gini impurity to create pure leaf nodes.
4. **Stratified Splitting:** I learned that using `stratify=y` in `train_test_split` is crucial in classification to maintain the original class proportions in both train and test sets.
5. **The Need for Scaling:** I learned that Logistic Regression requires feature scaling (StandardScaler) to converge, while Decision Trees are scale-invariant.

6. **Fair Comparisons:** My first comparison was misleading: sklearn's `LogisticRegression` uses L2 regularization (C=1.0) by default, and I compared a 1-level stump to a depth-3 tree. Once I matched the objective (`l2 = 1/C`) and the depth, my implementations agreed with sklearn on 99-100% of predictions.
7. **Overfitting in Trees:** With no depth limit, the tree reached 100% training accuracy, but its test accuracy dropped from ~94% (depth 3-4) to ~91%. Limiting `max_depth` / `min_samples_leaf` is the main defense against this.
8. **Accuracy Is Not Enough:** In medical data, recall on the malignant class matters more than overall accuracy, because a missed cancer costs far more than a false alarm.

## ❌ A Mistake I Made

**Log(0) Error:** During the Cross-Entropy calculation, I got `NaN` losses because `log(0)` is undefined. I fixed this by clipping the predicted probabilities between `1e-15` and `1 - 1e-15`.

## 🎤 Potential Interview Questions

**Q1: Why don't we use Mean Squared Error (MSE) for classification?**
*   **Answer:** When combined with the Sigmoid function, MSE results in a non-convex loss function with many local minima, making Gradient Descent hard to converge. It also penalizes probabilistic errors too lightly compared to Cross-Entropy.

**Q2: What is Gini Impurity?**
*   **Answer:** It's a metric used by Decision Trees to measure how mixed the classes are in a node. A Gini of 0 means perfect purity (all samples belong to one class), while a higher Gini indicates a mix of classes. The tree aims to minimize this value.
