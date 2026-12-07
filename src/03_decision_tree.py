import numpy as np
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load data
X_train = np.load('data/processed/X_train.npy')
y_train = np.load('data/processed/y_train.npy')
X_test = np.load('data/processed/X_test.npy')
y_test = np.load('data/processed/y_test.npy')

# ==========================================
# Method A: Decision Tree from Scratch
# ==========================================
def gini_impurity(y):
    if len(y) == 0:
        return 0
    p1 = np.sum(y == 1) / len(y)
    p0 = np.sum(y == 0) / len(y)
    return 1 - (p1**2 + p0**2)

def create_split(X, y, feature_idx, threshold):
    left_mask = X[:, feature_idx] <= threshold
    right_mask = ~left_mask
    return left_mask, right_mask

def find_best_split(X, y):
    best_gini = 999
    best_split = {}
    n_features = X.shape[1]
    
    # Try a subset of features (for speed)
    # In a full implementation, we would try all features and all possible thresholds
    for feature_idx in range(n_features):
        thresholds = np.unique(X[:, feature_idx])
        for threshold in thresholds:
            left_mask, right_mask = create_split(X, y, feature_idx, threshold)
            
            if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
                continue
                
            # Calculate weighted Gini
            left_gini = gini_impurity(y[left_mask])
            right_gini = gini_impurity(y[right_mask])
            weighted_gini = (len(y[left_mask]) / len(y)) * left_gini + (len(y[right_mask]) / len(y)) * right_gini
            
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_split = {
                    'feature_idx': feature_idx,
                    'threshold': threshold,
                    'left_mask': left_mask,
                    'right_mask': right_mask,
                    'gini': best_gini
                }
    return best_split

print("--- Decision Tree (From Scratch - Simplified) ---")
t0 = time.time()

# For the sake of simplicity in this scratch version, we will only build a tree of depth 1 (a stump)
# Building a full recursive tree from scratch requires careful handling of recursive class structures.
# Let's just find the SINGLE BEST split to understand the concept.
best_split = find_best_split(X_train, y_train)

t1 = time.time()
print(f"Time to find best split: {t1 - t0:.4f} seconds")
print(f"Best Gini Impurity: {best_split['gini']:.4f}")
print(f"Best Feature Index: {best_split['feature_idx']}, Threshold: {best_split['threshold']:.4f}")

# Make predictions based on the best split (Majority vote in each leaf)
y_pred_scratch = np.zeros(len(X_test))
# Find which side of the split the test data falls on
test_left_mask = X_test[:, best_split['feature_idx']] <= best_split['threshold']
test_right_mask = ~test_left_mask

# Predict majority class from training data for left and right sides
left_majority = np.round(np.mean(y_train[best_split['left_mask']]))
right_majority = np.round(np.mean(y_train[best_split['right_mask']]))

y_pred_scratch[test_left_mask] = left_majority
y_pred_scratch[test_right_mask] = right_majority

acc_scratch = accuracy_score(y_test, y_pred_scratch)
print(f"Accuracy (1-Split Stump): {acc_scratch * 100:.2f}%")

# ==========================================
# Method B: Scikit-Learn Decision Tree
# ==========================================
print("\n--- Scikit-Learn Decision Tree ---")
sk_tree = DecisionTreeClassifier(random_state=42, max_depth=3)
sk_tree.fit(X_train, y_train)
y_pred_sk = sk_tree.predict(X_test)
print(f"Accuracy (Sklearn max_depth=3): {accuracy_score(y_test, y_pred_sk) * 100:.2f}%")