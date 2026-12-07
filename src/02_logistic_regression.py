import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load data
X_train = np.load('data/processed/X_train.npy')
y_train = np.load('data/processed/y_train.npy')
X_test = np.load('data/processed/X_test.npy')
y_test = np.load('data/processed/y_test.npy')

# 2. Add Bias Term (Column of 1s) - just like Linear Regression
X_train_b = np.c_[np.ones((X_train.shape[0], 1)), X_train]
X_test_b = np.c_[np.ones((X_test.shape[0], 1)), X_test]

# ==========================================
# Method A: Logistic Regression from Scratch
# ==========================================
def sigmoid(z):
    # Clip z to avoid overflow in exp (especially for large negative numbers)
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def logistic_regression_gd(X, y, learning_rate=0.1, n_iterations=1000):
    m, n = X.shape
    theta = np.zeros(n)
    loss_history = []
    
    for i in range(n_iterations):
        # 1. Linear combination
        z = X.dot(theta)
        
        # 2. Sigmoid (Probabilities)
        y_pred_prob = sigmoid(z)
        
        # 3. Cross-Entropy Loss
        # Add a tiny epsilon to avoid log(0)
        epsilon = 1e-15
        y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)
        loss = - (1/m) * np.sum(y * np.log(y_pred_prob) + (1 - y) * np.log(1 - y_pred_prob))
        loss_history.append(loss)
        
        # 4. Gradient Calculation (Mathematically derived from Cross-Entropy + Sigmoid)
        gradient = (1 / m) * X.T.dot(y_pred_prob - y)
        
        # 5. Update Theta
        theta = theta - learning_rate * gradient
        
    return theta, loss_history

print("--- Logistic Regression (From Scratch) ---")
t0 = time.time()
theta_scratch, loss_history = logistic_regression_gd(X_train_b, y_train, learning_rate=0.1, n_iterations=1000)
t1 = time.time()
print(f"Training time: {t1 - t0:.4f} seconds")
print(f"Final Loss: {loss_history[-1]:.4f}")

# Predict (0 or 1) based on threshold 0.5
y_pred_prob_scratch = sigmoid(X_test_b.dot(theta_scratch))
y_pred_scratch = (y_pred_prob_scratch >= 0.5).astype(int)
acc_scratch = accuracy_score(y_test, y_pred_scratch)
print(f"Accuracy (From Scratch): {acc_scratch * 100:.2f}%")

# ==========================================
# Method B: Scikit-Learn
# ==========================================
print("\n--- Scikit-Learn ---")
sk_model = LogisticRegression(max_iter=1000)
sk_model.fit(X_train, y_train) # Note: We don't pass the bias column (sklearn does it)
y_pred_sk = sk_model.predict(X_test)
acc_sk = accuracy_score(y_test, y_pred_sk)
print(f"Accuracy (Scikit-Learn): {acc_sk * 100:.2f}%")