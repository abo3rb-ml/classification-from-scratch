import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load data
X_train = np.load('data/processed/X_train.npy')
y_train = np.load('data/processed/y_train.npy')

# 2. Add Bias term
X_train_b = np.c_[np.ones((X_train.shape[0], 1)), X_train]

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def logistic_regression_gd(X, y, learning_rate=0.1, n_iterations=1000):
    m, n = X.shape
    theta = np.zeros(n)
    loss_history = []
    
    for i in range(n_iterations):
        z = X.dot(theta)
        y_pred_prob = sigmoid(z)
        
        epsilon = 1e-15
        y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)
        loss = - (1/m) * np.sum(y * np.log(y_pred_prob) + (1 - y) * np.log(1 - y_pred_prob))
        loss_history.append(loss)
        
        gradient = (1 / m) * X.T.dot(y_pred_prob - y)
        theta = theta - learning_rate * gradient
        
    return loss_history

# Run and track loss
print("Tracking loss for Logistic Regression...")
loss_history = logistic_regression_gd(X_train_b, y_train, learning_rate=0.1, n_iterations=1000)

# Plot
os.makedirs('reports', exist_ok=True)
plt.figure(figsize=(10, 6))
plt.plot(loss_history, color='purple', linewidth=2)
plt.title('Logistic Regression: Cross-Entropy Loss over Iterations', fontsize=14)
plt.xlabel('Iterations', fontsize=12)
plt.ylabel('Loss (Cross-Entropy)', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/logistic_loss_curve.png')
plt.show()

print("Loss curve saved to reports/logistic_loss_curve.png")