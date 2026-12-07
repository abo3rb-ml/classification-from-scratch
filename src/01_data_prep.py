import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# 1. Load the dataset
print("Loading Breast Cancer dataset...")
data = load_breast_cancer()
X = data.data
y = data.target

print(f"Original data shape: {X.shape}")
print(f"Classes: {data.target_names}") # 0 = Malignant, 1 = Benign

# 2. Split into Train and Test sets (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Note: stratify=y ensures the same proportion of classes in train and test

print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")

# 3. Scale the features
# We scale for Logistic Regression (Gradient Descent needs it)
# We will still use the scaled data for Decision Tree, it doesn't hurt.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Save the processed data
os.makedirs('data/processed', exist_ok=True)
np.save('data/processed/X_train.npy', X_train_scaled)
np.save('data/processed/y_train.npy', y_train)
np.save('data/processed/X_test.npy', X_test_scaled)
np.save('data/processed/y_test.npy', y_test)

print("\nData preparation complete. Saved to data/processed/")
print(f"Class balance in Train: Benign={np.sum(y_train==1)}, Malignant={np.sum(y_train==0)}")