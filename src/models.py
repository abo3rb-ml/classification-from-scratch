"""Classification models implemented from scratch with NumPy only."""
import numpy as np


# ==========================================
# Logistic Regression
# ==========================================
def sigmoid(z):
    """Numerically stable sigmoid (no overflow for large |z|, no clipping needed)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(y_true, y_prob, eps=1e-15):
    """Mean binary cross-entropy. Probabilities are clipped to avoid log(0)."""
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))


class LogisticRegressionScratch:
    """Binary logistic regression trained with batch gradient descent.

    Parameters
    ----------
    learning_rate : float
        Gradient descent step size.
    n_iterations : int
        Maximum number of gradient descent steps.
    l2 : float
        L2 regularization strength. The penalty is (l2 / 2m) * ||w||^2, so
        l2 = 1 / C matches scikit-learn's LogisticRegression(C=C).
        The bias is not regularized.
    tol : float or None
        Stop early when the loss improves by less than `tol` between steps.
    """

    def __init__(self, learning_rate=0.1, n_iterations=1000, l2=0.0, tol=None):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l2 = l2
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        m, n = X.shape

        self.weights_ = np.zeros(n)
        self.bias_ = 0.0
        self.loss_history_ = []

        for _ in range(self.n_iterations):
            # 1. Forward pass: linear combination -> probabilities
            y_prob = sigmoid(X @ self.weights_ + self.bias_)

            # 2. Cross-entropy loss (+ optional L2 penalty)
            loss = binary_cross_entropy(y, y_prob)
            loss += (self.l2 / (2 * m)) * np.sum(self.weights_ ** 2)
            self.loss_history_.append(loss)

            # 3. Gradient (sigmoid + cross-entropy simplifies to X^T (p - y) / m)
            error = y_prob - y
            grad_w = (X.T @ error) / m + (self.l2 / m) * self.weights_
            grad_b = error.mean()

            # 4. Update
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

            if (
                self.tol is not None
                and len(self.loss_history_) > 1
                and abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.tol
            ):
                break

        return self

    def predict_proba(self, X):
        """Probability of the positive class (1)."""
        return sigmoid(np.asarray(X, dtype=float) @ self.weights_ + self.bias_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ==========================================
# Decision Tree (CART with Gini impurity)
# ==========================================
def gini_impurity(y):
    """Gini = 1 - sum_k p_k^2. Works for any number of classes."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p ** 2)


class _Node:
    """A tree node. Leaves have left = right = None."""

    __slots__ = ("feature", "threshold", "left", "right", "value", "gini", "n_samples")

    def __init__(self, value, gini, n_samples):
        self.value = value  # class counts at this node
        self.gini = gini
        self.n_samples = n_samples
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

    @property
    def is_leaf(self):
        return self.left is None


class DecisionTreeScratch:
    """Recursive CART decision tree classifier using Gini impurity.

    Parameters
    ----------
    max_depth : int or None
        Maximum depth of the tree (None = grow until leaves are pure).
    min_samples_split : int
        Minimum number of samples a node needs to be split.
    min_samples_leaf : int
        Minimum number of samples each child must contain.
    """

    def __init__(self, max_depth=3, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    # ---------- training ----------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        y_idx = np.searchsorted(self.classes_, y)  # map labels to 0..K-1
        self.root_ = self._grow(X, y_idx, depth=0)
        return self

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        node = _Node(value=counts, gini=gini_impurity(y), n_samples=len(y))

        # Stopping criteria
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or node.gini == 0.0
        ):
            return node

        feature, threshold = self._best_split(X, y, node.gini)
        if feature is None:  # no split improves impurity
            return node

        mask = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y, parent_gini):
        """Find the (feature, threshold) with the lowest weighted Gini.

        For each feature, samples are sorted once and class counts are
        accumulated with cumsum, so every candidate threshold is evaluated in
        O(m) instead of O(m^2). Thresholds are midpoints between consecutive
        distinct values (same convention as scikit-learn).
        """
        m = len(y)
        n_classes = len(self.classes_)
        n_left = np.arange(1, m)
        n_right = m - n_left
        size_ok = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)

        best_feature, best_threshold, best_gini = None, None, parent_gini
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="mergesort")
            xs = X[order, f]
            onehot = np.eye(n_classes)[y[order]]

            left_counts = np.cumsum(onehot, axis=0)[:-1]  # split after sample i
            right_counts = onehot.sum(axis=0) - left_counts

            gini_left = 1.0 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            gini_right = 1.0 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
            weighted = (n_left * gini_left + n_right * gini_right) / m

            valid = (xs[1:] > xs[:-1]) & size_ok  # can't split between equal values
            if not valid.any():
                continue
            weighted = np.where(valid, weighted, np.inf)

            i = int(np.argmin(weighted))
            if weighted[i] < best_gini - 1e-12:
                best_feature = f
                best_threshold = (xs[i] + xs[i + 1]) / 2.0
                best_gini = weighted[i]

        return best_feature, best_threshold

    # ---------- inference ----------
    def _leaf(self, x):
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        counts = np.array([self._leaf(x).value for x in X], dtype=float)
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ---------- introspection ----------
    def get_depth(self):
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))

        return depth(self.root_)

    def get_n_leaves(self):
        def leaves(node):
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)

        return leaves(self.root_)

    def export_text(self, feature_names=None, class_names=None, decimals=3):
        """Human-readable view of the learned rules (similar to sklearn.tree.export_text)."""
        lines = []

        def fname(f):
            return feature_names[f] if feature_names is not None else f"feature_{f}"

        def recurse(node, indent):
            pad = "|   " * indent
            if node.is_leaf:
                k = int(np.argmax(node.value))
                label = class_names[k] if class_names is not None else self.classes_[k]
                lines.append(
                    f"{pad}|--- class: {label} "
                    f"(samples={node.n_samples}, gini={node.gini:.3f})"
                )
                return
            thr = f"{node.threshold:.{decimals}f}"
            lines.append(f"{pad}|--- {fname(node.feature)} <= {thr}")
            recurse(node.left, indent + 1)
            lines.append(f"{pad}|--- {fname(node.feature)} >  {thr}")
            recurse(node.right, indent + 1)

        recurse(self.root_, 0)
        return "\n".join(lines)
