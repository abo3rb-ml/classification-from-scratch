"""Unit tests: the from-scratch models must behave like scikit-learn."""
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from models import (
    DecisionTreeScratch,
    LogisticRegressionScratch,
    binary_cross_entropy,
    gini_impurity,
    sigmoid,
)


@pytest.fixture(scope="module")
def breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


# ---------- building blocks ----------
def test_sigmoid_is_numerically_stable():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any overflow warning fails the test
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


def test_binary_cross_entropy_handles_log_zero():
    loss = binary_cross_entropy(np.array([1, 0]), np.array([0.0, 1.0]))
    assert np.isfinite(loss)


@pytest.mark.parametrize(
    "labels, expected",
    [([1, 1, 1], 0.0), ([0, 1], 0.5), ([0, 1, 2], 2 / 3), ([], 0.0)],
)
def test_gini_impurity(labels, expected):
    assert gini_impurity(np.array(labels)) == pytest.approx(expected)


# ---------- logistic regression ----------
def test_logistic_loss_decreases(breast_cancer):
    X_train, _, y_train, _ = breast_cancer
    model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=300).fit(X_train, y_train)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_logistic_l2_matches_sklearn(breast_cancer):
    X_train, X_test, y_train, _ = breast_cancer
    ours = LogisticRegressionScratch(
        learning_rate=0.1, n_iterations=20000, l2=1.0, tol=1e-10
    ).fit(X_train, y_train)
    sk = LogisticRegression(C=1.0, max_iter=1000).fit(X_train, y_train)
    np.testing.assert_allclose(ours.weights_, sk.coef_.ravel(), atol=0.05)
    assert ours.bias_ == pytest.approx(sk.intercept_[0], abs=0.05)
    assert np.array_equal(ours.predict(X_test), sk.predict(X_test))


# ---------- decision tree ----------
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_tree_matches_sklearn(breast_cancer, depth):
    X_train, X_test, y_train, _ = breast_cancer
    ours = DecisionTreeScratch(max_depth=depth).fit(X_train, y_train)
    sk = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
    assert ours.get_n_leaves() == sk.get_n_leaves()
    assert np.mean(ours.predict(X_test) == sk.predict(X_test)) >= 0.99


def test_unlimited_tree_fits_training_data(breast_cancer):
    X_train, _, y_train, _ = breast_cancer
    tree = DecisionTreeScratch(max_depth=None).fit(X_train, y_train)
    assert np.mean(tree.predict(X_train) == y_train) == 1.0


def test_tree_respects_max_depth_and_min_samples_leaf(breast_cancer):
    X_train, _, y_train, _ = breast_cancer
    tree = DecisionTreeScratch(max_depth=4, min_samples_leaf=10).fit(X_train, y_train)
    assert tree.get_depth() <= 4

    def leaf_sizes(node):
        if node.is_leaf:
            return [node.n_samples]
        return leaf_sizes(node.left) + leaf_sizes(node.right)

    assert min(leaf_sizes(tree.root_)) >= 10


def test_tree_multiclass_and_arbitrary_labels():
    X, y = load_iris(return_X_y=True)
    y = y + 10  # labels 10, 11, 12 must be preserved
    tree = DecisionTreeScratch(max_depth=3).fit(X, y)
    assert set(np.unique(tree.predict(X))) <= {10, 11, 12}
    np.testing.assert_allclose(tree.predict_proba(X).sum(axis=1), 1.0)
    assert np.mean(tree.predict(X) == y) > 0.95
