"""Tests for the student softmax logistic regression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from dsm_project.algorithms.student.linear_models import LogisticRegression


def standardized(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Random features with mean 0 and standard deviation 1 in every column."""

    features = rng.normal(size=(n, d))
    return (features - features.mean(axis=0)) / features.std(axis=0)


def three_blobs(rng: np.random.Generator, per_class: int = 30) -> tuple:
    """Three well-separated 2-D clusters labeled with strings."""

    centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    clusters = [c + rng.normal(scale=0.5, size=(per_class, 2)) for c in centers]
    features = np.vstack(clusters)
    labels = np.repeat(np.array(["a", "b", "c"]), per_class)
    return features, labels


def test_logistic_gradient_matches_finite_differences() -> None:
    # The analytic gradient must agree with central differences of the loss.
    rng = np.random.default_rng(10)
    features = rng.normal(size=(6, 3))
    encoded = np.array([0, 1, 2, 0, 1, 1])
    one_hot = np.eye(3)[encoded]
    model = LogisticRegression(alpha=0.1, class_weight="balanced")
    row_weights = model._row_weights(encoded, 3)
    coef = rng.normal(size=(3, 3))
    intercept = rng.normal(size=3)

    _, grad_coef, grad_intercept = model._loss_and_gradient(
        coef, intercept, features, one_hot, row_weights
    )

    def loss_at(trial_coef: np.ndarray, trial_intercept: np.ndarray) -> float:
        return model._loss_and_gradient(
            trial_coef, trial_intercept, features, one_hot, row_weights
        )[0]

    step = 1e-6
    numeric_coef = np.zeros_like(coef)
    for index in np.ndindex(coef.shape):
        plus, minus = coef.copy(), coef.copy()
        plus[index] += step
        minus[index] -= step
        numeric_coef[index] = (loss_at(plus, intercept) - loss_at(minus, intercept)) / (
            2 * step
        )

    numeric_intercept = np.zeros_like(intercept)
    for k in range(intercept.size):
        plus, minus = intercept.copy(), intercept.copy()
        plus[k] += step
        minus[k] -= step
        numeric_intercept[k] = (loss_at(coef, plus) - loss_at(coef, minus)) / (2 * step)

    np.testing.assert_allclose(grad_coef, numeric_coef, atol=1e-7)
    np.testing.assert_allclose(grad_intercept, numeric_intercept, atol=1e-7)


def test_logistic_probabilities_are_valid() -> None:
    rng = np.random.default_rng(11)
    features, labels = three_blobs(rng)
    model = LogisticRegression().fit(features, labels)

    probabilities = model.predict_proba(features)

    assert probabilities.shape == (features.shape[0], 3)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_logistic_separates_well_separated_classes() -> None:
    rng = np.random.default_rng(12)
    features, labels = three_blobs(rng)

    model = LogisticRegression().fit(features, labels)

    assert np.mean(model.predict(features) == labels) == 1.0


def test_logistic_matches_sklearn_probabilities() -> None:
    # sklearn minimizes C * sum(cross-entropy) + ||W||^2 / 2, which has the same
    # minimizer as ours when alpha = 1 / (n * C).
    rng = np.random.default_rng(13)
    n = 120
    features = standardized(rng, n, 3)
    scores = features @ rng.normal(size=(3, 3))
    labels = np.argmax(scores + rng.gumbel(size=scores.shape), axis=1)

    ours = LogisticRegression(
        alpha=1.0 / n, learning_rate=0.5, max_iterations=50_000, tolerance=1e-10
    ).fit(features, labels)
    reference = SkLogisticRegression(C=1.0, tol=1e-10, max_iter=10_000)
    theirs = reference.fit(features, labels)

    np.testing.assert_allclose(
        ours.predict_proba(features), theirs.predict_proba(features), atol=1e-3
    )


def test_logistic_returns_original_string_labels() -> None:
    rng = np.random.default_rng(14)
    features, labels = three_blobs(rng)

    model = LogisticRegression().fit(features, labels)

    assert list(model.classes_) == ["a", "b", "c"]
    assert set(model.predict(features)) <= {"a", "b", "c"}


def test_logistic_balanced_weights_raise_rare_class_recall() -> None:
    # 200 common points versus 10 rare ones that overlap with them.
    rng = np.random.default_rng(15)
    common = rng.normal(loc=0.0, size=(200, 2))
    rare = rng.normal(loc=1.5, size=(10, 2))
    features = np.vstack([common, rare])
    labels = np.array([0] * 200 + [1] * 10)

    plain = LogisticRegression().fit(features, labels)
    balanced = LogisticRegression(class_weight="balanced").fit(features, labels)

    def rare_recall(model: LogisticRegression) -> float:
        return float(np.mean(model.predict(rare) == 1))

    assert rare_recall(balanced) > rare_recall(plain)


def test_logistic_fit_is_deterministic() -> None:
    rng = np.random.default_rng(16)
    features, labels = three_blobs(rng)

    first = LogisticRegression().fit(features, labels)
    second = LogisticRegression().fit(features, labels)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.intercept_, second.intercept_)


def test_logistic_rejects_a_single_class() -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        LogisticRegression().fit(np.eye(3), np.array(["a", "a", "a"]))


def test_logistic_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        LogisticRegression().predict(np.zeros((2, 2)))


def test_logistic_rejects_unknown_class_weight() -> None:
    with pytest.raises(ValueError, match="class_weight must be one of"):
        LogisticRegression(class_weight="bogus").fit(np.eye(3), np.array([0, 1, 1]))


def test_logistic_predict_rejects_wrong_column_count() -> None:
    model = LogisticRegression().fit(np.eye(3), np.array([0, 1, 1]))
    with pytest.raises(ValueError, match="fitted with 3"):
        model.predict_proba(np.zeros((2, 4)))