"""Tests for the student multilayer perceptron classifier and regressor."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier as SkMLPClassifier

from dsm_project.algorithms.student.supervised_learning.logistic_regression import (
    LogisticRegression,
)
from dsm_project.algorithms.student.supervised_learning.mlp import (
    MLPClassifier,
    MLPRegressor,
)

XOR = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_LABELS = np.array([0, 1, 1, 0])


def blobs(seed: int, per_class: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    points = np.vstack(
        [c + rng.normal(scale=0.5, size=(per_class, 2)) for c in centers]
    )
    return points, np.repeat(np.array(["a", "b", "c"]), per_class)


def numeric_gradients(model, weights, biases, features, targets, step=1e-6):
    """Central-difference gradients of the loss with respect to every parameter."""

    def loss() -> float:
        return model._loss_and_gradients(weights, biases, features, targets)[0]

    grads = []
    for parameters in (*weights, *biases):
        numeric = np.zeros_like(parameters)
        for index in np.ndindex(parameters.shape):
            original = parameters[index]
            parameters[index] = original + step
            loss_plus = loss()
            parameters[index] = original - step
            loss_minus = loss()
            parameters[index] = original
            numeric[index] = (loss_plus - loss_minus) / (2 * step)
        grads.append(numeric)
    return grads


# ---------------------------------------------------------------------------
# Core computations: backpropagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [MLPClassifier, MLPRegressor])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_backpropagation_matches_finite_differences(
    estimator: type, activation: str
) -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(6, 3))
    if estimator is MLPClassifier:
        targets = np.eye(3)[np.array([0, 1, 2, 0, 1, 2])]
    else:
        targets = rng.normal(size=(6, 1))
    model = estimator(hidden_layer_sizes=(4, 3), activation=activation, alpha=0.1)
    weights, biases = model._initialize(3, targets.shape[1], rng)
    biases = [b + rng.normal(scale=0.1, size=b.shape) for b in biases]

    _, weight_grads, bias_grads = model._loss_and_gradients(
        weights, biases, features, targets
    )
    numeric = numeric_gradients(model, weights, biases, features, targets)

    for analytic, approx in zip([*weight_grads, *bias_grads], numeric, strict=False):
        np.testing.assert_allclose(analytic, approx, atol=1e-6)


def test_forward_pass_matches_sklearn_with_the_same_weights() -> None:
    # Give sklearn's network our trained weights; both must output the same
    # probabilities, which checks our forward pass and softmax.
    features, labels = blobs(seed=1)
    ours = MLPClassifier(hidden_layer_sizes=(8, 5), random_state=0, max_epochs=20)
    ours.fit(features, labels)

    theirs = SkMLPClassifier(hidden_layer_sizes=(8, 5), max_iter=1, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it will not converge in one iteration
        theirs.fit(features, labels)
    theirs.coefs_ = [w.copy() for w in ours.coefs_]
    theirs.intercepts_ = [b.copy() for b in ours.intercepts_]

    np.testing.assert_allclose(
        ours.predict_proba(features), theirs.predict_proba(features)
    )


# ---------------------------------------------------------------------------
# Hand-checkable behavior
# ---------------------------------------------------------------------------


def test_hidden_layer_solves_xor_where_logistic_regression_cannot() -> None:
    # XOR is not linearly separable: a linear model gets at most 3 of 4 right.
    linear = LogisticRegression().fit(XOR, XOR_LABELS)
    network = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.5,
        batch_size=4,
        max_epochs=2000,
        random_state=0,
    ).fit(XOR, XOR_LABELS)

    assert np.mean(linear.predict(XOR) == XOR_LABELS) < 1.0
    np.testing.assert_array_equal(network.predict(XOR), XOR_LABELS)


def test_classifier_separates_blobs() -> None:
    features, labels = blobs(seed=2)

    model = MLPClassifier(random_state=0).fit(features, labels)

    assert np.mean(model.predict(features) == labels) > 0.95


def test_regressor_learns_a_curve_a_line_cannot() -> None:
    rng = np.random.default_rng(3)
    x = rng.uniform(-3, 3, size=(200, 1))
    y = np.sin(x[:, 0])

    # tanh suits a smooth target; ReLU with this step size oscillates.
    model = MLPRegressor(
        hidden_layer_sizes=(32,),
        activation="tanh",
        learning_rate=0.05,
        max_epochs=500,
        random_state=0,
    ).fit(x, y)

    line = np.polyval(np.polyfit(x[:, 0], y, 1), x[:, 0])
    network_mse = np.mean((model.predict(x) - y) ** 2)
    assert network_mse < 0.25 * np.mean((line - y) ** 2)


def test_training_loss_decreases() -> None:
    features, labels = blobs(seed=4)

    model = MLPClassifier(random_state=0).fit(features, labels)

    assert model.loss_history_[-1] < 0.5 * model.loss_history_[0]


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_shapes_probabilities_and_labels() -> None:
    features, labels = blobs(seed=5)
    model = MLPClassifier(hidden_layer_sizes=(16, 8), random_state=0, max_epochs=20)
    model.fit(features, labels)

    probabilities = model.predict_proba(features)

    assert [w.shape for w in model.coefs_] == [(2, 16), (16, 8), (8, 3)]
    assert probabilities.shape == (features.shape[0], 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(features)) <= {"a", "b", "c"}
    assert model.loss_history_.shape == (model.n_iter_,)


def test_regressor_output_shape() -> None:
    features, _ = blobs(seed=6)
    model = MLPRegressor(max_epochs=5, random_state=0).fit(features, features[:, 0])

    assert model.predict(features[:7]).shape == (7,)


def test_same_seed_gives_same_network() -> None:
    features, labels = blobs(seed=7)

    first = MLPClassifier(random_state=3, max_epochs=20).fit(features, labels)
    second = MLPClassifier(random_state=3, max_epochs=20).fit(features, labels)

    for a, b in zip(first.coefs_, second.coefs_, strict=False):
        np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_networks() -> None:
    features, labels = blobs(seed=8)

    first = MLPClassifier(random_state=1, max_epochs=5).fit(features, labels)
    second = MLPClassifier(random_state=2, max_epochs=5).fit(features, labels)

    assert not np.array_equal(first.coefs_[0], second.coefs_[0])


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [MLPClassifier, MLPRegressor])
def test_predict_before_fit_raises(estimator: type) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        estimator().predict(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"hidden_layer_sizes": ()}, "hidden_layer_sizes must be"),
        ({"hidden_layer_sizes": (8, 0)}, "hidden_layer_sizes must be"),
        ({"activation": "sigmoid"}, "activation must be one of"),
        ({"learning_rate": 0.0}, "learning_rate must be positive"),
        ({"batch_size": 0}, "batch_size must be"),
        ({"alpha": -1.0}, "alpha must be nonnegative"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    features, labels = blobs(seed=9)
    with pytest.raises(ValueError, match=message):
        MLPClassifier(**parameters).fit(features, labels)


def test_rejects_a_single_class() -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        MLPClassifier().fit(np.eye(3), np.array(["a", "a", "a"]))


def test_predict_rejects_wrong_column_count() -> None:
    features, labels = blobs(seed=10)
    model = MLPClassifier(max_epochs=2, random_state=0).fit(features, labels)

    with pytest.raises(ValueError, match="fitted with 2"):
        model.predict(np.zeros((2, 3)))
