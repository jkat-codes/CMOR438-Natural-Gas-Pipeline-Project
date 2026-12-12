"""Tests for the student random forest classifier and regressor."""

from __future__ import annotations

import numpy as np
import pytest

from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)
from dsm_project.algorithms.student.supervised_learning.random_forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)


def blobs(seed: int, per_class: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    points = np.vstack([c + rng.normal(size=(per_class, 2)) for c in centers])
    return points, np.repeat(np.array(["a", "b", "c"]), per_class)


def noisy_curve(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(n, 1))
    return x, np.sin(x[:, 0]) * 2 + rng.normal(scale=0.5, size=n)


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_one_tree_without_bootstrap_is_a_single_tree() -> None:
    # With B = 1, no bootstrap, and all features, the forest is just a CART tree.
    features, labels = blobs(seed=0)
    queries = np.random.default_rng(1).normal(size=(20, 2)) * 3

    forest = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None)
    tree = DecisionTreeClassifier()

    np.testing.assert_allclose(
        forest.fit(features, labels).predict_proba(queries),
        tree.fit(features, labels).predict_proba(queries),
    )


def test_regressor_prediction_is_mean_of_tree_predictions() -> None:
    features, targets = noisy_curve(seed=2, n=80)
    forest = RandomForestRegressor(n_estimators=7, random_state=0).fit(
        features, targets
    )
    queries = np.linspace(-3, 3, 11)[:, None]

    tree_mean = np.mean([tree.predict(queries) for tree in forest.estimators_], axis=0)

    np.testing.assert_allclose(forest.predict(queries), tree_mean)


# ---------------------------------------------------------------------------
# Core behavior
# ---------------------------------------------------------------------------


def test_classifier_separates_blobs() -> None:
    features, labels = blobs(seed=3)
    test_features, test_labels = blobs(seed=4)

    model = RandomForestClassifier(n_estimators=30, random_state=0).fit(
        features, labels
    )

    assert np.mean(model.predict(test_features) == test_labels) > 0.95


def test_averaging_reduces_variance_compared_with_one_deep_tree() -> None:
    # A single fully grown tree chases the noise; the forest's average does not.
    features, targets = noisy_curve(seed=5, n=200)
    test_features, test_targets = noisy_curve(seed=6, n=500)

    tree = DecisionTreeRegressor().fit(features, targets)
    forest = RandomForestRegressor(n_estimators=50, max_features=None, random_state=0)
    forest.fit(features, targets)

    tree_mse = np.mean((tree.predict(test_features) - test_targets) ** 2)
    forest_mse = np.mean((forest.predict(test_features) - test_targets) ** 2)
    assert forest_mse < tree_mse


def test_class_missing_from_a_bootstrap_sample_keeps_its_column() -> None:
    # Only one row of class "rare": many bootstrap samples will miss it.
    features, labels = blobs(seed=7)
    features = np.vstack([features, [[20.0, 20.0]]])
    labels = np.append(labels, "rare")

    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        features, labels
    )

    assert list(model.classes_) == ["a", "b", "c", "rare"]
    assert model.predict_proba(features).shape == (features.shape[0], 4)


def test_feature_importances_sum_to_one_and_find_the_signal() -> None:
    rng = np.random.default_rng(8)
    features = rng.normal(size=(200, 4))
    targets = np.where(features[:, 1] > 0, 3.0, -3.0) + rng.normal(scale=0.1, size=200)

    model = RandomForestRegressor(n_estimators=20, random_state=0).fit(
        features, targets
    )

    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 1


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_output_shapes_and_probabilities() -> None:
    features, labels = blobs(seed=9)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        features, labels
    )

    probabilities = model.predict_proba(features)

    assert len(model.estimators_) == 10
    assert probabilities.shape == (features.shape[0], 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_same_seed_gives_same_forest() -> None:
    features, targets = noisy_curve(seed=10, n=100)

    first = RandomForestRegressor(n_estimators=10, random_state=4).fit(
        features, targets
    )
    second = RandomForestRegressor(n_estimators=10, random_state=4).fit(
        features, targets
    )

    np.testing.assert_array_equal(first.predict(features), second.predict(features))


def test_different_seeds_give_different_forests() -> None:
    features, targets = noisy_curve(seed=11, n=100)

    first = RandomForestRegressor(n_estimators=10, random_state=1).fit(
        features, targets
    )
    second = RandomForestRegressor(n_estimators=10, random_state=2).fit(
        features, targets
    )

    assert not np.array_equal(first.predict(features), second.predict(features))


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [RandomForestClassifier, RandomForestRegressor])
def test_predict_before_fit_raises(estimator: type) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        estimator().predict(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_estimators": 0}, "n_estimators must be"),
        ({"max_features": 5}, "max_features must be"),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    features, labels = blobs(seed=12)
    with pytest.raises(ValueError, match=message):
        RandomForestClassifier(**parameters).fit(features, labels)


def test_predict_rejects_wrong_column_count() -> None:
    features, labels = blobs(seed=13)
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(features, labels)

    with pytest.raises(ValueError, match="fitted with 2"):
        model.predict(np.zeros((2, 5)))
