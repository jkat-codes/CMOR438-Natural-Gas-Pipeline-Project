"""Tests for the student classification and regression trees (CART)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SkTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SkTreeRegressor

from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


def random_problem(seed: int, n: int = 200, d: int = 5) -> tuple:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, d))
    labels = rng.integers(0, 3, size=n)
    targets = features @ rng.normal(size=d) + rng.normal(size=n)
    queries = rng.normal(size=(50, d))
    return features, labels, targets, queries


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_classifier_single_split_by_hand() -> None:
    # Classes separate at x = 2.5, so a depth-1 tree splits exactly there.
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    labels = np.array(["a", "a", "b", "b"])

    model = DecisionTreeClassifier(max_depth=1).fit(features, labels)

    assert model.tree_feature_[0] == 0
    assert model.tree_threshold_[0] == pytest.approx(2.5)
    assert list(model.predict([[0.0], [2.4], [2.6], [9.0]])) == ["a", "a", "b", "b"]


def test_regressor_leaves_predict_group_means() -> None:
    # Two groups with means 2 and 11; a depth-1 tree predicts those means.
    features = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    targets = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])

    model = DecisionTreeRegressor(max_depth=1).fit(features, targets)

    np.testing.assert_allclose(model.predict([[1.5], [10.5]]), [2.0, 11.0])
    assert model.tree_threshold_[0] == pytest.approx(6.0)


def test_root_gini_impurity_by_hand() -> None:
    # Root holds 2 of class a, 2 of class b: proportions (0.5, 0.5).
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    model = DecisionTreeClassifier().fit(features, np.array([0, 0, 1, 1]))

    np.testing.assert_allclose(model.tree_value_[0], [0.5, 0.5])
    assert model.get_depth() == 1
    assert model.get_n_leaves() == 2


def test_xor_needs_depth_two() -> None:
    # XOR cannot be separated by one split but can by two.
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])

    shallow = DecisionTreeClassifier(max_depth=1).fit(features, labels)
    deep = DecisionTreeClassifier(max_depth=2).fit(features, labels)

    assert np.mean(shallow.predict(features) == labels) < 1.0
    np.testing.assert_array_equal(deep.predict(features), labels)


# ---------------------------------------------------------------------------
# Comparison with scikit-learn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_depth", [1, 2, 3])
def test_classifier_matches_sklearn(max_depth: int) -> None:
    # Shallow trees on continuous data have no tied splits, so trees match exactly.
    features, labels, _, queries = random_problem(seed=0)

    ours = DecisionTreeClassifier(max_depth=max_depth).fit(features, labels)
    theirs = SkTreeClassifier(max_depth=max_depth, random_state=0)
    theirs.fit(features, labels)

    np.testing.assert_allclose(
        ours.predict_proba(queries), theirs.predict_proba(queries)
    )
    np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_)


@pytest.mark.parametrize("max_depth", [1, 2, 3])
def test_regressor_matches_sklearn(max_depth: int) -> None:
    features, _, targets, queries = random_problem(seed=1)

    ours = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=3)
    theirs = SkTreeRegressor(max_depth=max_depth, min_samples_leaf=3, random_state=0)
    ours.fit(features, targets)
    theirs.fit(features, targets)

    np.testing.assert_allclose(ours.predict(queries), theirs.predict(queries))


def test_fully_grown_trees_fit_training_data_like_sklearn() -> None:
    # Deep trees can differ from sklearn's in tied nodes (sklearn breaks ties
    # at random), but both must fit the training data perfectly.
    features, labels, _, _ = random_problem(seed=2)

    ours = DecisionTreeClassifier().fit(features, labels)
    theirs = SkTreeClassifier(random_state=0).fit(features, labels)

    np.testing.assert_array_equal(ours.predict(features), labels)
    np.testing.assert_array_equal(theirs.predict(features), labels)


# ---------------------------------------------------------------------------
# Core properties, output contract, determinism
# ---------------------------------------------------------------------------


def test_min_samples_leaf_is_respected() -> None:
    features, _, targets, _ = random_problem(seed=3)

    model = DecisionTreeRegressor(min_samples_leaf=10).fit(features, targets)

    leaves = model.tree_feature_ == -1
    assert model.tree_n_samples_[leaves].min() >= 10


def test_max_depth_is_respected() -> None:
    features, labels, _, _ = random_problem(seed=4)

    assert DecisionTreeClassifier(max_depth=4).fit(features, labels).get_depth() <= 4


def test_feature_importances_sum_to_one_and_find_the_signal() -> None:
    # Only feature 2 determines the target.
    rng = np.random.default_rng(5)
    features = rng.normal(size=(300, 4))
    targets = np.where(features[:, 2] > 0, 5.0, -5.0)

    model = DecisionTreeRegressor(max_depth=3).fit(features, targets)

    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 2


def test_output_shapes_and_probabilities() -> None:
    features, labels, targets, queries = random_problem(seed=6)
    classifier = DecisionTreeClassifier(max_depth=5).fit(features, labels)
    regressor = DecisionTreeRegressor(max_depth=5).fit(features, targets)

    probabilities = classifier.predict_proba(queries)

    assert probabilities.shape == (50, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert classifier.predict(queries).shape == (50,)
    assert regressor.predict(queries).shape == (50,)


def test_feature_subsampling_is_reproducible_with_a_seed() -> None:
    features, labels, _, queries = random_problem(seed=7)
    settings = {"max_features": 2, "random_state": 3}

    first = DecisionTreeClassifier(**settings).fit(features, labels)
    second = DecisionTreeClassifier(**settings).fit(features, labels)

    np.testing.assert_array_equal(first.tree_feature_, second.tree_feature_)
    np.testing.assert_array_equal(first.predict(queries), second.predict(queries))


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [DecisionTreeClassifier, DecisionTreeRegressor])
def test_predict_before_fit_raises(estimator: type) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        estimator().predict(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"max_depth": 0}, "max_depth must be"),
        ({"min_samples_split": 1}, "min_samples_split must be"),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be"),
        ({"max_features": 9}, "max_features must be"),
        ({"max_features": "log"}, "max_features must be"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    features, labels, _, _ = random_problem(seed=8)
    with pytest.raises(ValueError, match=message):
        DecisionTreeClassifier(**parameters).fit(features, labels)


def test_predict_rejects_wrong_column_count() -> None:
    features, _, targets, _ = random_problem(seed=9)
    model = DecisionTreeRegressor(max_depth=2).fit(features, targets)

    with pytest.raises(ValueError, match="fitted with 5"):
        model.predict(np.zeros((2, 3)))
