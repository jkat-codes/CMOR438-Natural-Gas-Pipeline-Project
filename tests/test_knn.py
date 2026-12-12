"""Tests for the student k-nearest-neighbors classifier and regressor."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from dsm_project import KNNClassifier, KNNRegressor

# Two well-separated groups on a line, for examples that can be checked by hand.
LINE = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
LINE_LABELS = np.array(["a", "a", "a", "b", "b", "b"])
LINE_TARGETS = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])


def random_problem(seed: int, n: int = 60, d: int = 3) -> tuple:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, d))
    labels = rng.integers(0, 3, size=n)
    targets = features @ rng.normal(size=d) + rng.normal(size=n)
    queries = rng.normal(size=(15, d))
    return features, labels, targets, queries


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_classifier_votes_with_nearest_group() -> None:
    model = KNNClassifier(n_neighbors=3).fit(LINE, LINE_LABELS)

    assert list(model.predict([[1.4], [10.5]])) == ["a", "b"]


def test_classifier_probabilities_are_vote_shares() -> None:
    # The 3 nearest rows to 6.1 are 10, 2, 11 -> two "b" votes and one "a".
    model = KNNClassifier(n_neighbors=3).fit(LINE, LINE_LABELS)

    np.testing.assert_allclose(model.predict_proba([[6.1]]), [[1 / 3, 2 / 3]])


def test_regressor_averages_neighbor_targets() -> None:
    model = KNNRegressor(n_neighbors=2).fit(LINE, LINE_TARGETS)

    assert model.predict([[1.5]])[0] == pytest.approx(1.5)


def test_regressor_distance_weighting_by_hand() -> None:
    # Query 0.25: neighbors 0 (d=0.25, w=4) and 1 (d=0.75, w=4/3).
    # Weighted mean = (0*4 + 1*4/3) / (16/3) = 0.25.
    model = KNNRegressor(n_neighbors=2, weights="distance").fit(LINE, LINE_TARGETS)

    assert model.predict([[0.25]])[0] == pytest.approx(0.25)


def test_distance_weighting_returns_exact_match() -> None:
    model = KNNRegressor(n_neighbors=3, weights="distance").fit(LINE, LINE_TARGETS)

    assert model.predict([[11.0]])[0] == pytest.approx(11.0)


# ---------------------------------------------------------------------------
# Comparison with scikit-learn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_classifier_matches_sklearn(weights: str, metric: str) -> None:
    features, labels, _, queries = random_problem(seed=0)
    parameters = {"n_neighbors": 5, "weights": weights, "metric": metric}

    ours = KNNClassifier(**parameters).fit(features, labels)
    theirs = KNeighborsClassifier(algorithm="brute", **parameters).fit(features, labels)

    np.testing.assert_allclose(
        ours.predict_proba(queries), theirs.predict_proba(queries)
    )
    np.testing.assert_array_equal(ours.predict(queries), theirs.predict(queries))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_regressor_matches_sklearn(weights: str, metric: str) -> None:
    features, _, targets, queries = random_problem(seed=1)
    parameters = {"n_neighbors": 5, "weights": weights, "metric": metric}

    ours = KNNRegressor(**parameters).fit(features, targets)
    theirs = KNeighborsRegressor(algorithm="brute", **parameters).fit(features, targets)

    np.testing.assert_allclose(ours.predict(queries), theirs.predict(queries))


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_classifier_output_shapes_and_probabilities() -> None:
    features, labels, _, queries = random_problem(seed=2)
    model = KNNClassifier().fit(features, labels)

    probabilities = model.predict_proba(queries)

    assert probabilities.shape == (15, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert model.predict(queries).shape == (15,)


def test_regressor_output_shape() -> None:
    features, _, targets, queries = random_problem(seed=3)

    assert KNNRegressor().fit(features, targets).predict(queries).shape == (15,)


def test_predictions_are_deterministic() -> None:
    features, labels, _, queries = random_problem(seed=4)

    first = KNNClassifier().fit(features, labels).predict_proba(queries)
    second = KNNClassifier().fit(features, labels).predict_proba(queries)

    np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [KNNClassifier, KNNRegressor])
def test_predict_before_fit_raises(estimator: type) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        estimator().predict(np.zeros((1, 1)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_neighbors": 0}, "positive integer"),
        ({"n_neighbors": 2.5}, "positive integer"),
        ({"n_neighbors": 7}, "cannot exceed"),
        ({"weights": "bogus"}, "weights must be one of"),
        ({"metric": "cosine"}, "metric must be one of"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KNNClassifier(**parameters).fit(LINE, LINE_LABELS)


def test_predict_rejects_wrong_column_count() -> None:
    model = KNNRegressor(n_neighbors=2).fit(LINE, LINE_TARGETS)

    with pytest.raises(ValueError, match="fitted with 1"):
        model.predict(np.zeros((2, 3)))
