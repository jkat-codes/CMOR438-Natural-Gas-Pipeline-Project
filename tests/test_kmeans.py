"""Tests for the student k-means clustering."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.student.unsupervised_learning.kmeans import KMeans


def blobs(seed: int, per_cluster: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Three well-separated 2-D clusters and their true labels."""

    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    points = np.vstack(
        [c + rng.normal(scale=0.6, size=(per_cluster, 2)) for c in centers]
    )
    truth = np.repeat(np.arange(3), per_cluster)
    return points, truth


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_two_obvious_clusters_by_hand() -> None:
    # Groups {0, 1} and {10, 12}: centers 0.5 and 11.
    # Inertia = 0.25 + 0.25 + 1 + 1 = 2.5.
    points = np.array([[0.0], [1.0], [10.0], [12.0]])

    model = KMeans(n_clusters=2, random_state=0).fit(points)

    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [0.5, 11.0])
    assert model.inertia_ == pytest.approx(2.5)
    assert model.labels_[0] == model.labels_[1] != model.labels_[2] == model.labels_[3]


def test_recovers_well_separated_clusters() -> None:
    points, truth = blobs(seed=0)

    model = KMeans(n_clusters=3, random_state=0).fit(points)

    assert adjusted_rand_score(truth, model.labels_) == pytest.approx(1.0)


def test_inertia_matches_its_definition() -> None:
    points, _ = blobs(seed=1)
    model = KMeans(n_clusters=3, random_state=0).fit(points)

    assigned = model.cluster_centers_[model.labels_]
    assert model.inertia_ == pytest.approx(np.sum((points - assigned) ** 2))


# ---------------------------------------------------------------------------
# Core computations and comparison with scikit-learn
# ---------------------------------------------------------------------------


def test_centers_are_means_of_their_clusters() -> None:
    points, _ = blobs(seed=2)
    model = KMeans(n_clusters=3, random_state=0).fit(points)

    for j in range(3):
        np.testing.assert_allclose(
            model.cluster_centers_[j], points[model.labels_ == j].mean(axis=0)
        )


def test_matches_sklearn_from_the_same_starting_centers() -> None:
    # With identical starting centers, Lloyd's algorithm is deterministic,
    # so both implementations must reach the same solution.
    points, _ = blobs(seed=3)
    start = points[[0, 40, 80]] + 1.0

    ours = KMeans(n_clusters=3, init=start, tolerance=0).fit(points)
    theirs = SkKMeans(n_clusters=3, init=start, n_init=1, tol=0).fit(points)

    np.testing.assert_allclose(ours.cluster_centers_, theirs.cluster_centers_)
    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    assert ours.inertia_ == pytest.approx(theirs.inertia_)


def test_more_clusters_never_increase_best_inertia() -> None:
    points, _ = blobs(seed=4)
    inertias = [
        KMeans(n_clusters=k, n_init=10, random_state=0).fit(points).inertia_
        for k in range(1, 6)
    ]

    assert all(
        later <= earlier for earlier, later in zip(inertias, inertias[1:], strict=False)
    )


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_output_shapes_and_predict_agrees_with_labels() -> None:
    points, _ = blobs(seed=5)
    model = KMeans(n_clusters=3, random_state=0).fit(points)

    assert model.cluster_centers_.shape == (3, 2)
    assert model.labels_.shape == (points.shape[0],)
    np.testing.assert_array_equal(model.predict(points), model.labels_)


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_same_seed_gives_same_result(init: str) -> None:
    points, _ = blobs(seed=6)

    first = KMeans(n_clusters=3, init=init, random_state=42).fit(points)
    second = KMeans(n_clusters=3, init=init, random_state=42).fit(points)

    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        KMeans().predict(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_clusters": 0}, "positive integer"),
        ({"n_clusters": 5}, "cannot exceed"),
        ({"n_clusters": 2, "init": "bogus"}, "init must be one of"),
        ({"n_clusters": 2, "init": np.zeros((3, 1))}, "init array must have shape"),
        ({"n_clusters": 2, "n_init": 0}, "n_init must be positive"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    points = np.array([[0.0], [1.0], [10.0], [12.0]])
    with pytest.raises(ValueError, match=message):
        KMeans(**parameters).fit(points)


def test_predict_rejects_wrong_column_count() -> None:
    points, _ = blobs(seed=7)
    model = KMeans(n_clusters=3, random_state=0).fit(points)

    with pytest.raises(ValueError, match="fitted with 2"):
        model.predict(np.zeros((2, 3)))