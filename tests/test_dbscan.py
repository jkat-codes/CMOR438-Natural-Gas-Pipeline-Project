"""Tests for the student DBSCAN clustering."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SkDBSCAN

from dsm_project.algorithms.student.unsupervised_learning.dbscan import DBSCAN

# Two tight groups on a line and one isolated point.
LINE = np.array([[0.0], [0.5], [1.0], [10.0], [10.5], [11.0], [50.0]])


def blobs_with_noise(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    clusters = [c + rng.normal(scale=0.4, size=(40, 2)) for c in centers]
    scattered = rng.uniform(-3, 9, size=(15, 2))
    return np.vstack([*clusters, scattered])


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_two_groups_and_an_outlier_by_hand() -> None:
    # eps = 0.6: each group's middle point has 3 neighbors (itself included),
    # the ends have 2. With min_samples = 2 every grouped point is core;
    # 50.0 has only itself, so it is noise.
    model = DBSCAN(eps=0.6, min_samples=2).fit(LINE)

    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3, 4, 5])


def test_border_points_join_but_are_not_core() -> None:
    # With min_samples = 3 only the middle points (0.5, 10.5) are core;
    # the ends are border points that still join their clusters.
    model = DBSCAN(eps=0.6, min_samples=3).fit(LINE)

    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [1, 4])


def test_min_samples_counts_the_point_itself() -> None:
    # Two points 0.5 apart: each neighborhood has exactly 2 points.
    pair = np.array([[0.0], [0.5]])

    assert list(DBSCAN(eps=0.6, min_samples=2).fit_predict(pair)) == [0, 0]
    assert list(DBSCAN(eps=0.6, min_samples=3).fit_predict(pair)) == [-1, -1]


def test_tiny_radius_makes_everything_noise() -> None:
    labels = DBSCAN(eps=0.01, min_samples=2).fit_predict(LINE)

    assert np.all(labels == -1)


# ---------------------------------------------------------------------------
# Comparison with scikit-learn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("eps", "min_samples"), [(0.5, 5), (0.8, 4), (1.2, 10)])
def test_matches_sklearn(eps: float, min_samples: int) -> None:
    points = blobs_with_noise(seed=0)

    ours = DBSCAN(eps=eps, min_samples=min_samples).fit(points)
    theirs = SkDBSCAN(eps=eps, min_samples=min_samples).fit(points)

    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, theirs.core_sample_indices_
    )


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_output_shapes_and_label_range() -> None:
    points = blobs_with_noise(seed=1)
    model = DBSCAN(eps=0.8, min_samples=4).fit(points)

    assert model.labels_.shape == (points.shape[0],)
    assert model.components_.shape == (model.core_sample_indices_.size, 2)
    assert model.labels_.min() >= -1
    # Cluster numbers are consecutive from 0.
    clusters = np.unique(model.labels_[model.labels_ >= 0])
    np.testing.assert_array_equal(clusters, np.arange(clusters.size))


def test_fit_is_deterministic() -> None:
    points = blobs_with_noise(seed=2)

    first = DBSCAN(eps=0.8, min_samples=4).fit_predict(points)
    second = DBSCAN(eps=0.8, min_samples=4).fit_predict(points)

    np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"eps": 0.0}, "eps must be positive"),
        ({"eps": -1.0}, "eps must be positive"),
        ({"min_samples": 0}, "positive integer"),
        ({"min_samples": 2.5}, "positive integer"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DBSCAN(**parameters).fit(LINE)


def test_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match="infs or NaNs"):
        DBSCAN().fit(np.array([[0.0], [np.nan]]))