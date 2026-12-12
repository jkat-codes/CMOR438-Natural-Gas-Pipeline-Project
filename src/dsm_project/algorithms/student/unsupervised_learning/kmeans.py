"""k-means clustering with Lloyd's algorithm and k-means++ initialization."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import check_features, check_is_fitted

INITS = ("k-means++", "random")


def _squared_distances(
    points: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Squared Euclidean distance from every point to every center."""

    squared = (
        np.sum(points**2, axis=1)[:, None]
        - 2 * points @ centers.T
        + np.sum(centers**2, axis=1)[None, :]
    )
    return np.clip(squared, 0.0, None)


class KMeans(ClusterMixin, BaseEstimator):
    r"""Partition data into :math:`k` clusters that minimize within-cluster variance.

    k-means chooses centers :math:`\mu_1, \dots, \mu_k` and an assignment of
    each point to a cluster to minimize the inertia

    .. math::

        \sum_{i=1}^{n} \min_{j} \lVert x_i - \mu_j \rVert_2^2 .

    Lloyd's algorithm alternates two steps until the centers stop moving:

    1. **Assign** each point to its nearest center.
    2. **Update** each center to the mean of the points assigned to it.

    Neither step can increase the inertia, so the algorithm converges, but only
    to a local minimum that depends on the starting centers. It is therefore
    run ``n_init`` times from different starts, keeping the lowest inertia.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters :math:`k`; at most the number of samples.
    init : {"k-means++", "random"} or ndarray of shape (n_clusters, n_features)
        How starting centers are chosen. ``"k-means++"`` picks the first center
        uniformly at random and each later one with probability proportional
        to its squared distance from the nearest center already chosen, which
        spreads the starts out. ``"random"`` picks ``n_clusters`` distinct
        points uniformly. An array gives the starting centers explicitly (then
        only one run is made).
    n_init : int, default=10
        Number of runs from different starting centers.
    max_iterations : int, default=300
        Maximum assign/update rounds per run.
    tolerance : float, default=1e-4
        A run stops when no center moves farther than this distance.
    random_state : int or None, default=None
        Seed for the starting centers. Fix it to make results reproducible.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centers :math:`\mu_j` of the best run.
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each training point.
    inertia_ : float
        Inertia of the best run.
    n_iter_ : int
        Assign/update rounds taken by the best run.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    If a cluster loses all its points during a run, its center is moved to
    the point currently farthest from its own center, so every cluster stays
    non-empty. k-means assumes roughly spherical clusters of similar size and
    is sensitive to feature scale; standardize features first.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        init: str | ArrayLike = "k-means++",
        n_init: int = 10,
        max_iterations: int = 300,
        tolerance: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored
            Present for API compatibility.

        Returns
        -------
        KMeans
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the data fail validation.
        """

        points = check_features(X)
        explicit_init = self._validate_parameters(points)
        rng = np.random.default_rng(self.random_state)
        runs = 1 if explicit_init is not None else self.n_init

        best = None
        for _ in range(runs):
            if explicit_init is not None:
                start = explicit_init.copy()
            else:
                start = self._initial_centers(points, rng)
            result = self._lloyd(points, start)
            if best is None or result[2] < best[2]:
                best = result

        centers, labels, inertia, n_iter = best
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.n_iter_ = n_iter
        self.n_features_in_ = points.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Assign each observation to its nearest fitted center.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the data fail validation or have the wrong number of columns.
        """

        check_is_fitted(self, "cluster_centers_")
        points = check_features(X, self.n_features_in_)
        return np.argmin(_squared_distances(points, self.cluster_centers_), axis=1)

    def _validate_parameters(self, points: NDArray[np.float64]) -> NDArray | None:
        n_samples, n_features = points.shape
        if not isinstance(self.n_clusters, (int, np.integer)) or self.n_clusters < 1:
            raise ValueError(
                f"n_clusters must be a positive integer; got {self.n_clusters!r}"
            )
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed the number of "
                f"samples ({n_samples})"
            )
        if self.n_init < 1:
            raise ValueError(f"n_init must be positive; got {self.n_init}")
        if self.max_iterations < 1:
            raise ValueError(
                f"max_iterations must be positive; got {self.max_iterations}"
            )
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be nonnegative; got {self.tolerance}")

        if isinstance(self.init, str):
            if self.init not in INITS:
                raise ValueError(f"init must be one of {INITS} or an array")
            return None
        centers = check_features(self.init)
        if centers.shape != (self.n_clusters, n_features):
            raise ValueError(
                f"an init array must have shape ({self.n_clusters}, {n_features}); "
                f"got {centers.shape}"
            )
        return centers

    def _initial_centers(
        self, points: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        n_samples = points.shape[0]
        if self.init == "random":
            chosen = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return points[chosen].copy()

        # k-means++: each new center is drawn with probability proportional to
        # its squared distance from the nearest center chosen so far.
        centers = [points[rng.integers(n_samples)]]
        nearest = _squared_distances(points, np.array(centers))[:, 0]
        for _ in range(1, self.n_clusters):
            total = nearest.sum()
            if total == 0:  # every point coincides with a center already
                index = rng.integers(n_samples)
            else:
                index = rng.choice(n_samples, p=nearest / total)
            centers.append(points[index])
            new = _squared_distances(points, points[index][None, :])[:, 0]
            nearest = np.minimum(nearest, new)
        return np.array(centers)

    def _lloyd(
        self, points: NDArray[np.float64], centers: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], float, int]:
        """Run assign/update rounds from the given starting centers."""

        n_iter = 0
        for _ in range(self.max_iterations):
            n_iter += 1
            distances = _squared_distances(points, centers)
            labels = np.argmin(distances, axis=1)

            new_centers = centers.copy()
            for j in range(self.n_clusters):
                members = points[labels == j]
                if members.size:
                    new_centers[j] = members.mean(axis=0)
                else:
                    # Re-seed an empty cluster at the worst-fitting point.
                    own = distances[np.arange(points.shape[0]), labels]
                    new_centers[j] = points[np.argmax(own)]

            shift = np.sqrt(np.sum((new_centers - centers) ** 2, axis=1)).max()
            centers = new_centers
            if shift <= self.tolerance:
                break

        distances = _squared_distances(points, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(points.shape[0]), labels].sum())
        return centers, labels, inertia, n_iter