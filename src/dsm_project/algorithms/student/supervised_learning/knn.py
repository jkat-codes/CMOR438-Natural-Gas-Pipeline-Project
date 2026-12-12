"""k-nearest neighbors for classification and regression (brute force)."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_targets,
)

WEIGHTS = ("uniform", "distance")
METRICS = ("euclidean", "manhattan")


def pairwise_distances(
    queries: NDArray[np.float64], references: NDArray[np.float64], metric: str
) -> NDArray[np.float64]:
    r"""Distance from every query row to every reference row.

    Parameters
    ----------
    queries : ndarray of shape (n_queries, n_features)
    references : ndarray of shape (n_references, n_features)
    metric : {"euclidean", "manhattan"}
        Euclidean: :math:`\lVert a - b \rVert_2`. Manhattan:
        :math:`\sum_j \lvert a_j - b_j \rvert`.

    Returns
    -------
    numpy.ndarray of shape (n_queries, n_references)
    """

    if metric == "euclidean":
        # ||a - b||^2 = ||a||^2 - 2 a.b + ||b||^2, computed without a 3-D array;
        # clip tiny negatives caused by rounding before the square root.
        squared = (
            np.sum(queries**2, axis=1)[:, None]
            - 2 * queries @ references.T
            + np.sum(references**2, axis=1)[None, :]
        )
        return np.sqrt(np.clip(squared, 0.0, None))
    return np.abs(queries[:, None, :] - references[None, :, :]).sum(axis=2)


class _KNeighborsBase(BaseEstimator):
    """Shared storage, validation, and neighbor search for the two estimators."""

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def _validate_parameters(self, n_samples: int) -> None:
        if not isinstance(self.n_neighbors, (int, np.integer)) or self.n_neighbors < 1:
            raise ValueError(
                f"n_neighbors must be a positive integer; got {self.n_neighbors!r}"
            )
        if self.n_neighbors > n_samples:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) cannot exceed the number of "
                f"training samples ({n_samples})"
            )
        if self.weights not in WEIGHTS:
            raise ValueError(f"weights must be one of {WEIGHTS}; got {self.weights!r}")
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}; got {self.metric!r}")

    def _store(self, features: NDArray[np.float64]) -> None:
        self._validate_parameters(features.shape[0])
        self.train_features_ = features
        self.n_features_in_ = features.shape[1]

    def _neighbors(self, X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Distances to and indices of each query's k nearest training rows."""

        check_is_fitted(self, "train_features_")
        queries = check_features(X, self.n_features_in_)
        distances = pairwise_distances(queries, self.train_features_, self.metric)
        # A stable sort breaks distance ties by training order, so results are
        # deterministic.
        order = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
        return np.take_along_axis(distances, order, axis=1), order

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        """Uniform weights, or inverse-distance weights with exact matches dominant."""

        if self.weights == "uniform":
            return np.ones_like(distances)
        with np.errstate(divide="ignore"):
            inverse = 1.0 / distances
        # If a query coincides with training rows, only those rows vote.
        exact = distances == 0
        has_exact = exact.any(axis=1)
        inverse[has_exact] = exact[has_exact].astype(float)
        return inverse


class KNNClassifier(ClassifierMixin, _KNeighborsBase):
    r"""Classify each observation by a vote among its k nearest training rows.

    For a query :math:`x`, let :math:`N_k(x)` be the :math:`k` training rows
    closest to it. The estimated probability of class :math:`c` is

    .. math::

        \hat{p}(c \mid x) = \frac{\sum_{i \in N_k(x)} w_i\, \mathbb{1}[y_i = c]}
                                 {\sum_{i \in N_k(x)} w_i}

    with :math:`w_i = 1` (``weights="uniform"``) or :math:`w_i = 1/d(x, x_i)`
    (``weights="distance"``). The prediction is the most probable class.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; at most the number of training rows.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbors' votes are weighted. With ``"distance"``, a query that
        exactly matches training rows takes only their labels into account.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance between rows.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    train_features_ : ndarray of shape (n_samples, n_features)
        Stored training features; kNN "fits" by memorizing them.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Distances depend on every feature's scale, so standardize features first.
    Prediction compares each query with every training row: :math:`O(nd)` time
    per query. Ties in distance are broken by training-row order and ties in the
    vote by class order, so results are deterministic.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        KNNClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        labels = check_targets(y, features.shape[0])
        self._store(features)
        self.classes_, self._train_codes = np.unique(labels, return_inverse=True)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return weighted vote shares, one row per observation summing to 1.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features with the same columns as in ``fit``.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Column k is the estimated probability of ``classes_[k]``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        distances, indices = self._neighbors(X)
        weights = self._neighbor_weights(distances)
        neighbor_codes = self._train_codes[indices]
        votes = np.zeros((indices.shape[0], self.classes_.size))
        for k in range(self.classes_.size):
            votes[:, k] = np.sum(weights * (neighbor_codes == k), axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class with the largest weighted vote for each observation."""

        probabilities = self.predict_proba(X)  # checks fitted state first
        return self.classes_[np.argmax(probabilities, axis=1)]


class KNNRegressor(RegressorMixin, _KNeighborsBase):
    r"""Predict the (weighted) mean target of the k nearest training rows.

    .. math::

        \hat{y}(x) = \frac{\sum_{i \in N_k(x)} w_i\, y_i}{\sum_{i \in N_k(x)} w_i}

    with :math:`w_i` as in :class:`KNNClassifier`.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; at most the number of training rows.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbors' targets are weighted.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance between rows.

    Attributes
    ----------
    train_features_ : ndarray of shape (n_samples, n_features)
        Stored training features.
    train_targets_ : ndarray of shape (n_samples,)
        Stored training targets.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Predictions always lie within the range of the training targets, so kNN
    cannot extrapolate. Standardize features first.
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        KNNRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)
        self._store(features)
        self.train_targets_ = targets
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted mean target of each observation's neighbors.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        distances, indices = self._neighbors(X)
        weights = self._neighbor_weights(distances)
        neighbor_targets = self.train_targets_[indices]
        return np.sum(weights * neighbor_targets, axis=1) / weights.sum(axis=1)
