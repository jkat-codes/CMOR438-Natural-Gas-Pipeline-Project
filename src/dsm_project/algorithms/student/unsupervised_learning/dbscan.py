"""Density-based spatial clustering of applications with noise (DBSCAN)."""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import check_features

NOISE = -1


class DBSCAN(ClusterMixin, BaseEstimator):
    r"""Find clusters as dense regions separated by sparse ones; label the rest noise.

    The :math:`\varepsilon`-neighborhood of a point :math:`x` is
    :math:`N_\varepsilon(x) = \{x_j : \lVert x - x_j \rVert_2 \le \varepsilon\}`,
    which includes :math:`x` itself. Points are classified as:

    - **core** if :math:`|N_\varepsilon(x)| \ge` ``min_samples``;
    - **border** if not core but within :math:`\varepsilon` of a core point;
    - **noise** otherwise.

    A cluster is a maximal set of core points that can reach one another
    through chains of core points, each within :math:`\varepsilon` of the
    next, together with the border points attached to them. Unlike k-means,
    DBSCAN needs no number of clusters, finds clusters of any shape, and
    leaves outliers unassigned.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius :math:`\varepsilon`; must be positive.
    min_samples : int, default=5
        Minimum neighborhood size, counting the point itself, for a core point.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each point, numbered from 0 in order of discovery;
        noise points are labeled ``-1``.
    core_sample_indices_ : ndarray of shape (n_core,)
        Indices of the core points.
    components_ : ndarray of shape (n_core, n_features)
        The core points themselves.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Clusters are grown by breadth-first search from core points, visited in
    index order. A border point within reach of two clusters joins the one
    discovered first. The algorithm involves no randomness, so results are
    reproducible. All pairwise distances are computed at once, which takes
    :math:`O(n^2)` memory; that is fine for a few thousand points. Because
    ``eps`` is a single radius, features should be on comparable scales.
    """

    def __init__(self, *, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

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
        DBSCAN
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the data fail validation.
        """

        self._validate_parameters()
        points = check_features(X)
        n_samples = points.shape[0]

        squared = (
            np.sum(points**2, axis=1)[:, None]
            - 2 * points @ points.T
            + np.sum(points**2, axis=1)[None, :]
        )
        distances = np.sqrt(np.clip(squared, 0.0, None))
        neighborhoods = [np.flatnonzero(row <= self.eps) for row in distances]
        is_core = np.array([len(n) >= self.min_samples for n in neighborhoods])

        labels = np.full(n_samples, NOISE, dtype=np.intp)
        cluster = 0
        for start in range(n_samples):
            if not is_core[start] or labels[start] != NOISE:
                continue
            # Grow a new cluster outward from this unvisited core point.
            labels[start] = cluster
            queue = deque([start])
            while queue:
                point = queue.popleft()
                if not is_core[point]:
                    continue  # border points join but do not extend the cluster
                for neighbor in neighborhoods[point]:
                    if labels[neighbor] == NOISE:
                        labels[neighbor] = cluster
                        queue.append(neighbor)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = points[is_core]
        self.n_features_in_ = points.shape[1]
        return self

    def _validate_parameters(self) -> None:
        if not self.eps > 0:
            raise ValueError(f"eps must be positive; got {self.eps}")
        if not isinstance(self.min_samples, (int, np.integer)) or self.min_samples < 1:
            raise ValueError(
                f"min_samples must be a positive integer; got {self.min_samples!r}"
            )

    def fit_predict(self, X: ArrayLike, y: object = None) -> NDArray[np.intp]:
        """Cluster the data and return the labels (``-1`` for noise)."""

        return self.fit(X).labels_