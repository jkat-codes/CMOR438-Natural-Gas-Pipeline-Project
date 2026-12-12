"""Principal component analysis via the singular value decomposition."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student._validation import check_features, check_is_fitted


class PCA(TransformerMixin, BaseEstimator):
    r"""Project data onto the directions of greatest variance.

    PCA finds orthonormal directions :math:`v_1, \dots, v_q` such that
    :math:`v_1` maximizes the variance of the projected data
    :math:`\operatorname{Var}(X v)`, and each later :math:`v_j` maximizes it
    subject to being orthogonal to the earlier ones. These are the leading
    eigenvectors of the sample covariance matrix

    .. math::

        C = \frac{1}{n-1} X_c^\top X_c, \qquad X_c = X - \bar{x},

    and the variance along :math:`v_j` is the eigenvalue :math:`\lambda_j`.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of components :math:`q` to keep, between 1 and
        ``min(n_samples, n_features)``. ``None`` keeps all of them.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal directions :math:`v_j`, one per row, sorted by variance.
    explained_variance_ : ndarray of shape (n_components,)
        Variance along each component (the eigenvalues :math:`\lambda_j`).
    explained_variance_ratio_ : ndarray of shape (n_components,)
        Each component's share of the total variance.
    singular_values_ : ndarray of shape (n_components,)
        Singular values :math:`s_j` of :math:`X_c`.
    mean_ : ndarray of shape (n_features,)
        Per-feature training mean :math:`\bar{x}`, subtracted before projecting.
    n_components_ : int
        Number of components kept.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Rather than forming :math:`C`, the centered data are factored directly:
    :math:`X_c = U S V^\top`. The rows of :math:`V^\top` are the eigenvectors
    of :math:`C`, and :math:`\lambda_j = s_j^2 / (n - 1)`. This is numerically
    more accurate than an eigendecomposition of :math:`C`.

    An eigenvector is only defined up to sign, so each component is flipped
    to make its largest-magnitude entry positive. This makes results
    reproducible and matches scikit-learn's convention.

    PCA is sensitive to feature scale; standardize features first when their
    units differ.
    """

    def __init__(self, *, n_components: int | None = None) -> None:
        self.n_components = n_components

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Learn the principal components of the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored
            Present for API compatibility.

        Returns
        -------
        PCA
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``n_components`` is invalid or the data fail validation.
        """

        features = check_features(X)
        n_samples, n_features = features.shape
        if n_samples < 2:
            raise ValueError("PCA needs at least two samples to estimate variance")
        n_components = self._resolve_n_components(n_samples, n_features)

        self.mean_ = features.mean(axis=0)
        centered = features - self.mean_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)

        # Fix each direction's sign: largest-magnitude entry positive.
        largest = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), largest])
        vt *= signs[:, None]

        variance = singular_values**2 / (n_samples - 1)
        self.components_ = vt[:n_components]
        self.singular_values_ = singular_values[:n_components]
        self.explained_variance_ = variance[:n_components]
        self.explained_variance_ratio_ = variance[:n_components] / variance.sum()
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        r"""Project observations onto the principal components.

        Returns :math:`(X - \bar{x}) V_q^\top`, of shape (n_samples, n_components).

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the data fail validation or have the wrong number of columns.
        """

        check_is_fitted(self, "components_")
        features = check_features(X, self.n_features_in_)
        return (features - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        r"""Map component scores back to the original feature space.

        Returns :math:`Z V_q + \bar{x}`. With fewer components than features
        this is the closest reconstruction possible from :math:`q` directions.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If ``Z`` does not have ``n_components_`` columns.
        """

        check_is_fitted(self, "components_")
        scores = check_features(Z, self.n_components_)
        return scores @ self.components_ + self.mean_

    def _resolve_n_components(self, n_samples: int, n_features: int) -> int:
        limit = min(n_samples, n_features)
        if self.n_components is None:
            return limit
        if (
            not isinstance(self.n_components, (int, np.integer))
            or not 1 <= self.n_components <= limit
        ):
            raise ValueError(
                f"n_components must be an integer between 1 and {limit}; "
                f"got {self.n_components!r}"
            )
        return int(self.n_components)