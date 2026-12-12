"""Least-squares linear regression with an optional ridge penalty."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_targets,
)

SOLVERS = ("normal", "gradient_descent")


class LinearRegression(RegressorMixin, BaseEstimator):
    r"""Least-squares linear regression with an optional ridge penalty.

    The model predicts :math:`\hat{y} = Xw + b` and chooses :math:`w` and
    :math:`b` to minimize

    .. math::

        \lVert y - Xw - b\mathbf{1} \rVert_2^2 + \alpha \lVert w \rVert_2^2

    The intercept :math:`b` is not penalized. With ``alpha = 0`` this is
    ordinary least squares. A positive ``alpha`` shrinks the coefficients,
    which keeps the problem well posed when columns are collinear, as one-hot
    encoded categories are.

    Parameters
    ----------
    alpha : float, default=0.0
        Nonnegative ridge penalty.
    solver : {"normal", "gradient_descent"}, default="normal"
        ``"normal"`` solves the normal equations exactly. ``"gradient_descent"``
        minimizes the same objective divided by :math:`2n`, which has the same
        minimizer, by batch gradient descent.
    learning_rate : float, default=0.01
        Positive step size for gradient descent. Ignored by ``"normal"``.
    max_iterations : int, default=10000
        Positive cap on gradient-descent steps. Ignored by ``"normal"``.
    tolerance : float, default=1e-8
        Gradient descent stops once the gradient norm is at most this value.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted weights :math:`w`.
    intercept_ : float
        Fitted intercept :math:`b`.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.
    loss_history_ : ndarray of shape (n_steps,)
        Objective :math:`\tfrac{1}{2n}(\lVert r \rVert^2 + \alpha\lVert w \rVert^2)`
        at each gradient-descent step, where :math:`r = Xw + b - y`. Empty for
        the normal solver.

    Notes
    -----
    **Normal solver.** Centering removes the intercept from the problem:
    with :math:`X_c = X - \bar{x}` and :math:`y_c = y - \bar{y}`, the weights
    solve :math:`(X_c^\top X_c + \alpha I)\,w = X_c^\top y_c`, and then
    :math:`b = \bar{y} - \bar{x}^\top w`. For ``alpha = 0`` the system is
    solved by least squares (``numpy.linalg.lstsq``), which returns the
    minimum-norm solution when columns are collinear instead of failing.

    **Gradient descent.** The gradients are
    :math:`\nabla_w = \tfrac{1}{n}(X^\top r + \alpha w)` and
    :math:`\nabla_b = \tfrac{1}{n}\sum_i r_i`. Features on very different
    scales make convergence slow, so standardize them first.

    Both solvers start from fixed values and involve no randomness, so
    repeated fits give identical results.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.0,
        solver: str = "normal",
        learning_rate: float = 0.01,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
    ) -> None:
        # Only store parameters; they are validated in fit (sklearn convention).
        self.alpha = alpha
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        LinearRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        self._validate_parameters()
        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)

        if self.solver == "normal":
            coef, intercept = self._fit_normal(features, targets)
            history: list[float] = []
        else:
            coef, intercept, history = self._fit_gradient_descent(features, targets)

        self.coef_ = coef
        self.intercept_ = intercept
        self.loss_history_ = np.asarray(history, dtype=float)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict targets for new observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features with the same columns as in ``fit``.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values :math:`Xw + b`.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation or have the wrong number of columns.
        """

        check_is_fitted(self, "coef_")
        features = check_features(X, self.n_features_in_)
        return features @ self.coef_ + self.intercept_

    def _validate_parameters(self) -> None:
        if self.alpha < 0:
            raise ValueError(f"alpha must be nonnegative; got {self.alpha}")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}; got {self.solver!r}")
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive; got {self.learning_rate}"
            )
        if self.max_iterations <= 0:
            raise ValueError(
                f"max_iterations must be positive; got {self.max_iterations}"
            )
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be nonnegative; got {self.tolerance}")

    def _fit_normal(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        # Center so the intercept drops out and is never penalized.
        x_mean = features.mean(axis=0)
        y_mean = targets.mean()
        centered_x = features - x_mean
        centered_y = targets - y_mean

        if self.alpha == 0:
            # lstsq handles collinear columns; inverting X^T X would fail there.
            coef, *_ = np.linalg.lstsq(centered_x, centered_y, rcond=None)
        else:
            gram = centered_x.T @ centered_x + self.alpha * np.eye(features.shape[1])
            coef = np.linalg.solve(gram, centered_x.T @ centered_y)

        intercept = float(y_mean - x_mean @ coef)
        return coef, intercept

    def _fit_gradient_descent(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, list[float]]:
        n_samples, n_features = features.shape
        coef = np.zeros(n_features)
        intercept = 0.0
        history: list[float] = []

        for _ in range(self.max_iterations):
            residual = features @ coef + intercept - targets
            loss = (residual @ residual + self.alpha * coef @ coef) / (2 * n_samples)
            history.append(float(loss))

            grad_coef = (features.T @ residual + self.alpha * coef) / n_samples
            grad_intercept = float(residual.mean())
            # Stop once the full gradient is effectively zero.
            if np.sqrt(grad_coef @ grad_coef + grad_intercept**2) <= self.tolerance:
                break

            coef -= self.learning_rate * grad_coef
            intercept -= self.learning_rate * grad_intercept

        return coef, intercept, history
