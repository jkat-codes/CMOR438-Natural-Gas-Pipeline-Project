from typing import Self, ArrayLike

import numpy as np
from numpy.typing import NDArray

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_targets,
)

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

class LinearRegression: 
    def __init__(self, *, alpha=0.0, solver="normal", learning_rate=0.01, max_iterations=10000, tolerance=1e-8) -> None: 
        allowed = ["normal", "gradient_descent"]
        if alpha < 0: 
            raise ValueError("alpha must be greater than or equal to 0")

        if solver not in allowed: 
            raise ValueError("solver must be 'normal' or 'gradient_descent'")

        if learning_rate <= 0: 
            raise ValueError("learning_rate must greater than 0") 

        if max_iterations <= 0: 
            raise ValueError("max_iterations must be greater than 0")

        self.alpha = alpha
        self.solver = solver 
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, X, y) -> Self: 
        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)

        if self.solver == "normal": 
            coef, intercept = self._fit_normal(features, targets)
            history: list[float] = []
        else: 
            coef, intercept, history = self._fit_gradient_descent(features, targets)

        self.coef_ = coef
        self.intercept_ = intercept
        self.loss_history = np.asarray(history, dtype=float)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X) -> NDArray: 
        check_is_fitted(self, "coef_")
        features = check_features(X, self.n_features_in_)
        return features @ self.coef_ + self.intercept_

    def _fit_normal(self, features, targets) -> tuple[NDArray[np.float64], float]: 
        xbar = features.mean(axis = 0)
        ybar = targets.mean()
        centered_x = features - xbar
        centered_y = targets - ybar

        if self.alpha == 0: 
            coef, *_ = np.linalg.lstsq(centered_x, centered_y, rcond=None)
        else: 
            gram = centered_x.T @ centered_x + self.alpha * np.eye(features.shape[1])
            coef = np.linalg.solve(gram, centered_x.T @ centered_y)

        intercept = float(ybar - xbar @ coef)
        return coef, intercept

    def _fit_gradient_descent(self, features, targets) -> tuple[NDArray[np.float64], float, list[float]]: 
        n_samples, n_features = features.shape
        coef = np.zeros(n_features)
        intercept = 0.0
        history: list[float] = []

        for _ in range(self.max_iterations): 
            resid = features @ coef + intercept - targets
            loss = (resid @ resid + self.alpha * coef @ coef) / (2 * n_samples)
            history.append(float(loss))

            grad_coef = (features.T @ resid + self.alpha * coef) / n_samples
            grad_intercept = float(resid.mean())

            if np.sqrt(grad_coef @ grad_coef + grad_intercept**2) <= self.tolerance: 
                break

            coef -= self.learning_rate * grad_coef
            intercept -= self.learning_rate * grad_intercept

        return coef, intercept, history


CLASS_WEIGHTS = (None, "balanced")


def _log_softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise log-softmax, shifted by each row's maximum to avoid overflow."""

    shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class LogisticRegression(ClassifierMixin, BaseEstimator):
    r"""Multinomial (softmax) logistic regression fitted by batch gradient descent.

    For :math:`K` classes the model gives class probabilities

    .. math::

        P = \operatorname{softmax}(XW + b), \qquad
        P_{ik} = \frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}}

    and chooses :math:`W` (shape d by K) and :math:`b` (length K) to minimize the
    weighted mean cross-entropy plus an L2 penalty on :math:`W`:

    .. math::

        J = -\frac{1}{n}\sum_i s_i \sum_k Y_{ik} \log P_{ik}
            + \frac{\alpha}{2}\lVert W \rVert_F^2

    where :math:`Y` is the one-hot encoding of the labels and :math:`s_i` is the
    weight of row :math:`i` (1 unless ``class_weight="balanced"``).

    Parameters
    ----------
    alpha : float, default=1e-4
        Nonnegative L2 penalty on the weights. The intercepts are not penalized.
    learning_rate : float, default=0.1
        Positive gradient-descent step size.
    max_iterations : int, default=5000
        Positive cap on gradient-descent steps.
    tolerance : float, default=1e-6
        Stop once the gradient norm is at most this value.
    class_weight : {None, "balanced"}, default=None
        ``"balanced"`` weights each row by :math:`n / (K n_k)`, where
        :math:`n_k` is the size of its class, so every class contributes
        equally to the loss. Useful when some classes are rare.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels; column k of the probabilities refers to ``classes_[k]``.
    coef_ : ndarray of shape (n_features, n_classes)
        Fitted weights :math:`W`.
    intercept_ : ndarray of shape (n_classes,)
        Fitted intercepts :math:`b`.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.
    loss_history_ : ndarray of shape (n_steps,)
        Objective :math:`J` at each step.

    Notes
    -----
    The gradients are :math:`\nabla_W = \frac{1}{n} X^\top S(P - Y) + \alpha W` and
    :math:`\nabla_b = \frac{1}{n}\mathbf{1}^\top S(P - Y)`, with :math:`S` the
    diagonal matrix of row weights. Fitting starts from :math:`W = 0, b = 0`
    and uses no randomness, so repeated fits are identical. Standardize the
    features first; gradient descent converges slowly on unscaled inputs.
    """

    def __init__(
        self,
        *,
        alpha: float = 1e-4,
        learning_rate: float = 0.1,
        max_iterations: int = 5_000,
        tolerance: float = 1e-6,
        class_weight: str | None = None,
    ) -> None:
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.class_weight = class_weight

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (numbers or strings), with at least two distinct classes.

        Returns
        -------
        LogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, the inputs fail validation, or ``y`` has
            fewer than two classes.
        """

        self._validate_parameters()
        features = check_features(X)
        labels = check_targets(y, features.shape[0])
        classes, encoded = np.unique(labels, return_inverse=True)
        if classes.size < 2:
            raise ValueError("y must contain at least two classes")

        n_features = features.shape[1]
        one_hot = np.eye(classes.size)[encoded]
        row_weights = self._row_weights(encoded, classes.size)

        coef = np.zeros((n_features, classes.size))
        intercept = np.zeros(classes.size)
        history: list[float] = []
        for _ in range(self.max_iterations):
            loss, grad_coef, grad_intercept = self._loss_and_gradient(
                coef, intercept, features, one_hot, row_weights
            )
            history.append(loss)
            gradient_norm = np.sqrt(np.sum(grad_coef**2) + np.sum(grad_intercept**2))
            if gradient_norm <= self.tolerance:
                break
            coef -= self.learning_rate * grad_coef
            intercept -= self.learning_rate * grad_intercept

        self.classes_ = classes
        self.coef_ = coef
        self.intercept_ = intercept
        self.n_features_in_ = n_features
        self.loss_history_ = np.asarray(history, dtype=float)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities, one row per observation summing to 1.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation or have the wrong number of columns.
        """

        check_is_fitted(self, "coef_")
        features = check_features(X, self.n_features_in_)
        return np.exp(_log_softmax(features @ self.coef_ + self.intercept_))

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class label for each observation."""

        probabilities = self.predict_proba(X)  # checks fitted state first
        return self.classes_[np.argmax(probabilities, axis=1)]

    def _validate_parameters(self) -> None:
        if self.alpha < 0:
            raise ValueError(f"alpha must be nonnegative; got {self.alpha}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive; got {self.learning_rate}")
        if self.max_iterations <= 0:
            raise ValueError(
                f"max_iterations must be positive; got {self.max_iterations}"
            )
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be nonnegative; got {self.tolerance}")
        if self.class_weight not in CLASS_WEIGHTS:
            raise ValueError(
                f"class_weight must be one of {CLASS_WEIGHTS}; got {self.class_weight!r}"
            )

    def _row_weights(self, encoded: NDArray, n_classes: int) -> NDArray[np.float64]:
        # Balanced weights n / (K * n_k) sum to n, so the loss stays on the same scale.
        if self.class_weight is None:
            return np.ones(encoded.size)
        counts = np.bincount(encoded, minlength=n_classes)
        return (encoded.size / (n_classes * counts))[encoded]

    def _loss_and_gradient(
        self,
        coef: NDArray[np.float64],
        intercept: NDArray[np.float64],
        features: NDArray[np.float64],
        one_hot: NDArray[np.float64],
        row_weights: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Objective J and its gradients; separate so tests can check the gradient."""

        n_samples = features.shape[0]
        log_probs = _log_softmax(features @ coef + intercept)
        cross_entropy = -np.sum(row_weights * np.sum(one_hot * log_probs, axis=1))
        loss = cross_entropy / n_samples + 0.5 * self.alpha * np.sum(coef**2)

        # d(loss)/d(scores) for softmax + cross-entropy is simply P - Y.
        weighted_error = (np.exp(log_probs) - one_hot) * row_weights[:, None]
        grad_coef = features.T @ weighted_error / n_samples + self.alpha * coef
        grad_intercept = weighted_error.mean(axis=0)
        return float(loss), grad_coef, grad_intercept