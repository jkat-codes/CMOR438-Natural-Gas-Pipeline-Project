"""Multilayer perceptrons trained by backpropagation and mini-batch gradient descent."""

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

ACTIVATIONS = ("relu", "tanh")
Parameters = list[NDArray[np.float64]]


def _activate(z: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    return np.maximum(z, 0.0) if name == "relu" else np.tanh(z)


def _activation_derivative(z: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    return (z > 0).astype(float) if name == "relu" else 1.0 - np.tanh(z) ** 2


def _log_softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class _BaseMLP(BaseEstimator):
    r"""Shared network, backpropagation, and training loop.

    A network with hidden layers :math:`1, \dots, L-1` computes

    .. math::

        a^{(0)} = x, \qquad
        z^{(l)} = a^{(l-1)} W^{(l)} + b^{(l)}, \qquad
        a^{(l)} = \sigma\!\left(z^{(l)}\right),

    with an elementwise activation :math:`\sigma` (ReLU or tanh) on hidden
    layers and a task-specific output layer.
    """

    _output: str  # "softmax" or "identity"; set by the subclasses

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 0.01,
        batch_size: int = 32,
        max_epochs: int = 200,
        tolerance: float = 1e-6,
        n_iter_no_change: int = 10,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.tolerance = tolerance
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    # -- validation and initialization -----------------------------------

    def _validate_parameters(self) -> None:
        sizes = self.hidden_layer_sizes
        if (
            not isinstance(sizes, (tuple, list))
            or len(sizes) == 0
            or not all(isinstance(s, (int, np.integer)) and s > 0 for s in sizes)
        ):
            raise ValueError(
                "hidden_layer_sizes must be a non-empty tuple of positive integers; "
                f"got {sizes!r}"
            )
        if self.activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {ACTIVATIONS}; got {self.activation!r}"
            )
        if self.alpha < 0:
            raise ValueError(f"alpha must be nonnegative; got {self.alpha}")
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive; got {self.learning_rate}"
            )
        if not isinstance(self.batch_size, (int, np.integer)) or self.batch_size < 1:
            raise ValueError(
                f"batch_size must be a positive integer; got {self.batch_size!r}"
            )
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be positive; got {self.max_epochs}")
        if self.n_iter_no_change < 1:
            raise ValueError(
                f"n_iter_no_change must be positive; got {self.n_iter_no_change}"
            )

    def _initialize(
        self, n_inputs: int, n_outputs: int, rng: np.random.Generator
    ) -> tuple[Parameters, Parameters]:
        """He initialization for ReLU, Glorot-style for tanh; zero biases."""

        sizes = [n_inputs, *self.hidden_layer_sizes, n_outputs]
        gain = 2.0 if self.activation == "relu" else 1.0
        weights = [
            rng.normal(scale=np.sqrt(gain / fan_in), size=(fan_in, fan_out))
            for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        biases = [np.zeros(fan_out) for fan_out in sizes[1:]]
        return weights, biases

    # -- forward and backward passes --------------------------------------

    def _forward(
        self, weights: Parameters, biases: Parameters, features: NDArray[np.float64]
    ) -> tuple[Parameters, Parameters]:
        """Return the pre-activations z and activations a of every layer."""

        activations = [features]
        pre_activations: Parameters = []
        for layer, (w, b) in enumerate(zip(weights, biases, strict=True)):
            z = activations[-1] @ w + b
            pre_activations.append(z)
            is_output = layer == len(weights) - 1
            activations.append(z if is_output else _activate(z, self.activation))
        return pre_activations, activations

    def _loss_and_gradients(
        self,
        weights: Parameters,
        biases: Parameters,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
    ) -> tuple[float, Parameters, Parameters]:
        r"""Loss on a batch and its gradients by backpropagation.

        For the output layer the error signal is
        :math:`\delta^{(L)} = (\hat{Y} - Y)/n` for both softmax with
        cross-entropy and the identity with half squared error. Each earlier
        layer receives
        :math:`\delta^{(l)} = \left(\delta^{(l+1)} W^{(l+1)\top}\right) \odot
        \sigma'\!\left(z^{(l)}\right)`, and the gradients are
        :math:`\nabla W^{(l)} = a^{(l-1)\top}\delta^{(l)} + \alpha W^{(l)}` and
        :math:`\nabla b^{(l)} = \mathbf{1}^\top \delta^{(l)}`.
        """

        n_samples = features.shape[0]
        pre_activations, activations = self._forward(weights, biases, features)
        scores = activations[-1]
        penalty = 0.5 * self.alpha * sum(np.sum(w**2) for w in weights)

        if self._output == "softmax":
            log_probs = _log_softmax(scores)
            loss = -np.sum(targets * log_probs) / n_samples + penalty
            delta = (np.exp(log_probs) - targets) / n_samples
        else:
            residual = scores - targets
            loss = 0.5 * np.sum(residual**2) / n_samples + penalty
            delta = residual / n_samples

        weight_grads: Parameters = [np.empty(0)] * len(weights)
        bias_grads: Parameters = [np.empty(0)] * len(weights)
        for layer in range(len(weights) - 1, -1, -1):
            weight_grads[layer] = (
                activations[layer].T @ delta + self.alpha * weights[layer]
            )
            bias_grads[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ weights[layer].T) * _activation_derivative(
                    pre_activations[layer - 1], self.activation
                )
        return float(loss), weight_grads, bias_grads

    # -- training ---------------------------------------------------------

    def _train(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> None:
        self._validate_parameters()
        rng = np.random.default_rng(self.random_state)
        n_samples = features.shape[0]
        batch_size = min(self.batch_size, n_samples)
        weights, biases = self._initialize(features.shape[1], targets.shape[1], rng)

        history: list[float] = []
        best = np.inf
        stalled = 0
        for _ in range(self.max_epochs):
            order = rng.permutation(n_samples)  # reshuffle every epoch
            for start in range(0, n_samples, batch_size):
                rows = order[start : start + batch_size]
                _, weight_grads, bias_grads = self._loss_and_gradients(
                    weights, biases, features[rows], targets[rows]
                )
                for layer in range(len(weights)):
                    weights[layer] -= self.learning_rate * weight_grads[layer]
                    biases[layer] -= self.learning_rate * bias_grads[layer]

            loss = self._loss_and_gradients(weights, biases, features, targets)[0]
            history.append(loss)
            # Stop once the loss has not improved by `tolerance` for a while.
            if loss < best - self.tolerance:
                best = loss
                stalled = 0
            else:
                stalled += 1
                if stalled >= self.n_iter_no_change:
                    break

        self.coefs_ = weights
        self.intercepts_ = biases
        self.loss_history_ = np.asarray(history)
        self.n_iter_ = len(history)  # epochs actually run
        self.n_features_in_ = features.shape[1]

    def _output_scores(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "coefs_")
        features = check_features(X, self.n_features_in_)
        return self._forward(self.coefs_, self.intercepts_, features)[1][-1]


_MLP_PARAMETERS = r"""
    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Number of units in each hidden layer.
    activation : {"relu", "tanh"}, default="relu"
        Hidden-layer activation: :math:`\max(0, z)` or :math:`\tanh z`.
    alpha : float, default=1e-4
        L2 penalty :math:`\tfrac{\alpha}{2}\sum_l \lVert W^{(l)} \rVert_F^2` on
        the weights (biases are not penalized).
    learning_rate : float, default=0.01
        Step size of mini-batch gradient descent.
    batch_size : int, default=32
        Rows per gradient step; capped at the number of training rows.
    max_epochs : int, default=200
        Maximum number of passes over the training data.
    tolerance : float, default=1e-6
        Minimum decrease of the training loss that counts as an improvement.
    n_iter_no_change : int, default=10
        Training stops after this many epochs without improvement.
    random_state : int or None, default=None
        Seed for the initial weights and the order of mini-batches. Fix it to
        make training reproducible.
"""

_MLP_ATTRIBUTES = r"""
    coefs_ : list of ndarray
        Weight matrix :math:`W^{(l)}` of each layer, shape (fan_in, fan_out).
    intercepts_ : list of ndarray
        Bias vector :math:`b^{(l)}` of each layer.
    loss_history_ : ndarray of shape (n_iter_,)
        Training loss (including the penalty) after each epoch.
    n_iter_ : int
        Number of epochs run.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Weights start from :math:`\mathcal{N}(0, 2/\text{fan\_in})` for ReLU (He
    initialization) or :math:`\mathcal{N}(0, 1/\text{fan\_in})` for tanh,
    biases from zero. The loss is not convex, so different seeds can reach
    different solutions. Standardize the features first.
"""


class MLPClassifier(ClassifierMixin, _BaseMLP):
    __doc__ = (
        r"""Feed-forward neural network classifier with a softmax output layer.

    The output layer gives class probabilities
    :math:`\hat{p} = \operatorname{softmax}(z^{(L)})`, and training minimizes
    the mean cross-entropy plus an L2 penalty,

    .. math::

        J = -\frac{1}{n}\sum_i \sum_k Y_{ik} \log \hat{p}_{ik}
            + \frac{\alpha}{2}\sum_l \lVert W^{(l)} \rVert_F^2 ,

    by mini-batch gradient descent with gradients from backpropagation. With
    no hidden layers this would be softmax logistic regression; the hidden
    layers let the model learn nonlinear decision boundaries.
"""
        + _MLP_PARAMETERS
        + r"""
    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
"""
        + _MLP_ATTRIBUTES
    )

    _output = "softmax"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels, with at least two distinct classes.

        Returns
        -------
        MLPClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, the inputs fail validation, or ``y`` has
            fewer than two classes.
        """

        features = check_features(X)
        labels = check_targets(y, features.shape[0])
        classes, codes = np.unique(labels, return_inverse=True)
        if classes.size < 2:
            raise ValueError("y must contain at least two classes")
        self._train(features, np.eye(classes.size)[codes])
        self.classes_ = classes
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return softmax class probabilities, one row per observation.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return np.exp(_log_softmax(self._output_scores(X)))

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class for each observation."""

        probabilities = self.predict_proba(X)  # checks fitted state first
        return self.classes_[np.argmax(probabilities, axis=1)]


class MLPRegressor(RegressorMixin, _BaseMLP):
    __doc__ = (
        r"""Feed-forward neural network regressor with a linear output unit.

    The output is :math:`\hat{y} = z^{(L)}` (no activation), and training
    minimizes half the mean squared error plus an L2 penalty,

    .. math::

        J = \frac{1}{2n}\sum_i (\hat{y}_i - y_i)^2
            + \frac{\alpha}{2}\sum_l \lVert W^{(l)} \rVert_F^2 .

    Targets far from zero train more slowly; standardizing the target as well
    as the features helps.
"""
        + _MLP_PARAMETERS
        + r"""
    Attributes
    ----------
"""
        + _MLP_ATTRIBUTES
    )

    _output = "identity"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        MLPRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)
        self._train(features, targets[:, None])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the network's prediction for each observation.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return self._output_scores(X)[:, 0]