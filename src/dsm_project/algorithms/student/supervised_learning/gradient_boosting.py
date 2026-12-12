"""Gradient boosting with regression trees for squared-error regression."""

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
from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeRegressor,
)


class GradientBoostingRegressor(RegressorMixin, BaseEstimator):
    r"""Additive model of shallow regression trees fitted to successive residuals.

    Boosting builds the prediction in stages. It starts from the constant that
    minimizes squared error, :math:`F_0(x) = \bar{y}`, and at each stage
    :math:`m = 1, \dots, M`:

    1. computes the residuals :math:`r_i = y_i - F_{m-1}(x_i)`, which are the
       negative gradient of the loss :math:`\tfrac12 (y - F)^2` with respect to
       :math:`F`;
    2. fits a shallow regression tree :math:`h_m` to the residuals;
    3. updates :math:`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)`, where the learning
       rate :math:`\nu` shrinks each step.

    Each tree corrects what the current model still gets wrong, so boosting
    reduces bias, whereas a random forest's averaging reduces variance.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages :math:`M`.
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu \in (0, 1]`. Smaller values need more stages but
        usually generalize better.
    max_depth : int, default=3
        Depth of each tree. Shallow trees keep every stage a small correction.
    min_samples_leaf : int, default=1
        Minimum rows per leaf in each tree.
    subsample : float, default=1.0
        Fraction of rows, drawn without replacement, used to fit each tree.
        Values below 1 give stochastic gradient boosting.
    random_state : int or None, default=None
        Seed for row subsampling. Fix it to make results reproducible.

    Attributes
    ----------
    init_ : float
        The starting constant :math:`F_0 = \bar{y}`.
    estimators_ : list of DecisionTreeRegressor
        The fitted trees :math:`h_1, \dots, h_M`.
    train_loss_ : ndarray of shape (n_estimators,)
        Training mean squared error after each stage.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Training error keeps falling as stages are added, so the number of stages
    should be chosen on validation data. With ``subsample = 1`` the algorithm
    involves no randomness.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the boosted model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        GradientBoostingRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        self._validate_parameters()
        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)
        n_samples = features.shape[0]
        n_subsample = max(1, int(round(self.subsample * n_samples)))
        rng = np.random.default_rng(self.random_state)

        self.init_ = float(targets.mean())
        current = np.full(n_samples, self.init_)
        trees: list[DecisionTreeRegressor] = []
        losses: list[float] = []
        for _ in range(self.n_estimators):
            residuals = targets - current  # negative gradient of squared error
            if n_subsample < n_samples:
                rows = rng.choice(n_samples, size=n_subsample, replace=False)
            else:
                rows = np.arange(n_samples)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(features[rows], residuals[rows])
            current = current + self.learning_rate * tree.predict(features)
            trees.append(tree)
            losses.append(float(np.mean((targets - current) ** 2)))

        self.estimators_ = trees
        self.train_loss_ = np.asarray(losses)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        r"""Return :math:`F_M(x) = \bar{y} + \nu \sum_m h_m(x)` for each row.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        check_is_fitted(self, "estimators_")
        features = check_features(X, self.n_features_in_)
        prediction = np.full(features.shape[0], self.init_)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(features)
        return prediction

    def staged_predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return predictions after every stage, shape (n_estimators, n_samples).

        Useful for choosing the number of stages on validation data.
        """

        check_is_fitted(self, "estimators_")
        features = check_features(X, self.n_features_in_)
        steps = np.array([tree.predict(features) for tree in self.estimators_])
        return self.init_ + self.learning_rate * np.cumsum(steps, axis=0)

    def _validate_parameters(self) -> None:
        if not isinstance(self.n_estimators, (int, np.integer)) or (
            self.n_estimators < 1
        ):
            raise ValueError(
                f"n_estimators must be a positive integer; got {self.n_estimators!r}"
            )
        if not 0 < self.learning_rate <= 1:
            raise ValueError(
                f"learning_rate must be in (0, 1]; got {self.learning_rate}"
            )
        if not 0 < self.subsample <= 1:
            raise ValueError(f"subsample must be in (0, 1]; got {self.subsample}")
