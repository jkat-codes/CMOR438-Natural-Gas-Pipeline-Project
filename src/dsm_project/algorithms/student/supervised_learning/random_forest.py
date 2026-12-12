"""Random forests: bagged decision trees with random feature subsets."""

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
from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


class _BaseRandomForest(BaseEstimator):
    """Shared bootstrap-and-grow loop for the two forests."""

    _tree_class: type

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

    def _grow_forest(
        self, features: NDArray[np.float64], matrix: NDArray[np.float64]
    ) -> None:
        if not isinstance(self.n_estimators, (int, np.integer)) or (
            self.n_estimators < 1
        ):
            raise ValueError(
                f"n_estimators must be a positive integer; got {self.n_estimators!r}"
            )
        n_samples = features.shape[0]
        rng = np.random.default_rng(self.random_state)
        # One independent seed per tree, drawn from the forest's seed.
        seeds = rng.integers(0, 2**31 - 1, size=self.n_estimators)

        trees = []
        for seed in seeds:
            tree_rng = np.random.default_rng(seed)
            if self.bootstrap:
                rows = tree_rng.integers(0, n_samples, size=n_samples)
            else:
                rows = np.arange(n_samples)
            tree = self._tree_class(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(seed),
            )
            tree._grow(features[rows], matrix[rows])
            trees.append(tree)

        self.estimators_ = trees
        self.n_features_in_ = features.shape[1]
        importances = np.mean([t.feature_importances_ for t in trees], axis=0)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    def _average_leaf_values(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_")
        features = check_features(X, self.n_features_in_)
        return np.mean(
            [tree._leaf_values(features) for tree in self.estimators_], axis=0
        )


_FOREST_PARAMETERS = r"""
    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    max_depth, min_samples_split, min_samples_leaf
        Passed to every tree; see the decision tree classes.
    max_features : int, float, "sqrt", or None, default="sqrt"
        Features considered at each split of each tree. Considering only a
        random subset makes the trees less alike, which is what lets averaging
        reduce variance. ``None`` uses all features (plain bagging).
    bootstrap : bool, default=True
        Train each tree on a bootstrap sample (``n`` rows drawn with
        replacement). If False, every tree sees all rows.
    random_state : int or None, default=None
        Seed for the bootstrap samples and feature subsets. Fix it to make the
        forest reproducible.
"""


class RandomForestClassifier(ClassifierMixin, _BaseRandomForest):
    __doc__ = (
        r"""Random forest classifier: an average of decorrelated classification trees.

    Each of :math:`B` trees is grown on a bootstrap sample of the training rows,
    considering a random subset of features at every split. The forest's class
    probabilities are the average of the trees' leaf proportions,

    .. math::

        \hat{p}(c \mid x) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_b(c \mid x),

    and the prediction is the most probable class. Averaging many deep,
    low-bias trees whose errors are only weakly correlated reduces variance
    without adding much bias.
"""
        + _FOREST_PARAMETERS
        + r"""
    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels, shared by every tree.
    estimators_ : list of DecisionTreeClassifier
        The fitted trees.
    feature_importances_ : ndarray of shape (n_features,)
        Mean of the trees' impurity-based importances, normalized to sum to 1.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.
    """
    )

    _tree_class = DecisionTreeClassifier

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the forest on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        RandomForestClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        labels = check_targets(y, features.shape[0])
        self.classes_, codes = np.unique(labels, return_inverse=True)
        # Every tree is grown on the same one-hot columns, so a class missing
        # from one bootstrap sample still has its own (zero) column.
        self._grow_forest(features, np.eye(self.classes_.size)[codes])
        for tree in self.estimators_:
            tree.classes_ = self.classes_
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the trees' average class proportions for each row.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return self._average_leaf_values(X)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class with the highest average probability for each row."""

        probabilities = self.predict_proba(X)  # checks fitted state first
        return self.classes_[np.argmax(probabilities, axis=1)]


class RandomForestRegressor(RegressorMixin, _BaseRandomForest):
    __doc__ = (
        r"""Random forest regressor: an average of decorrelated regression trees.

    The prediction is the mean of :math:`B` regression trees, each grown on a
    bootstrap sample with a random feature subset at every split:

    .. math::

        \hat{y}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{y}_b(x).
"""
        + _FOREST_PARAMETERS
        + r"""
    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees.
    feature_importances_ : ndarray of shape (n_features,)
        Mean of the trees' importances, normalized to sum to 1.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Notes
    -----
    Like a single tree, the forest cannot predict outside the range of the
    training targets.
    """
    )

    _tree_class = DecisionTreeRegressor

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the forest on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        RandomForestRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)
        self._grow_forest(features, targets[:, None])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the trees' average prediction for each row.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return self._average_leaf_values(X)[:, 0]
