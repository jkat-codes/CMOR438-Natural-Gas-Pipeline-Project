"""Classification and regression trees (CART)."""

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

LEAF = -1


class _BaseDecisionTree(BaseEstimator):
    r"""Shared CART growing and prediction.

    Both trees store, at every node, the mean of a target matrix :math:`Y`:
    for classification :math:`Y` is the one-hot encoding of the labels, so the
    mean is the vector of class proportions; for regression :math:`Y` is the
    target as a single column, so the mean is the average target. The two
    trees differ only in how a node's impurity is measured.
    """

    _criterion: str  # "gini" or "squared_error"; set by the subclasses

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    # -- validation -------------------------------------------------------

    def _validate_parameters(self, n_features: int) -> int:
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1
        ):
            raise ValueError(
                f"max_depth must be a positive integer or None; got {self.max_depth!r}"
            )
        if not isinstance(self.min_samples_split, (int, np.integer)) or (
            self.min_samples_split < 2
        ):
            raise ValueError(
                "min_samples_split must be an integer of at least 2; "
                f"got {self.min_samples_split!r}"
            )
        if not isinstance(self.min_samples_leaf, (int, np.integer)) or (
            self.min_samples_leaf < 1
        ):
            raise ValueError(
                "min_samples_leaf must be a positive integer; "
                f"got {self.min_samples_leaf!r}"
            )
        return self._resolve_max_features(n_features)

    def _resolve_max_features(self, n_features: int) -> int:
        value = self.max_features
        if value is None:
            return n_features
        if value == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            if 1 <= value <= n_features:
                return int(value)
        elif isinstance(value, float) and 0 < value <= 1:
            return max(1, int(value * n_features))
        raise ValueError(
            "max_features must be None, 'sqrt', an integer between 1 and "
            f"{n_features}, or a float in (0, 1]; got {value!r}"
        )

    # -- growing ----------------------------------------------------------

    def _grow(self, features: NDArray[np.float64], matrix: NDArray[np.float64]) -> None:
        """Grow the tree on ``features`` and the target matrix, then store it."""

        n_samples, n_features = features.shape
        self._n_split_features = self._validate_parameters(n_features)
        self._rng = np.random.default_rng(self.random_state)

        self._feature: list[int] = []
        self._threshold: list[float] = []
        self._left: list[int] = []
        self._right: list[int] = []
        self._value: list[NDArray[np.float64]] = []
        self._node_samples: list[int] = []
        self._importances = np.zeros(n_features)

        self._build_node(features, matrix, depth=0)

        self.tree_feature_ = np.array(self._feature, dtype=np.intp)
        self.tree_threshold_ = np.array(self._threshold, dtype=float)
        self.tree_left_ = np.array(self._left, dtype=np.intp)
        self.tree_right_ = np.array(self._right, dtype=np.intp)
        self.tree_value_ = np.array(self._value, dtype=float)
        self.tree_n_samples_ = np.array(self._node_samples, dtype=np.intp)
        total = self._importances.sum()
        self.feature_importances_ = (
            self._importances / total if total > 0 else self._importances
        )
        self.n_features_in_ = n_features
        del self._feature, self._threshold, self._left, self._right
        del self._value, self._node_samples, self._importances, self._rng

    def _impurity(self, matrix: NDArray[np.float64]) -> float:
        """Gini impurity or variance of the rows of the target matrix."""

        mean = matrix.mean(axis=0)
        if self._criterion == "gini":
            return float(1.0 - np.sum(mean**2))
        return float(np.mean(matrix[:, 0] ** 2) - mean[0] ** 2)

    def _build_node(
        self, features: NDArray[np.float64], matrix: NDArray[np.float64], depth: int
    ) -> int:
        node = len(self._feature)
        n_samples = features.shape[0]
        impurity = self._impurity(matrix)
        self._feature.append(LEAF)
        self._threshold.append(np.nan)
        self._left.append(LEAF)
        self._right.append(LEAF)
        self._value.append(matrix.mean(axis=0))
        self._node_samples.append(n_samples)

        can_split = (
            impurity > 1e-12
            and n_samples >= self.min_samples_split
            and n_samples >= 2 * self.min_samples_leaf
            and (self.max_depth is None or depth < self.max_depth)
        )
        if not can_split:
            return node

        split = self._best_split(features, matrix)
        if split is None:
            return node
        feature, threshold, child_impurity_sum = split

        # Weighted impurity decrease, accumulated for feature importances.
        self._importances[feature] += n_samples * impurity - child_impurity_sum

        goes_left = features[:, feature] <= threshold
        self._feature[node] = feature
        self._threshold[node] = threshold
        self._left[node] = self._build_node(
            features[goes_left], matrix[goes_left], depth + 1
        )
        self._right[node] = self._build_node(
            features[~goes_left], matrix[~goes_left], depth + 1
        )
        return node

    def _best_split(
        self, features: NDArray[np.float64], matrix: NDArray[np.float64]
    ) -> tuple[int, float, float] | None:
        r"""Find the split that minimizes the children's summed impurity.

        For a split leaving :math:`n_L` rows on the left and :math:`n_R` on the
        right, the quantity minimized is :math:`n_L\,I_L + n_R\,I_R`. Cumulative
        sums over the rows sorted by the feature give every candidate split of
        one feature in a single pass.
        """

        n_samples, n_features = features.shape
        if self._n_split_features < n_features:
            candidates = self._rng.choice(
                n_features, size=self._n_split_features, replace=False
            )
        else:
            candidates = np.arange(n_features)

        leaf = self.min_samples_leaf
        n_left = np.arange(1, n_samples)  # rows on the left for split position i
        allowed_size = (n_left >= leaf) & (n_samples - n_left >= leaf)
        best: tuple[int, float, float] | None = None

        for feature in candidates:
            order = np.argsort(features[:, feature], kind="stable")
            values = features[order, feature]
            sorted_matrix = matrix[order]
            # A split can only fall between two different values.
            valid = allowed_size & (values[1:] > values[:-1])
            if not valid.any():
                continue

            left_sum = np.cumsum(sorted_matrix, axis=0)[:-1]
            right_sum = sorted_matrix.sum(axis=0) - left_sum
            n_right = n_samples - n_left
            if self._criterion == "gini":
                # n * gini = n - sum_k (count_k^2) / n
                cost = (
                    n_left
                    - np.sum(left_sum**2, axis=1) / n_left
                    + n_right
                    - np.sum(right_sum**2, axis=1) / n_right
                )
            else:
                # n * variance = sum(y^2) - (sum y)^2 / n
                left_sq = np.cumsum(sorted_matrix[:, 0] ** 2)[:-1]
                right_sq = np.sum(sorted_matrix[:, 0] ** 2) - left_sq
                cost = (
                    left_sq
                    - left_sum[:, 0] ** 2 / n_left
                    + right_sq
                    - right_sum[:, 0] ** 2 / n_right
                )

            cost = np.where(valid, cost, np.inf)
            position = int(np.argmin(cost))
            if best is None or cost[position] < best[2]:
                threshold = (values[position] + values[position + 1]) / 2
                best = (int(feature), float(threshold), float(cost[position]))
        return best

    # -- prediction -------------------------------------------------------

    def _leaf_values(self, X: ArrayLike) -> NDArray[np.float64]:
        """Route every row to its leaf and return the leaves' stored means."""

        check_is_fitted(self, "tree_value_")
        features = check_features(X, self.n_features_in_)
        node = np.zeros(features.shape[0], dtype=np.intp)
        active = self.tree_feature_[node] != LEAF
        while active.any():
            rows = np.flatnonzero(active)
            current = node[rows]
            split_feature = self.tree_feature_[current]
            go_left = features[rows, split_feature] <= self.tree_threshold_[current]
            node[rows] = np.where(
                go_left, self.tree_left_[current], self.tree_right_[current]
            )
            active = self.tree_feature_[node] != LEAF
        return self.tree_value_[node]

    def get_depth(self) -> int:
        """Return the depth of the fitted tree (a single leaf has depth 0)."""

        check_is_fitted(self, "tree_value_")
        depth = np.zeros(self.tree_feature_.size, dtype=np.intp)
        for node in range(self.tree_feature_.size):  # parents precede children
            if self.tree_feature_[node] != LEAF:
                depth[self.tree_left_[node]] = depth[node] + 1
                depth[self.tree_right_[node]] = depth[node] + 1
        return int(depth.max())

    def get_n_leaves(self) -> int:
        """Return the number of leaves of the fitted tree."""

        check_is_fitted(self, "tree_value_")
        return int(np.sum(self.tree_feature_ == LEAF))


_TREE_PARAMETERS = r"""
    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until leaves are pure or too small to split.
    min_samples_split : int, default=2
        A node with fewer rows than this is not split.
    min_samples_leaf : int, default=1
        Every leaf must keep at least this many rows.
    max_features : int, float, "sqrt", or None, default=None
        Number of features considered at each split: an integer count, a
        fraction of the features, the square root of the feature count, or all
        of them (``None``). Random forests use a subset.
    random_state : int or None, default=None
        Seed for choosing the feature subset when ``max_features`` is less
        than all features. Fix it to make the tree reproducible.
"""


class DecisionTreeClassifier(ClassifierMixin, _BaseDecisionTree):
    __doc__ = (
        r"""Classification tree grown by recursive binary splitting (CART).

    Starting from all training rows, each node is split on the feature and
    threshold :math:`x_j \le t` that most reduce the Gini impurity

    .. math::

        G(S) = 1 - \sum_{k} p_k^2, \qquad p_k = \text{share of class } k \text{ in } S,

    measured as :math:`n_L G(S_L) + n_R G(S_R)` over the two children. Splitting
    stops at pure nodes, at ``max_depth``, or when a node is too small. A leaf
    predicts the class proportions of its training rows.
"""
        + _TREE_PARAMETERS
        + r"""
    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    feature_importances_ : ndarray of shape (n_features,)
        Total weighted impurity decrease from splits on each feature,
        normalized to sum to 1.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.
    tree_feature_, tree_threshold_, tree_left_, tree_right_ : ndarray
        The tree as parallel arrays indexed by node (node 0 is the root); a
        leaf has feature and children ``-1``.
    tree_value_ : ndarray of shape (n_nodes, n_classes)
        Class proportions of the training rows reaching each node.
    tree_n_samples_ : ndarray of shape (n_nodes,)
        Training rows reaching each node.

    Notes
    -----
    Thresholds are midpoints between consecutive distinct feature values, and
    rows with :math:`x_j \le t` go left. When two splits are equally good, the
    one on the lower-numbered feature is kept, so a tree is fully determined by
    its data and ``random_state`` (scikit-learn breaks such ties at random, so
    deep trees can differ from its trees in tied nodes while fitting the
    training data equally well). Trees need no feature scaling. A deep
    tree fits its training data closely and varies a lot between samples;
    limit ``max_depth`` or use an ensemble to control that variance.
    """
    )

    _criterion = "gini"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        DecisionTreeClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        labels = check_targets(y, features.shape[0])
        self.classes_, codes = np.unique(labels, return_inverse=True)
        self._grow(features, np.eye(self.classes_.size)[codes])
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the class proportions of each row's leaf.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return self._leaf_values(X)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the majority class of each row's leaf."""

        probabilities = self.predict_proba(X)  # checks fitted state first
        return self.classes_[np.argmax(probabilities, axis=1)]


class DecisionTreeRegressor(RegressorMixin, _BaseDecisionTree):
    __doc__ = (
        r"""Regression tree grown by recursive binary splitting (CART).

    Each node is split on the feature and threshold that most reduce the
    squared error, i.e. minimize

    .. math::

        \sum_{i \in S_L} (y_i - \bar{y}_L)^2 + \sum_{i \in S_R} (y_i - \bar{y}_R)^2 .

    A leaf predicts the mean target of its training rows.
"""
        + _TREE_PARAMETERS
        + r"""
    Attributes
    ----------
    feature_importances_ : ndarray of shape (n_features,)
        Total squared-error decrease from splits on each feature, normalized
        to sum to 1.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.
    tree_feature_, tree_threshold_, tree_left_, tree_right_ : ndarray
        The tree as parallel arrays indexed by node (node 0 is the root).
    tree_value_ : ndarray of shape (n_nodes, 1)
        Mean training target of each node.
    tree_n_samples_ : ndarray of shape (n_nodes,)
        Training rows reaching each node.

    Notes
    -----
    Predictions are piecewise constant and always lie within the range of the
    training targets, so the tree cannot extrapolate.
    """
    )

    _criterion = "squared_error"

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous targets.

        Returns
        -------
        DecisionTreeRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs fail validation.
        """

        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)
        self._grow(features, targets[:, None])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the mean training target of each row's leaf.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the features fail validation.
        """

        return self._leaf_values(X)[:, 0]
