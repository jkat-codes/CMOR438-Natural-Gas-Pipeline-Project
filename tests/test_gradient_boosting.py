"""Tests for the student gradient boosting regressor."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor as SkGradientBoosting

from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeRegressor,
)
from dsm_project.algorithms.student.supervised_learning.gradient_boosting import (
    GradientBoostingRegressor,
)


def curved_problem(seed: int, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 4))
    targets = (
        3 * np.sin(features[:, 0]) + features[:, 1] ** 2 + rng.normal(scale=0.3, size=n)
    )
    return features, targets


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_starts_from_the_mean() -> None:
    features, targets = curved_problem(seed=0)

    model = GradientBoostingRegressor(n_estimators=1).fit(features, targets)

    assert model.init_ == pytest.approx(targets.mean())


def test_one_stage_equals_mean_plus_scaled_tree() -> None:
    # F_1 = mean + nu * h_1, where h_1 is a tree fitted to y - mean.
    features, targets = curved_problem(seed=1)
    nu = 0.3

    model = GradientBoostingRegressor(n_estimators=1, learning_rate=nu, max_depth=2)
    model.fit(features, targets)
    tree = DecisionTreeRegressor(max_depth=2).fit(features, targets - targets.mean())

    expected = targets.mean() + nu * tree.predict(features)
    np.testing.assert_allclose(model.predict(features), expected)


def test_full_step_with_a_deep_tree_fits_training_data() -> None:
    # With learning rate 1 and a fully grown tree, one stage fits every residual.
    features, targets = curved_problem(seed=2, n=50)

    model = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=None)
    model.fit(features, targets)

    np.testing.assert_allclose(model.predict(features), targets, atol=1e-10)


# ---------------------------------------------------------------------------
# Core behavior and comparison with scikit-learn
# ---------------------------------------------------------------------------


def test_training_loss_never_increases() -> None:
    features, targets = curved_problem(seed=3)

    model = GradientBoostingRegressor(n_estimators=50).fit(features, targets)

    assert np.all(np.diff(model.train_loss_) <= 1e-12)


def test_matches_sklearn_on_training_data() -> None:
    # Same algorithm, so training predictions and losses agree at every stage.
    # (Predictions on new points can differ slightly where two features give
    # identical splits of a small node; sklearn breaks those ties at random.)
    features, targets = curved_problem(seed=4)

    ours = GradientBoostingRegressor(n_estimators=50, max_depth=3).fit(
        features, targets
    )
    theirs = SkGradientBoosting(n_estimators=50, max_depth=3, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs.fit(features, targets)

    np.testing.assert_allclose(ours.predict(features), theirs.predict(features))
    np.testing.assert_allclose(ours.train_loss_, theirs.train_score_)


def test_boosting_beats_a_single_shallow_tree() -> None:
    features, targets = curved_problem(seed=5)
    test_features, test_targets = curved_problem(seed=6, n=500)

    tree = DecisionTreeRegressor(max_depth=3).fit(features, targets)
    boosted = GradientBoostingRegressor(n_estimators=100, max_depth=3)
    boosted.fit(features, targets)

    tree_mse = np.mean((tree.predict(test_features) - test_targets) ** 2)
    boosted_mse = np.mean((boosted.predict(test_features) - test_targets) ** 2)
    assert boosted_mse < tree_mse


def test_staged_predict_ends_at_predict() -> None:
    features, targets = curved_problem(seed=7)
    model = GradientBoostingRegressor(n_estimators=20).fit(features, targets)

    stages = model.staged_predict(features)

    assert stages.shape == (20, features.shape[0])
    np.testing.assert_allclose(stages[-1], model.predict(features))


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_output_shape() -> None:
    features, targets = curved_problem(seed=8)
    model = GradientBoostingRegressor(n_estimators=5).fit(features, targets)

    assert model.predict(features[:7]).shape == (7,)
    assert len(model.estimators_) == 5


def test_subsampling_is_reproducible_with_a_seed() -> None:
    features, targets = curved_problem(seed=9)
    settings = {"n_estimators": 20, "subsample": 0.5, "random_state": 3}

    first = GradientBoostingRegressor(**settings).fit(features, targets)
    second = GradientBoostingRegressor(**settings).fit(features, targets)

    np.testing.assert_array_equal(first.predict(features), second.predict(features))


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        GradientBoostingRegressor().predict(np.zeros((1, 2)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_estimators": 0}, "n_estimators must be"),
        ({"learning_rate": 0.0}, "learning_rate must be"),
        ({"learning_rate": 1.5}, "learning_rate must be"),
        ({"subsample": 0.0}, "subsample must be"),
        ({"max_depth": 0}, "max_depth must be"),
    ],
)
def test_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    features, targets = curved_problem(seed=10)
    with pytest.raises(ValueError, match=message):
        GradientBoostingRegressor(**parameters).fit(features, targets)


def test_rejects_non_numeric_targets() -> None:
    with pytest.raises(ValueError, match="finite numbers"):
        GradientBoostingRegressor().fit(np.eye(3), np.array(["a", "b", "c"]))
