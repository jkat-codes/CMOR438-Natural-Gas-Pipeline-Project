"""Tests for the student linear regression (least squares and ridge)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge

from dsm_project.algorithms.student.linear_models import LinearRegression

SOLVERS = ["normal", "gradient_descent"]


def standardized(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Random features with mean 0 and standard deviation 1 in every column."""

    features = rng.normal(size=(n, d))
    return (features - features.mean(axis=0)) / features.std(axis=0)


@pytest.mark.parametrize("solver", SOLVERS)
def test_linear_recovers_noiseless_coefficients(solver: str) -> None:
    # y = 2*x1 - 3*x2 + 5 exactly, so both solvers must find these values.
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 2))
    targets = 2 * features[:, 0] - 3 * features[:, 1] + 5

    model = LinearRegression(solver=solver, learning_rate=0.1).fit(features, targets)

    np.testing.assert_allclose(model.coef_, [2.0, -3.0], atol=1e-5)
    assert model.intercept_ == pytest.approx(5.0, abs=1e-5)


def test_linear_matches_sklearn_least_squares() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(80, 4))
    targets = features @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(size=80)

    ours = LinearRegression().fit(features, targets)
    theirs = SkLinearRegression().fit(features, targets)

    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-10)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-10)


def test_linear_ridge_matches_sklearn_ridge() -> None:
    # Our objective ||y - Xw - b||^2 + alpha ||w||^2 is the one Ridge minimizes.
    rng = np.random.default_rng(2)
    features = rng.normal(size=(80, 4))
    targets = features @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(size=80)

    ours = LinearRegression(alpha=2.0).fit(features, targets)
    theirs = Ridge(alpha=2.0).fit(features, targets)

    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-10)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-10)


def test_linear_solvers_agree_with_ridge_penalty() -> None:
    rng = np.random.default_rng(3)
    features = standardized(rng, 100, 3)
    targets = features @ np.array([1.5, -0.5, 2.0]) + 4 + rng.normal(size=100)

    exact = LinearRegression(alpha=0.5).fit(features, targets)
    descent = LinearRegression(
        alpha=0.5, solver="gradient_descent", learning_rate=0.1, max_iterations=50_000
    ).fit(features, targets)

    np.testing.assert_allclose(descent.coef_, exact.coef_, atol=1e-4)
    assert descent.intercept_ == pytest.approx(exact.intercept_, abs=1e-4)


def test_linear_gradient_descent_loss_never_increases() -> None:
    rng = np.random.default_rng(4)
    features = standardized(rng, 60, 3)
    targets = features @ np.array([1.0, 2.0, -1.0]) + rng.normal(size=60)

    model = LinearRegression(solver="gradient_descent", learning_rate=0.1)
    model.fit(features, targets)

    assert model.loss_history_.size > 1
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_linear_normal_solver_handles_duplicated_column() -> None:
    # A duplicated column makes X^T X singular; lstsq must still fit.
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 1))
    features = np.hstack([x, x])
    targets = 3 * x[:, 0] + 1

    model = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(model.predict(features), targets, atol=1e-8)


def test_linear_predict_returns_one_value_per_row() -> None:
    rng = np.random.default_rng(6)
    features = rng.normal(size=(25, 3))
    model = LinearRegression().fit(features, rng.normal(size=25))

    assert model.predict(features[:7]).shape == (7,)


def test_linear_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        LinearRegression().predict(np.zeros((2, 2)))


def test_linear_predict_rejects_wrong_column_count() -> None:
    model = LinearRegression().fit(np.eye(3), np.arange(3.0))
    with pytest.raises(ValueError, match="fitted with 3"):
        model.predict(np.zeros((2, 4)))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"alpha": -1.0}, "alpha must be nonnegative"),
        ({"solver": "bogus"}, "solver must be one of"),
        ({"learning_rate": 0.0}, "learning_rate must be positive"),
        ({"max_iterations": 0}, "max_iterations must be positive"),
    ],
)
def test_linear_rejects_invalid_parameters(parameters: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LinearRegression(**parameters).fit(np.eye(3), np.arange(3.0))


def test_linear_rejects_non_numeric_targets() -> None:
    with pytest.raises(ValueError, match="finite numbers"):
        LinearRegression().fit(np.eye(3), np.array(["a", "b", "c"]))