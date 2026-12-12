"""Tests for the student principal component analysis."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from dsm_project.algorithms.student.unsupervised_learning.pca import PCA


def correlated_data(seed: int, n: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 2))
    mixing = np.array([[2.0, 1.0, 0.0, 0.5], [0.0, 1.0, 3.0, -1.0]])
    return latent @ mixing + 0.1 * rng.normal(size=(n, 4)) + 5.0


# ---------------------------------------------------------------------------
# Hand-checkable examples
# ---------------------------------------------------------------------------


def test_points_on_a_line_have_one_component() -> None:
    # Every point lies on y = 2x, so all variance is along (1, 2) / sqrt(5).
    x = np.arange(10.0)
    data = np.column_stack([x, 2 * x])

    model = PCA().fit(data)

    np.testing.assert_allclose(model.components_[0], np.array([1, 2]) / np.sqrt(5))
    np.testing.assert_allclose(model.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)


def test_explained_variance_is_variance_of_scores() -> None:
    data = correlated_data(seed=0)
    model = PCA(n_components=3).fit(data)

    scores = model.transform(data)

    np.testing.assert_allclose(scores.var(axis=0, ddof=1), model.explained_variance_)


def test_all_components_reconstruct_exactly() -> None:
    data = correlated_data(seed=1)
    model = PCA().fit(data)

    np.testing.assert_allclose(model.inverse_transform(model.transform(data)), data)


def test_fewer_components_reconstruct_approximately() -> None:
    # The data are rank 2 plus small noise, so 2 components capture almost all.
    data = correlated_data(seed=2)
    model = PCA(n_components=2).fit(data)

    reconstruction = model.inverse_transform(model.transform(data))

    assert np.max(np.abs(reconstruction - data)) < 1.0
    assert model.explained_variance_ratio_.sum() > 0.99


# ---------------------------------------------------------------------------
# Core properties and comparison with scikit-learn
# ---------------------------------------------------------------------------


def test_components_are_orthonormal() -> None:
    model = PCA().fit(correlated_data(seed=3))

    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(4), atol=1e-10
    )


def test_variance_is_sorted_descending() -> None:
    model = PCA().fit(correlated_data(seed=4))

    assert np.all(np.diff(model.explained_variance_) <= 0)


def test_matches_sklearn() -> None:
    data = correlated_data(seed=5)

    ours = PCA(n_components=3).fit(data)
    theirs = SkPCA(n_components=3, svd_solver="full").fit(data)

    np.testing.assert_allclose(ours.explained_variance_, theirs.explained_variance_)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, theirs.explained_variance_ratio_
    )
    # Same sign convention, so components and scores match exactly.
    np.testing.assert_allclose(ours.components_, theirs.components_, atol=1e-10)
    np.testing.assert_allclose(ours.transform(data), theirs.transform(data), atol=1e-10)


# ---------------------------------------------------------------------------
# Output contract and determinism
# ---------------------------------------------------------------------------


def test_output_shapes() -> None:
    data = correlated_data(seed=6)
    model = PCA(n_components=2).fit(data)

    assert model.components_.shape == (2, 4)
    assert model.transform(data).shape == (100, 2)
    assert model.inverse_transform(model.transform(data)).shape == (100, 4)


def test_fit_is_deterministic() -> None:
    data = correlated_data(seed=7)

    first = PCA().fit(data).components_
    second = PCA().fit(data).components_

    np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# Invalid input and unfitted models
# ---------------------------------------------------------------------------


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        PCA().transform(np.zeros((2, 2)))


@pytest.mark.parametrize("n_components", [0, 5, 1.5])
def test_rejects_invalid_n_components(n_components: object) -> None:
    with pytest.raises(ValueError, match="n_components must be an integer"):
        PCA(n_components=n_components).fit(correlated_data(seed=8))


def test_rejects_a_single_sample() -> None:
    with pytest.raises(ValueError, match="at least two samples"):
        PCA().fit(np.ones((1, 3)))


def test_transform_rejects_wrong_column_count() -> None:
    model = PCA().fit(correlated_data(seed=9))

    with pytest.raises(ValueError, match="fitted with 4"):
        model.transform(np.zeros((2, 3)))
