"""Tests for leakage-safe feature preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsm_project.contracts import TaskDefinition, TaskKind
from dsm_project.data.preprocessing import FeaturePreprocessor, prepare_task
from dsm_project.data.splits import TemporalPartition


def mixed_frame(values: list[float | None], kinds: list[str | None]) -> pd.DataFrame:
    """A small table with the same dtypes as the PHMSA features."""

    n = len(values)
    return pd.DataFrame(
        {
            "depth": pd.array(values, dtype="Float64"),
            "flag": pd.array([i % 2 for i in range(n)], dtype="Int8"),
            "ignited": pd.array([i % 3 == 0 for i in range(n)], dtype="boolean"),
            "kind": pd.array(kinds, dtype="string"),
        }
    )


TRAIN = mixed_frame([1.0, 2.0, 3.0, 10.0, None, 4.0], ["a", "a", "a", "b", "b", None])


def output_column(model: FeaturePreprocessor, output: np.ndarray, name: str):
    return output[:, list(model.get_feature_names_out()).index(name)]


# ---------------------------------------------------------------------------
# Column typing and hand-checkable transformations
# ---------------------------------------------------------------------------


def test_columns_are_typed_from_their_dtypes() -> None:
    model = FeaturePreprocessor().fit(TRAIN)

    assert model.numeric_columns_ == ["depth", "flag", "ignited"]
    assert model.categorical_columns_ == ["kind"]


def test_missing_numbers_get_training_median_and_an_indicator() -> None:
    # Training depths 1, 2, 3, 10, 4 have median 3.
    model = FeaturePreprocessor(scale=False, min_category_frequency=1).fit(TRAIN)
    output = model.transform(mixed_frame([None, 7.0], ["a", "b"]))

    np.testing.assert_array_equal(output_column(model, output, "depth"), [3.0, 7.0])
    np.testing.assert_array_equal(
        output_column(model, output, "missingindicator_depth"), [1.0, 0.0]
    )


def test_numeric_columns_are_standardized_with_training_statistics() -> None:
    model = FeaturePreprocessor(min_category_frequency=1).fit(TRAIN)
    output = model.transform(TRAIN)

    depth = output_column(model, output, "depth")
    assert depth.mean() == pytest.approx(0.0, abs=1e-12)
    assert depth.std() == pytest.approx(1.0)


def test_categories_are_one_hot_encoded_with_missing_as_a_category() -> None:
    model = FeaturePreprocessor(scale=False, min_category_frequency=1).fit(TRAIN)
    output = model.transform(mixed_frame([1.0, 1.0, 1.0], ["a", "b", None]))

    np.testing.assert_array_equal(output_column(model, output, "kind_a"), [1, 0, 0])
    np.testing.assert_array_equal(output_column(model, output, "kind_b"), [0, 1, 0])
    np.testing.assert_array_equal(
        output_column(model, output, "kind_MISSING"), [0, 0, 1]
    )


def test_rare_categories_are_pooled() -> None:
    # "a" appears 3 times; "b" twice and "MISSING" once fall below 3.
    model = FeaturePreprocessor(min_category_frequency=3).fit(TRAIN)

    names = list(model.get_feature_names_out())
    assert "kind_a" in names
    assert "kind_b" not in names
    assert "kind_infrequent_sklearn" in names


def test_unseen_category_does_not_raise() -> None:
    model = FeaturePreprocessor(scale=False, min_category_frequency=1).fit(TRAIN)
    output = model.transform(mixed_frame([1.0], ["never seen"]))

    kind_columns = [n.startswith("kind_") for n in model.get_feature_names_out()]
    assert output[0, kind_columns].sum() == 0


# ---------------------------------------------------------------------------
# Leakage: everything is learned from the training window only
# ---------------------------------------------------------------------------


def partition_with_extreme_later_windows() -> TemporalPartition:
    train = TRAIN.assign(target=["x", "y", "x", "y", "x", "y"])
    later = mixed_frame([1000.0, 2000.0], ["c", "c"]).assign(target=["x", "y"])
    return TemporalPartition(train=train, validation=later.copy(), test=later.copy())


TASK = TaskDefinition(
    name="demo",
    kind=TaskKind.CLASSIFICATION,
    feature_columns=("depth", "flag", "ignited", "kind"),
    target_column="target",
    metric="balanced_accuracy",
)


def test_prepare_task_learns_only_from_training_rows() -> None:
    # Validation and test depths (1000, 2000) are extreme. If they leaked into
    # fitting, the learned median and scaling would change.
    partition = partition_with_extreme_later_windows()

    matrices = prepare_task(partition, TASK)
    numeric = matrices.preprocessor._transformer.named_transformers_["numeric"]

    assert numeric.named_steps["impute"].statistics_[0] == pytest.approx(3.0)
    assert numeric.named_steps["scale"].mean_[0] == pytest.approx(
        np.mean([1.0, 2.0, 3.0, 10.0, 3.0, 4.0])
    )
    # The unseen category "c" from later windows gets no column of its own.
    assert "kind_c" not in list(matrices.feature_names)


def test_prepare_task_shapes_and_aligned_targets() -> None:
    partition = partition_with_extreme_later_windows()

    matrices = prepare_task(partition, TASK)

    assert matrices.X_train.shape == (6, matrices.feature_names.size)
    assert matrices.X_validation.shape == (2, matrices.feature_names.size)
    assert matrices.X_test.shape == (2, matrices.feature_names.size)
    np.testing.assert_array_equal(matrices.y_train, ["x", "y", "x", "y", "x", "y"])
    np.testing.assert_array_equal(matrices.y_validation, ["x", "y"])


def test_output_is_finite_float() -> None:
    output = FeaturePreprocessor().fit(TRAIN).transform(TRAIN)

    assert output.dtype == np.float64
    assert np.isfinite(output).all()


def test_transform_is_deterministic_and_does_not_modify_input() -> None:
    before = TRAIN.copy()
    model = FeaturePreprocessor().fit(TRAIN)

    first, second = model.transform(TRAIN), model.transform(TRAIN)

    np.testing.assert_array_equal(first, second)
    pd.testing.assert_frame_equal(TRAIN, before)


# ---------------------------------------------------------------------------
# Invalid input and unfitted use
# ---------------------------------------------------------------------------


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        FeaturePreprocessor().transform(TRAIN)


def test_transform_rejects_missing_columns() -> None:
    model = FeaturePreprocessor().fit(TRAIN)

    with pytest.raises(ValueError, match="missing columns"):
        model.transform(TRAIN.drop(columns=["kind"]))


def test_rejects_non_dataframe_and_empty_input() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        FeaturePreprocessor().fit(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="empty"):
        FeaturePreprocessor().fit(TRAIN.iloc[:0])


def test_prepare_task_requires_a_target() -> None:
    partition = partition_with_extreme_later_windows()
    unsupervised = TaskDefinition(
        name="profiles",
        kind=TaskKind.UNSUPERVISED,
        feature_columns=TASK.feature_columns,
        target_column=None,
        metric="silhouette",
    )

    with pytest.raises(ValueError, match="no target column"):
        prepare_task(partition, unsupervised)