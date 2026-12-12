"""Leakage-safe preprocessing: turn mixed incident features into a numeric matrix.

Every learned quantity here (medians, means, standard deviations, category
vocabularies) is estimated from the training window only and then applied
unchanged to validation and test rows. Fitting on all rows would let summary
statistics of future incidents leak into the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dsm_project.contracts import TaskDefinition
from dsm_project.data.splits import TemporalPartition

MISSING_CATEGORY = "MISSING"


def _is_categorical(column: pd.Series) -> bool:
    """Text-like columns are categorical; numbers and booleans are numeric."""

    return (
        pd.api.types.is_string_dtype(column)
        or isinstance(column.dtype, pd.CategoricalDtype)
        or column.dtype == object
    ) and not pd.api.types.is_bool_dtype(column)


def _as_model_frame(
    frame: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    """Convert pandas nullable types to what scikit-learn expects.

    Numeric, ``Int8``, and ``boolean`` columns become float64 with ``NaN`` for
    missing values; text columns become Python objects with ``NaN`` for missing.
    """

    converted = {}
    for name in numeric:
        converted[name] = (
            frame[name].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        )
    for name in categorical:
        column = frame[name].astype(object)
        converted[name] = column.where(frame[name].notna(), np.nan).to_numpy()
    return pd.DataFrame(converted, index=frame.index)


class FeaturePreprocessor(TransformerMixin, BaseEstimator):
    r"""Impute, encode, and scale a mixed-type feature table.

    Columns are typed from their dtype when ``fit`` is called:

    - **Numeric** (numbers, ``Int8`` flags, booleans): missing values are
      replaced by the training median, a 0/1 indicator column records which
      values were missing, and every numeric column is standardized,
      :math:`z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}`.
    - **Categorical** (text): missing values become the category
      ``"MISSING"``, then each category becomes a 0/1 column (one-hot).
      Categories seen fewer than ``min_category_frequency`` times in training
      are pooled into one "infrequent" column, and categories never seen in
      training map to that column (or to all zeros) instead of raising.

    Parameters
    ----------
    min_category_frequency : int, default=5
        Training count below which a category is pooled as infrequent.
    scale : bool, default=True
        Standardize numeric columns. Distance- and gradient-based models
        (kNN, logistic regression, MLP, k-means, PCA) need this; trees do not.

    Attributes
    ----------
    numeric_columns_ : list of str
        Columns treated as numeric.
    categorical_columns_ : list of str
        Columns treated as categorical.
    feature_names_out_ : ndarray of str
        Names of the output columns, in order.
    n_features_in_ : int
        Number of input columns seen during ``fit``.

    Notes
    -----
    Missing-value indicators matter for this data: whether depth of cover or
    pipe diameter was reported at all is itself informative. Indicators are
    added only for columns that had missing values in training.
    """

    def __init__(self, *, min_category_frequency: int = 5, scale: bool = True) -> None:
        self.min_category_frequency = min_category_frequency
        self.scale = scale

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Learn medians, scaling, and category vocabularies from training rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Training features only.
        y : ignored
            Present for API compatibility.

        Returns
        -------
        FeaturePreprocessor
            The fitted preprocessor.

        Raises
        ------
        TypeError
            If ``X`` is not a DataFrame.
        ValueError
            If ``X`` is empty or ``min_category_frequency`` is not positive.
        """

        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeaturePreprocessor expects a pandas DataFrame")
        if X.empty:
            raise ValueError("cannot fit a preprocessor on an empty table")
        if self.min_category_frequency < 1:
            raise ValueError(
                "min_category_frequency must be positive; "
                f"got {self.min_category_frequency}"
            )

        self.categorical_columns_ = [c for c in X.columns if _is_categorical(X[c])]
        self.numeric_columns_ = [
            c for c in X.columns if c not in self.categorical_columns_
        ]

        numeric_steps: list[tuple[str, object]] = [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ]
        if self.scale:
            numeric_steps.append(("scale", StandardScaler()))
        categorical_steps = [
            (
                "impute",
                SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY),
            ),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=self.min_category_frequency,
                    sparse_output=False,
                ),
            ),
        ]
        self._transformer = ColumnTransformer(
            [
                ("numeric", Pipeline(numeric_steps), self.numeric_columns_),
                ("categorical", Pipeline(categorical_steps), self.categorical_columns_),
            ],
            verbose_feature_names_out=False,
        )
        self._transformer.fit(
            _as_model_frame(X, self.numeric_columns_, self.categorical_columns_)
        )
        self.feature_names_out_ = self._transformer.get_feature_names_out()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Apply the training-fitted transformation to any rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Rows with the same columns as in ``fit``.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_output_features)
            Finite float features, ready for the student estimators.

        Raises
        ------
        RuntimeError
            If the preprocessor has not been fitted.
        ValueError
            If a column seen in ``fit`` is missing.
        """

        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("FeaturePreprocessor is not fitted; call fit first")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeaturePreprocessor expects a pandas DataFrame")
        expected = [*self.numeric_columns_, *self.categorical_columns_]
        missing = [c for c in expected if c not in X.columns]
        if missing:
            raise ValueError(f"input is missing columns seen during fit: {missing}")
        frame = _as_model_frame(X, self.numeric_columns_, self.categorical_columns_)
        return np.asarray(self._transformer.transform(frame), dtype=float)

    def get_feature_names_out(self, input_features: object = None) -> NDArray:
        """Return the output column names, e.g. ``RELEASE_TYPE_LEAK``."""

        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("FeaturePreprocessor is not fitted; call fit first")
        return self.feature_names_out_


@dataclass(frozen=True)
class TaskMatrices:
    """Model-ready arrays for one task in each time window.

    Attributes
    ----------
    X_train, X_validation, X_test : ndarray
        Preprocessed features; the preprocessor was fitted on ``X_train`` rows.
    y_train, y_validation, y_test : ndarray
        Targets aligned row by row with the features.
    feature_names : ndarray of str
        Output column names, shared by the three feature arrays.
    preprocessor : FeaturePreprocessor
        The fitted preprocessor, for inspecting what was learned.
    """

    X_train: NDArray[np.float64]
    X_validation: NDArray[np.float64]
    X_test: NDArray[np.float64]
    y_train: NDArray
    y_validation: NDArray
    y_test: NDArray
    feature_names: NDArray
    preprocessor: FeaturePreprocessor


def prepare_task(
    partition: TemporalPartition,
    task: TaskDefinition,
    preprocessor: FeaturePreprocessor | None = None,
) -> TaskMatrices:
    """Fit preprocessing on the training window and transform all three windows.

    Parameters
    ----------
    partition
        Train, validation, and test windows from :func:`temporal_partition`.
    task
        The task whose feature columns and target are used.
    preprocessor
        An unfitted preprocessor to use; a default one is created if omitted.

    Returns
    -------
    TaskMatrices
        Features and targets for every window.

    Raises
    ------
    ValueError
        If the task has no target column.
    """

    if task.target_column is None:
        raise ValueError(f"task {task.name!r} has no target column")
    features = list(task.feature_columns)
    model = preprocessor if preprocessor is not None else FeaturePreprocessor()
    model.fit(partition.train[features])  # training rows only

    def target(frame: pd.DataFrame) -> NDArray:
        return frame[task.target_column].to_numpy()

    return TaskMatrices(
        X_train=model.transform(partition.train[features]),
        X_validation=model.transform(partition.validation[features]),
        X_test=model.transform(partition.test[features]),
        y_train=target(partition.train),
        y_validation=target(partition.validation),
        y_test=target(partition.test),
        feature_names=model.get_feature_names_out(),
        preprocessor=model,
    )