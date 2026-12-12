import numpy as np
import pytest

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_targets,
)
from dsm_project.algorithms.student.linear_models import LinearRegression


def test_check_features() -> None: 
    empty_arr = [[]]
    with pytest.raises(ValueError, match="array must be nonempty"): 
        check_features(empty_arr)

    dim_arr = np.zeros((3, 3, 3))
    with pytest.raises(ValueError, match="array must be 2D"): 
        check_features(dim_arr)

    features_arr = np.zeros((2, 3))
    with pytest.raises(
        ValueError, 
        match="features have 3 columns;the model was fitted with 4"
    ): 
        check_features(features_arr, n_features=4)

def test_check_targets() -> None: 
    dim_arr = np.zeros((2, 2))
    with pytest.raises(ValueError, match="targets must be 1D"): 
        check_targets(dim_arr, 0)

    features_arr = np.zeros(2)
    with pytest.raises(ValueError, match="targets has 2 values;features has 4 rows"): 
        check_targets(features_arr, 4)

    nan_arr = [1, 2, None]
    with pytest.raises(
        ValueError, 
        match="targets must not contain any missing values"
    ): 
        check_targets(nan_arr, 3)

    non_finite_arr = [1, 2, np.inf]
    with pytest.raises(ValueError, match="targets must be finite numbers"): 
        check_targets(non_finite_arr, 3)

def test_check_is_fitted() -> None: 
    lr = LinearRegression()
    with pytest.raises(
        RuntimeError, 
        match="LinearRegression is not fitted; call it first"
    ): 
        check_is_fitted(lr, "None")
