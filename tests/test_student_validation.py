import numpy as np
import pytest

from dsm_project.algorithms.student._validation import check_features, check_targets, check_is_fitted

def test_check_features() -> None: 
    empty_arr = [[]]
    with pytest.raises(ValueError, match="array must be nonempty"): 
        check_features(empty_arr)

    dim_arr = np.zeros((3, 3, 3))
    with pytest.raises(ValueError, match="array must be 2D"): 
        check_features(dim_arr)

    features_arr = np.zeros((2, 3))
    with pytest.raises(ValueError, match="array must have same number of columns as n_features"): 
        check_features(features_arr, n_features=4)

def test_check_is_fitted() -> None: 
    with pytest.raises(RuntimeError, match="LinearRegression is not fitted; call it first"): 
        check_is_fitted("LinearRegression", None)
