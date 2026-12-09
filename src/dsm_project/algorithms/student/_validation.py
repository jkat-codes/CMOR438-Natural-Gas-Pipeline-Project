import numpy as np 
import pandas as pd

from numpy.typing import NDArray

def check_features(features, n_features=None) -> NDArray[np.float64]: 
    # Converts the input to a float array
    arr = np.asarray_chkfinite(features, dtype=np.float64)

    arr = np.atleast_2d(arr)

    if arr.size == 0: 
        raise ValueError("array must be nonempty")

    if arr.ndim > 2: 
        raise ValueError("array must be 2D")

    if n_features is not None and arr.shape[1] != n_features: 
        raise ValueError("array must have same number of columns as n_features")

    return arr

def check_targets(targets, n_samples) -> NDArray: 
    # Converts targets to 1-D, with one per row, not forcing float
    return np.asarray(targets).reshape(n_samples)

def check_is_fitted(estimator, attribute) -> None: 
    if attribute is None: 
        raise RuntimeError(f"{estimator} is not fitted; call it first")

