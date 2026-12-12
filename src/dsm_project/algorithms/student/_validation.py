import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def check_features(
        features: ArrayLike, 
        n_features: int | None = None) -> NDArray[np.float64]: 
    # Converts the input to a float array
    try: 
        arr = np.asarray_chkfinite(features, dtype=np.float64)
    except TypeError as error: 
        raise ValueError("features must be numeric") from error

    arr = np.atleast_2d(arr)

    if arr.ndim != 2: 
        raise ValueError("array must be 2D")

    if arr.size == 0: 
        raise ValueError("array must be nonempty")

    if n_features is not None and arr.shape[1] != n_features: 
        raise ValueError(
            f"features have {arr.shape[1]} columns;"
            f"the model was fitted with {n_features}"
        )

    return arr

def check_targets(targets, n_samples, *, numeric: bool = False) -> NDArray: 
    # Converts targets to 1-D, with one per row, not forcing float
    arr = np.asarray(targets)

    if arr.ndim != 1: 
        raise ValueError("targets must be 1D") 

    if arr.shape[0] != n_samples: 
        raise ValueError(
            f"targets has {arr.shape[0]} values;"
            f"features has {n_samples} rows"
        )

    if pd.isna(arr).any():
        raise ValueError("targets must not contain any missing values")

    if numeric: 
        try: 
            arr = np.asarray_chkfinite(arr, dtype=np.float64) 
        except (TypeError, ValueError) as error: 
            raise ValueError("targets must be finite numbers") from error

    return arr


def check_is_fitted(estimator: object, attribute: str) -> None: 
    if not hasattr(estimator, attribute): 
        name = type(estimator).__name__
        raise RuntimeError(f"{name} is not fitted; call it first")

