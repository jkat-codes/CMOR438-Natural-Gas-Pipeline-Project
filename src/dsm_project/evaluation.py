"""Uncertainty estimates for evaluation metrics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def bootstrap_interval(
    statistic: Callable[..., float],
    *arrays: ArrayLike,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    random_state: int | None = None,
) -> tuple[float, float]:
    r"""Percentile bootstrap confidence interval for a statistic of paired data.

    The rows of the arrays are resampled together, with replacement, ``n_resamples``
    times; ``statistic`` is evaluated on each resample, and the interval is the
    central ``confidence`` share of those values. For example, passing
    ``(truth, predictions)`` and a metric resamples evaluation cases, so the
    interval reflects how much the metric would change with a different sample
    of cases of the same kind.

    Parameters
    ----------
    statistic : callable
        Function of the resampled arrays, in the order given, returning a number.
    *arrays : array-like
        One or more arrays with the same first dimension.
    n_resamples : int, default=1000
        Number of bootstrap resamples.
    confidence : float, default=0.95
        Coverage of the interval, strictly between 0 and 1.
    random_state : int or None, default=None
        Seed for resampling. Fix it to make the interval reproducible.

    Returns
    -------
    tuple of float
        ``(low, high)``: the :math:`\tfrac{1-c}{2}` and :math:`\tfrac{1+c}{2}`
        quantiles of the bootstrap distribution, for confidence :math:`c`.

    Raises
    ------
    ValueError
        If no arrays are given, their lengths differ, they are empty, or a
        parameter is out of range.
    """

    if not arrays:
        raise ValueError("provide at least one array to resample")
    data = [np.asarray(array) for array in arrays]
    lengths = {len(array) for array in data}
    if len(lengths) != 1:
        raise ValueError(f"arrays must have the same length; got {sorted(lengths)}")
    n_rows = lengths.pop()
    if n_rows == 0:
        raise ValueError("arrays must not be empty")
    if not 0 < confidence < 1:
        raise ValueError(
            f"confidence must be strictly between 0 and 1; got {confidence}"
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive; got {n_resamples}")

    rng = np.random.default_rng(random_state)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        rows = rng.integers(0, n_rows, size=n_rows)
        values[i] = statistic(*(array[rows] for array in data))
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
