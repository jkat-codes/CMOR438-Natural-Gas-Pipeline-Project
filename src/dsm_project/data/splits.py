'''
Time-ordered train/validation/test partitions.

If we were to randomly partition for the sets mentioned above, 
there would be time leakage -> data leakage. 
We must split the data in the order that the events occurred: 
train on the past, apply to new reports. 

An incident at exactly 'validation_start' is in the validation period, 
same applies for the other splits. 
'''

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset

DateLike = str | dt.date | dt.datetime | pd.Timestamp
SPLIT_KEYS = ("time_column", "validation_start", "test_start")


@dataclass(frozen=True)
class TemporalPartition:
    """Three disjoint, time-ordered subsets of the observations.

    Attributes
    ----------
    train
        Observations before ``validation_start``. Used to fit models and
        preprocessing.
    validation
        Observations from ``validation_start`` up to, not including,
        ``test_start``. Used to choose models and hyperparameters.
    test
        Observations from ``test_start`` onward. Opened once, after selection.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def sizes(self) -> dict[str, int]:
        """Row count of each partition."""

        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }


def _as_timestamp(value: DateLike, name: str) -> pd.Timestamp:
    """Convert a configured cutoff to a timestamp, or raise a clear error."""

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not a valid date: {value!r}") from error
    if pd.isna(timestamp):
        raise ValueError(f"{name} is not a valid date: {value!r}")
    return timestamp


def temporal_partition(
    observations: pd.DataFrame,
    time_column: str,
    validation_start: DateLike,
    test_start: DateLike,
) -> TemporalPartition:
    """Split observations into train, validation, and test windows by time.

    Parameters
    ----------
    observations
        One row per observation. Not modified.
    time_column
        Name of a datetime column with no missing values.
    validation_start, test_start
        Cutoffs, with ``validation_start`` strictly earlier than ``test_start``.

    Returns
    -------
    TemporalPartition
        Copies of the rows in each window, with their original index.

    Raises
    ------
    ValueError
        If the time column is absent, not datetime, or has missing values; if a
        cutoff is not a date; if the cutoffs are out of order; or if any
        partition would be empty.
    """

    if time_column not in observations.columns:
        raise ValueError(f"Time column {time_column!r} is not in the observations")
    times = observations[time_column]
    if not pd.api.types.is_datetime64_any_dtype(times):
        raise ValueError(f"Time column {time_column!r} must have a datetime dtype")
    n_missing = int(times.isna().sum())
    if n_missing:
        raise ValueError(
            f"{n_missing} rows have no {time_column}; they cannot be placed in time"
        )

    validation_cutoff = _as_timestamp(validation_start, "validation_start")
    test_cutoff = _as_timestamp(test_start, "test_start")
    if validation_cutoff >= test_cutoff:
        raise ValueError(
            f"validation_start ({validation_cutoff.date()}) must be earlier than "
            f"test_start ({test_cutoff.date()})"
        )

    in_train = times < validation_cutoff
    in_test = times >= test_cutoff
    in_validation = ~in_train & ~in_test

    partition = TemporalPartition(
        train=observations.loc[in_train].copy(),
        validation=observations.loc[in_validation].copy(),
        test=observations.loc[in_test].copy(),
    )
    empty = [name for name, size in partition.sizes.items() if size == 0]
    if empty:
        raise ValueError(f"Empty partition(s) {empty}; check the cutoff dates")
    return partition


def partition_from_config(
    dataset: ProjectDataset, config: ProjectConfig
) -> TemporalPartition:
    """Partition a loaded dataset using the cutoffs declared in ``[split]``.

    Raises
    ------
    ValueError
        If ``[split]`` lacks ``time_column``, ``validation_start``, or
        ``test_start``, or for any reason listed in :func:`temporal_partition`.
    """

    missing = [key for key in SPLIT_KEYS if key not in config.split]
    if missing:
        raise ValueError(f"[split] is missing required keys: {missing}")
    return temporal_partition(
        dataset.observations,
        time_column=str(config.split["time_column"]),
        validation_start=config.split["validation_start"],
        test_start=config.split["test_start"],
    )