import dataclasses

import pandas as pd
import pytest

from dsm_project.data import load_project_dataset
from dsm_project.data.phmsa import IDENTIFIER
from dsm_project.data.splits import partition_from_config, temporal_partition

VALIDATION_START = "2020-01-01"
TEST_START = "2022-01-01"
TRAIN_SET = {"T001", "T002", "T003", "T004", "T010", "T011", "T012"}
VALIDATION_SET = {"T005", "T006"}
TEST_SET = {"T007", "T008", "T009", "T013", "T014"}
TRAIN_BOUND = "T004"
VALIDATION_BOUND = ["T005", "T006"]
TEST_BOUND = "T007"


# Helper function to return the values in ["REPORT_NUMBER"]
def members(window: pd.DataFrame) -> set[str]:
    # Return a set of the window's REPORT_NUMBER values
    return set(window[IDENTIFIER])


# Correctness tests
def test_expected_reports(incident_frame: pd.DataFrame) -> None:
    partition = temporal_partition(
        incident_frame, "LOCAL_DATETIME", VALIDATION_START, TEST_START
    )

    assert members(partition.train) == TRAIN_SET
    assert members(partition.test) == TEST_SET
    assert members(partition.validation) == VALIDATION_SET


def test_expected_bounds(incident_frame: pd.DataFrame) -> None:
    partition = temporal_partition(
        incident_frame, "LOCAL_DATETIME", VALIDATION_START, TEST_START
    )

    assert TRAIN_BOUND in partition.train[IDENTIFIER].values
    assert VALIDATION_BOUND[0] in partition.validation[IDENTIFIER].values
    assert VALIDATION_BOUND[1] in partition.validation[IDENTIFIER].values
    assert TEST_BOUND in partition.test[IDENTIFIER].values


# Output
def test_expected_coverage(incident_frame: pd.DataFrame) -> None:
    # Original copy
    orig_copy = incident_frame.copy()
    shuffled_copy = incident_frame.sample(frac=1, random_state=0)

    partition = temporal_partition(
        incident_frame, "LOCAL_DATETIME", VALIDATION_START, TEST_START
    )

    train = partition.train[IDENTIFIER].values
    test = partition.test[IDENTIFIER].values
    validation = partition.validation[IDENTIFIER].values

    # Uniqueness (Coverage)
    all_disjoint = (
        set(train).isdisjoint(test)
        and set(train).isdisjoint(validation)
        and set(test).isdisjoint(validation)
    )

    # Shuffle comparison
    shuffled_partition = temporal_partition(
        shuffled_copy, "LOCAL_DATETIME", VALIDATION_START, TEST_START
    )

    assert all_disjoint

    assert (
        partition.sizes["train"]
        + partition.sizes["validation"]
        + partition.sizes["test"]
    ) == len(incident_frame)

    pd.testing.assert_frame_equal(incident_frame, orig_copy)

    assert members(shuffled_partition.test) == members(partition.test)
    assert members(shuffled_partition.train) == members(partition.train)
    assert members(shuffled_partition.validation) == members(partition.validation)


# Invalid Inputs (we expect some error messages)
def test_invalid_inputs(incident_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="is not in the observations"):
        temporal_partition(incident_frame, "NOTIN", VALIDATION_START, TEST_START)

    incident_copy = incident_frame.copy()
    incident_copy["LOCAL_DATETIME"] = incident_copy["LOCAL_DATETIME"].astype(str)
    with pytest.raises(ValueError, match="must have a datetime dtype"):
        temporal_partition(
            incident_copy, "LOCAL_DATETIME", VALIDATION_START, TEST_START
        )

    incident_copy_missing = incident_frame.copy()
    incident_copy_missing.at[2, "LOCAL_DATETIME"] = None
    with pytest.raises(ValueError, match="1 rows have no LOCAL_DATETIME"):
        temporal_partition(
            incident_copy_missing, "LOCAL_DATETIME", VALIDATION_START, TEST_START
        )

    with pytest.raises(ValueError, match="must be earlier than test_start"):
        temporal_partition(
            incident_frame, "LOCAL_DATETIME", TEST_START, VALIDATION_START
        )

    with pytest.raises(ValueError, match="Empty partition"):
        temporal_partition(
            incident_frame, "LOCAL_DATETIME", VALIDATION_START, "2030-01-01"
        )


# Checks all partitions
def test_correct_train_partition(make_config) -> None:
    config = make_config()
    dataset = load_project_dataset(config)
    from_config = partition_from_config(dataset, config)
    direct = temporal_partition(
        dataset.observations, "LOCAL_DATETIME", VALIDATION_START, TEST_START
    )

    assert members(from_config.train) == members(direct.train)
    assert members(from_config.test) == members(direct.test)
    assert members(from_config.validation) == members(direct.validation)


# Checks for missing sections
def test_partition_from_config_missing(make_config) -> None:
    config = make_config()
    dataset = load_project_dataset(config)

    split_without_test = {
        key: value for key, value in config.split.items() if key != "test_start"
    }

    broken_config = dataclasses.replace(config, split=split_without_test)

    with pytest.raises(ValueError, match="missing required keys") as error:
        partition_from_config(dataset, broken_config)

    assert "test_start" in str(error.value)
