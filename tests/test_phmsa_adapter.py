from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.contracts import TaskKind
from dsm_project.data import load_project_dataset
from dsm_project.data.phmsa import (
    CAUSE_TARGET,
    COST_TARGET,
    EXCLUDED_PREFIXES,
    FEATURES,
    add_derived_columns,
    filter_scope,
    read_incidents,
    sha256_file,
)

KEPT_REPORTS = {f"T{n:03d}" for n in range(1, 11)}
TIMING = ["incident_month", "incident_weekday", "incident_hour"]


def test_read_returns_every_fixture_row(incidents_path: Path) -> None:
    assert len(read_incidents(incidents_path)) == 14


def test_read_accepts_checksum(incidents_path: Path) -> None:
    digest = sha256_file(incidents_path).upper()
    assert len(read_incidents(incidents_path, f" {digest} ")) == 14


def test_rejects_wrong_checksum(incidents_path: Path) -> None:
    with pytest.raises(ValueError, match="Checksum mismatch"):
        read_incidents(incidents_path, "0" * 64)


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Processed PHMSA data not found"):
        read_incidents(tmp_path / "absent.parquet")


def test_names_every_missing_column(
    tmp_path: Path, incident_frame: pd.DataFrame
) -> None:
    path = tmp_path / "partial.parquet"
    incident_frame.drop(columns=["RELEASE_TYPE", "MOP_PSIG"]).to_parquet(
        path, index=False
    )
    with pytest.raises(ValueError, match="RELEASE_TYPE") as error:
        read_incidents(path)
    assert "MOP_PSIG" in str(error.value)


def test_filter_keeps_final_natural_gas_and_unspecified(
    incident_frame: pd.DataFrame,
) -> None:
    kept = filter_scope(incident_frame)
    assert set(kept["REPORT_NUMBER"]) == KEPT_REPORTS
    assert kept.index.equals(pd.RangeIndex(len(kept)))


@pytest.mark.parametrize(
    ("report", "reason"),
    [
        ("T011", "propane"),
        ("T012", "other gas"),
        ("T013", "not final"),
        ("T014", "not final, commodity unspecified"),
    ],
)
def test_filter_drops_out_of_scope_reports(
    incident_frame: pd.DataFrame, report: str, reason: str
) -> None:
    assert report not in set(filter_scope(incident_frame)["REPORT_NUMBER"]), reason


# Derived columns


def test_timing_features_on_boundary_timestamps(incident_frame: pd.DataFrame) -> None:
    derived = add_derived_columns(incident_frame).set_index("REPORT_NUMBER")
    assert derived.loc["T005", TIMING].tolist() == [
        1,
        2,
        0,
    ]  # 2020-01-01 was a Wednesday
    assert derived.loc["T007", TIMING].tolist() == [
        1,
        5,
        0,
    ]  # 2022-01-01 was a Saturday


def test_log_cost_is_log1p_and_zero_for_zero_cost(incident_frame: pd.DataFrame) -> None:
    derived = add_derived_columns(incident_frame).set_index("REPORT_NUMBER")
    assert derived.loc["T010", COST_TARGET] == 0.0
    np.testing.assert_allclose(derived[COST_TARGET], np.log1p(derived["PRPTY"]))


def test_derived_columns_do_not_modify_input(incident_frame: pd.DataFrame) -> None:
    before = incident_frame.copy()
    add_derived_columns(incident_frame)
    pd.testing.assert_frame_equal(incident_frame, before)


# Information boundary


def test_features_exclude_cause_sections_targets_and_costs() -> None:
    assert len(FEATURES) == len(set(FEATURES)), "duplicate feature"
    assert not [f for f in FEATURES if f.startswith(EXCLUDED_PREFIXES)]
    assert not [f for f in FEATURES if f.startswith("EST_COST_")]
    forbidden = {
        CAUSE_TARGET,
        COST_TARGET,
        "PRPTY",
        "IYEAR",
        "OPERATOR_ID",
        "NAME",
        "ACCIDENT_IDENTIFIER",
    }
    assert not forbidden & set(FEATURES)


# Adapter through the registry


def test_adapter_loads_two_tasks_through_registry(make_config) -> None:
    dataset = load_project_dataset(make_config())
    assert set(dataset.observations["REPORT_NUMBER"]) == KEPT_REPORTS
    classification, regression = (
        dataset.tasks["classification"],
        dataset.tasks["regression"],
    )
    assert classification.kind is TaskKind.CLASSIFICATION
    assert classification.target_column == CAUSE_TARGET
    assert regression.kind is TaskKind.REGRESSION
    assert regression.target_column == COST_TARGET
    assert classification.feature_columns == regression.feature_columns == FEATURES


def test_adapter_checks_configured_checksum(make_config) -> None:
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_project_dataset(make_config(extra_dataset=f'sha256 = "{"0" * 64}"'))


def test_adapter_rejects_a_conflicting_target(make_config) -> None:
    tasks = '[tasks.regression]\nname = "cost"\ntarget = "PRPTY"\nmetric = "rmse"'
    with pytest.raises(ValueError, match="defines it as"):
        load_project_dataset(make_config(tasks=tasks))


def test_adapter_requires_a_supervised_task(make_config) -> None:
    tasks = '[tasks.unsupervised]\nname = "profiles"\nmetric = "silhouette"'
    with pytest.raises(ValueError, match="Declare"):
        load_project_dataset(make_config(tasks=tasks))
