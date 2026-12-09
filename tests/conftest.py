"""Shared fixtures for PHMSA adapter tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import ProjectConfig, load_config
from dsm_project.data.phmsa import REQUIRED_COLUMNS, TIME_COLUMN

FIXTURE_CSV = (
    Path(__file__).parents[1] / "data" / "fixtures" / "phmsa_incidents_small.csv"
)

DEFAULT_TASKS = """
[tasks.classification]
name = "cause"
target = "CAUSE"
metric = "balanced_accuracy"

[tasks.regression]
name = "cost"
target = "log_cost"
metric = "root_mean_squared_error"
"""

CONFIG_TEMPLATE = """
[project]
name = "test"
intended_user = "test"

[dataset]
adapter = "phmsa"
name = "PHMSA fixture"
source = "synthetic test records"
license = "test"
path = "data/incidents.parquet"
observation_unit = "incident report"
identifier = "REPORT_NUMBER"
{extra_dataset}

{tasks}

[split]
random_state = 1
test_fraction = 0.25
time_column = "LOCAL_DATETIME"
validation_start = "2020-01-01"
test_start = "2022-01-01"
"""


@pytest.fixture
def incident_frame() -> pd.DataFrame:
    """The fixture rows, with every other required column present but blank."""

    frame = pd.read_csv(
        FIXTURE_CSV,
        dtype={
            "REPORT_NUMBER": "string",
            "CAUSE": "string",
            "COMMODITY_RELEASED_TYPE": "string",
        },
        parse_dates=[TIME_COLUMN],
    )
    frame["is_final"] = frame["is_final"].astype(bool)
    for column in REQUIRED_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame


@pytest.fixture
def incidents_path(tmp_path: Path, incident_frame: pd.DataFrame) -> Path:
    """The fixture written as Parquet, where the adapter expects processed data."""

    path = tmp_path / "data" / "incidents.parquet"
    path.parent.mkdir()
    incident_frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def make_config(tmp_path: Path, incidents_path: Path) -> Callable[..., ProjectConfig]:
    """Write a config that points at the fixture and return it loaded."""

    def _make(*, extra_dataset: str = "", tasks: str = DEFAULT_TASKS) -> ProjectConfig:
        config_file = tmp_path / "configs" / "student.toml"
        config_file.parent.mkdir(exist_ok=True)
        config_file.write_text(
            CONFIG_TEMPLATE.format(extra_dataset=extra_dataset, tasks=tasks)
        )
        return load_config(config_file)

    return _make
