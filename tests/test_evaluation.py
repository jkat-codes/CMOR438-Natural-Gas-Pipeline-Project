"""Tests for bootstrap uncertainty estimates."""

from __future__ import annotations

import numpy as np
import pytest

from dsm_project.evaluation import bootstrap_interval


def test_constant_data_gives_a_zero_width_interval() -> None:
    low, high = bootstrap_interval(np.mean, np.full(50, 3.0), random_state=0)

    assert low == pytest.approx(3.0)
    assert high == pytest.approx(3.0)


def test_interval_for_a_mean_contains_the_sample_mean() -> None:
    sample = np.random.default_rng(0).normal(loc=10.0, size=200)

    low, high = bootstrap_interval(np.mean, sample, random_state=1)

    assert low < sample.mean() < high


def test_interval_width_matches_the_standard_error() -> None:
    # For a mean, the 95% interval is about 2 * 1.96 standard errors wide.
    sample = np.random.default_rng(2).normal(size=400)
    standard_error = sample.std(ddof=1) / np.sqrt(sample.size)

    low, high = bootstrap_interval(np.mean, sample, n_resamples=4000, random_state=3)

    assert high - low == pytest.approx(2 * 1.96 * standard_error, rel=0.1)


def test_paired_arrays_are_resampled_together() -> None:
    # Predictions equal the truth, so every resample has zero error.
    truth = np.arange(30.0)

    low, high = bootstrap_interval(
        lambda t, p: np.mean(np.abs(t - p)), truth, truth.copy(), random_state=4
    )

    assert low == high == 0.0


def test_higher_confidence_gives_a_wider_interval() -> None:
    sample = np.random.default_rng(5).normal(size=100)

    narrow = bootstrap_interval(np.mean, sample, confidence=0.5, random_state=6)
    wide = bootstrap_interval(np.mean, sample, confidence=0.99, random_state=6)

    assert wide[1] - wide[0] > narrow[1] - narrow[0]


def test_same_seed_gives_same_interval() -> None:
    sample = np.random.default_rng(7).normal(size=100)

    first = bootstrap_interval(np.median, sample, random_state=8)
    second = bootstrap_interval(np.median, sample, random_state=8)

    assert first == second


@pytest.mark.parametrize(
    ("arrays", "parameters", "message"),
    [
        ((), {}, "at least one array"),
        ((np.ones(3), np.ones(4)), {}, "same length"),
        ((np.array([]),), {}, "must not be empty"),
        ((np.ones(3),), {"confidence": 1.0}, "confidence must be"),
        ((np.ones(3),), {"n_resamples": 0}, "n_resamples must be"),
    ],
)
def test_rejects_invalid_input(arrays: tuple, parameters: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_interval(np.mean, *arrays, **parameters)
