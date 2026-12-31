"""Behavioral tests for the trailing-baseline adaptive guard."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.detectors.adaptive_guard import AdaptiveTemporalGuard


def _correlated_series(seed: int, n: int, broken_after: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    y[1:] = x[:-1] + 0.08 * rng.normal(size=n - 1)
    if broken_after is not None:
        y[broken_after:] = -x[broken_after - 1:-1] + 0.08 * rng.normal(size=n - broken_after)
    return np.column_stack((x, y))


@pytest.fixture
def guard() -> AdaptiveTemporalGuard:
    train = _correlated_series(10, 1200)
    calibration = _correlated_series(11, 500)
    return AdaptiveTemporalGuard(baseline_window=64, min_history=8).fit(train, calibration)


def test_constant_level_shift_is_absorbed_after_warmup(guard: AdaptiveTemporalGuard) -> None:
    observations = _correlated_series(12, 600) + 50.0
    result = guard.score(observations)
    available = result.available
    assert available.sum() > 500
    alerts = result.status == "alert"
    late = np.zeros(len(observations), dtype=bool)
    late[300:] = True
    assert (alerts & available & late).sum() / (available & late).sum() < 0.05


def test_first_points_before_baseline_history_are_unknown(guard: AdaptiveTemporalGuard) -> None:
    result = guard.score(_correlated_series(13, 100))
    assert (result.status[:9] == "unknown").all()
    assert result.status[20] != "unknown"


def test_broken_relationship_still_detected_after_local_centering(
    guard: AdaptiveTemporalGuard,
) -> None:
    observations = _correlated_series(14, 1000, broken_after=500)
    labels = np.arange(len(observations)) >= 500
    result = guard.score(observations)
    assert roc_auc_score(labels[result.available], result.forecast[result.available]) > 0.8


def test_scores_do_not_change_when_future_input_changes(guard: AdaptiveTemporalGuard) -> None:
    observations = _correlated_series(15, 80)
    changed_future = observations.copy()
    changed_future[41:] += 1000
    original = guard.score(observations)
    changed = guard.score(changed_future)
    prefix = guard.score(observations[:41])
    np.testing.assert_allclose(original.fusion[:41], changed.fusion[:41], equal_nan=True)
    np.testing.assert_allclose(original.fusion[:41], prefix.fusion, equal_nan=True)
    assert np.array_equal(original.status[:41], changed.status[:41])


def test_missing_sensor_produces_unknown_not_normal(guard: AdaptiveTemporalGuard) -> None:
    observations = _correlated_series(16, 100)
    observations[50, 1] = np.nan
    result = guard.score(observations)
    assert result.status[50] == "unknown"
    assert result.status[51] == "unknown"
    assert result.status[52] != "unknown"


def test_invalid_window_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="baseline_window"):
        AdaptiveTemporalGuard(baseline_window=1)
    with pytest.raises(ValueError, match="min_history"):
        AdaptiveTemporalGuard(baseline_window=8, min_history=9)
