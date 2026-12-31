"""Behavioral tests for run-local commissioning."""
from __future__ import annotations

import numpy as np
import pytest

from src.detectors.commissioned_guard import CommissionedGuard
from src.detectors.temporal_guard import TemporalGuard


def _correlated_series(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    y[1:] = x[:-1] + 0.08 * rng.normal(size=n - 1)
    return np.column_stack((x, y))


@pytest.fixture
def commissioned() -> CommissionedGuard:
    guard = TemporalGuard().fit(_correlated_series(10, 1200), _correlated_series(11, 500))
    return CommissionedGuard(guard, commission_points=50)


def test_commissioning_points_are_unknown_not_normal(commissioned: CommissionedGuard) -> None:
    result = commissioned.score(_correlated_series(12, 200))
    available_idx = np.flatnonzero(result.available)
    assert (result.status[available_idx[:50]] == "unknown").all()
    assert (result.status[available_idx[50:]] != "unknown").all()
    assert commissioned.last_threshold_ is not None


def test_shifted_regime_with_fault_segment_is_detected(commissioned: CommissionedGuard) -> None:
    observations = _correlated_series(13, 700) + 50.0
    observations[400:500, 1] += 20.0
    labels = np.zeros(len(observations), dtype=bool)
    labels[400:500] = True
    result = commissioned.score(observations)
    scored = result.available.copy()
    scored[:60] = False
    normal = scored & ~labels
    fault = scored & labels
    assert (result.status[normal] == "alert").mean() < 0.05
    assert (result.status[fault] == "alert").mean() > 0.5


def test_run_shorter_than_commissioning_is_all_unknown(commissioned: CommissionedGuard) -> None:
    result = commissioned.score(_correlated_series(14, 40))
    assert (result.status == "unknown").all()
    assert commissioned.last_threshold_ is None


def test_future_changes_do_not_change_past_statuses(commissioned: CommissionedGuard) -> None:
    observations = _correlated_series(15, 200)
    changed = observations.copy()
    changed[101:] += 1000
    first = commissioned.score(observations)
    second = commissioned.score(changed)
    assert np.array_equal(first.status[:101], second.status[:101])
    np.testing.assert_allclose(first.fusion[:101], second.fusion[:101], equal_nan=True)


def test_unfitted_guard_and_bad_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="fitted"):
        CommissionedGuard(TemporalGuard())
    guard = TemporalGuard().fit(_correlated_series(16, 200), _correlated_series(17, 100))
    with pytest.raises(ValueError, match="commission_points"):
        CommissionedGuard(guard, commission_points=1)
    with pytest.raises(ValueError, match="quantile"):
        CommissionedGuard(guard, quantile=1.0)
