"""Behavioral tests for time-respecting sensor anomaly scoring."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.temporal_guard_smd import (
    event_summary,
    paired_machine_bootstrap,
    run_benchmark,
    upcoming_event_labels,
)
from src.detectors.temporal_guard import TemporalGuard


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
def guard() -> TemporalGuard:
    train = _correlated_series(10, 1200)
    calibration = _correlated_series(11, 500)
    return TemporalGuard().fit(train, calibration)


def test_scores_do_not_change_when_future_input_changes(guard: TemporalGuard) -> None:
    observations = _correlated_series(12, 80)
    changed_future = observations.copy()
    changed_future[41:] += 1000
    original = guard.score(observations)
    changed = guard.score(changed_future)
    prefix = guard.score(observations[:41])
    np.testing.assert_allclose(original.fusion[:41], changed.fusion[:41], equal_nan=True)
    np.testing.assert_allclose(original.fusion[:41], prefix.fusion, equal_nan=True)
    assert np.array_equal(original.status[:41], changed.status[:41])


def test_missing_sensor_produces_unknown_not_normal(guard: TemporalGuard) -> None:
    observations = _correlated_series(13, 20)
    observations[8, 1] = np.nan
    result = guard.score(observations)
    assert result.status[0] == "unknown"
    assert result.status[8] == "unknown"
    assert result.status[9] == "unknown"
    assert not result.available[8] and not result.available[9]
    assert np.isnan(result.fusion[8]) and np.isnan(result.fusion[9])
    assert result.available[10]


def test_prediction_detects_broken_relationship_without_level_shift(guard: TemporalGuard) -> None:
    observations = _correlated_series(14, 1000, broken_after=500)
    labels = np.arange(len(observations)) >= 500
    result = guard.score(observations)
    assert roc_auc_score(labels[result.available], result.forecast[result.available]) > 0.8
    assert roc_auc_score(labels[result.available], result.level[result.available]) < 0.65


def test_fit_requires_finite_separate_chronological_inputs() -> None:
    train = _correlated_series(20, 100)
    calibration = _correlated_series(21, 30)
    train[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        TemporalGuard().fit(train, calibration)
    with pytest.raises(ValueError, match="feature"):
        TemporalGuard().fit(calibration, calibration[:, :1])


def test_score_requires_fit_and_matching_features(guard: TemporalGuard) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        TemporalGuard().score(np.ones((3, 2)))
    with pytest.raises(ValueError, match="feature"):
        guard.score(np.ones((3, 3)))


def test_future_labels_exclude_current_anomalies_and_incomplete_horizon() -> None:
    labels = np.array([0, 0, 0, 1, 1, 0, 0])
    future, eligible = upcoming_event_labels(labels, horizon=2)
    np.testing.assert_array_equal(eligible, [True, True, True, False, False, False, False])
    np.testing.assert_array_equal(future[eligible], [0, 1, 1])


def test_event_metrics_distinguish_warning_before_onset_from_detection() -> None:
    labels = np.array([0, 0, 0, 1, 1, 0, 0, 0, 1, 1])
    alerts = np.array([0, 1, 0, 0, 0, 0, 0, 0, 1, 0], dtype=bool)
    available = np.ones(len(labels), dtype=bool)
    result = event_summary(labels, alerts, available, horizon=2)
    assert result["events"] == 2
    assert result["detected_events"] == 1
    assert result["early_warned_events"] == 1
    assert result["lead_observations"] == [2]


def test_benchmark_uses_same_calibration_for_clean_and_missing_data(tmp_path) -> None:
    data = tmp_path / "smd"
    for name in ("train", "test", "test_label"):
        (data / name).mkdir(parents=True)
    train = _correlated_series(30, 600)
    test = _correlated_series(31, 300, broken_after=150)
    labels = np.zeros(300, dtype=int)
    labels[150:200] = 1
    np.savetxt(data / "train" / "machine.txt", train, delimiter=",")
    np.savetxt(data / "test" / "machine.txt", test, delimiter=",")
    np.savetxt(data / "test_label" / "machine.txt", labels, delimiter=",")

    result = run_benchmark(data, ["machine"], horizon=20, seed=0)

    assert result["machine_count"] == 1
    assert result["protocol"]["test_labels_used_for_selection"] is False
    machine = result["per_machine"]["machine"]
    assert machine["missing_1pct_rows"]["available"] < machine["clean"]["available"]
    assert machine["clean"]["point_positive_fraction"] == pytest.approx(50 / 299)
    assert 0 < machine["clean"]["future_positive_fraction"] < 1
    for method in ("level", "persistence", "forecast", "fusion"):
        assert (machine["clean"]["methods"][method]["threshold"]
                == machine["missing_1pct_rows"]["methods"][method]["threshold"])
        assert machine["clean"]["methods"][method]["events"]["events"] == 1


def test_paired_bootstrap_resamples_whole_machine_differences() -> None:
    result = paired_machine_bootstrap([0.9, 0.8, 0.7], [0.8, 0.7, 0.6], iterations=100, seed=0)
    assert result["machines"] == 3
    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["ci95"] == pytest.approx([0.1, 0.1])
    assert result["positive"] == 3
    with pytest.raises(ValueError):
        paired_machine_bootstrap([0.9], [0.1, 0.2])


def test_demo_reports_an_alert_and_missing_input_as_unknown(capsys) -> None:
    import json
    from scripts.temporal_guard_demo import main

    main()
    output = json.loads(capsys.readouterr().out)
    assert output["rows"]["40"]["status"] == "alert"
    assert output["rows"]["70"]["status"] == "unknown"
    assert output["rows"]["71"]["status"] == "unknown"
    assert output["rows"]["72"]["status"] != "unknown"
