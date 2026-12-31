"""Tests for the post-hoc, past-only alert persistence comparison."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.temporal_guard_alerts import (
    alert_timeline,
    evaluate_unit,
    event_active_coverage,
    notification_flags,
    summarize_units,
)
from scripts.temporal_guard_smd import event_summary


def test_three_hits_do_not_look_ahead_or_bridge_missing_data() -> None:
    scores = np.array([0, 2, 2, 2, 0, np.nan, 2, 2, 0, 2, 2, 2], dtype=float)
    flags = notification_flags(scores, threshold=1, consecutive_hits=3)
    np.testing.assert_array_equal(np.flatnonzero(flags), [3, 11])
    prefix_flags = notification_flags(scores[:10], threshold=1, consecutive_hits=3)
    np.testing.assert_array_equal(flags[:10], prefix_flags)


def test_notification_flags_validate_the_threshold_and_hits() -> None:
    with pytest.raises(ValueError):
        notification_flags(np.ones(3), threshold=np.nan, consecutive_hits=1)
    with pytest.raises(ValueError):
        notification_flags(np.ones(3), threshold=1, consecutive_hits=0)


def test_notification_threshold_matches_strict_temporal_guard_alert() -> None:
    scores = np.array([0, 1, 1, 1, 0, 2, 2, 2], dtype=float)
    flags = notification_flags(scores, threshold=1, consecutive_hits=3)
    np.testing.assert_array_equal(np.flatnonzero(flags), [7])


def test_timeline_keeps_existing_alert_latched_across_unknown_data() -> None:
    scores = np.array([0, 2, 2, np.nan, 2, 0, 2, 2, 0], dtype=float)
    fired, active, available = alert_timeline(scores, threshold=1, consecutive_hits=1)
    np.testing.assert_array_equal(np.flatnonzero(fired), [1, 6])
    np.testing.assert_array_equal(active, [0, 1, 1, 0, 1, 0, 1, 1, 0])
    assert not available[3]
    np.testing.assert_array_equal(
        alert_timeline(scores[:5], threshold=1, consecutive_hits=1)[1], active[:5]
    )


def test_three_hit_timeline_becomes_active_only_after_third_hit() -> None:
    scores = np.array([2, 2, 2, 2, 0], dtype=float)
    fired, active, available = alert_timeline(scores, threshold=1, consecutive_hits=3)
    np.testing.assert_array_equal(fired, [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(active, [0, 0, 1, 1, 0])
    assert available.all()


def test_event_coverage_counts_alert_already_active_at_onset() -> None:
    scores = np.array([0, 2, 2, 2, 2, 0], dtype=float)
    labels = np.array([0, 0, 0, 1, 1, 0])
    fired, active, available = alert_timeline(scores, threshold=1, consecutive_hits=1)
    assert event_summary(labels, fired, available, horizon=2)["detected_events"] == 0
    coverage = event_active_coverage(labels, active, available)
    assert coverage["events"] == 1
    assert coverage["active_at_onset"] == 1
    assert coverage["covered_during"] == 1
    assert coverage["delays"] == [0]


def test_event_with_only_unknown_points_is_not_reported_as_covered() -> None:
    labels = np.array([0, 1, 1, 0])
    coverage = event_active_coverage(
        labels, np.array([False, False, False, False]), np.array([True, False, False, True])
    )
    assert coverage["events"] == 1
    assert coverage["events_entirely_unknown"] == 1
    assert coverage["covered_during"] == 0


def test_unit_summary_reports_preexisting_alert_as_active_coverage() -> None:
    train = np.random.default_rng(2).normal(size=(600, 2))
    test = np.zeros((30, 2))
    test[10:15] = 50
    labels = np.zeros(30, dtype=int)
    labels[12:15] = 1
    result = evaluate_unit(train, test, labels, horizon=5)
    assert result["hits1"]["events"]["detected_events"] == 0
    assert result["hits1"]["active_coverage"]["active_at_onset"] == 1
    assert result["hits3"]["active_coverage"]["covered_during"] == 1
    summary = summarize_units({"synthetic": result})
    assert summary["hits1"]["events_active_during"] == 1
    assert summary["hits1"]["mean_normal_active_per_1000"] > 0
