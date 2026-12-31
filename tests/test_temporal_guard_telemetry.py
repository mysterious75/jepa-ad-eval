"""Tests for inclusive, bounded spacecraft anomaly interval conversion."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.temporal_guard_telemetry import intervals_to_labels, select_unambiguous_records


def test_spacecraft_labels_include_both_interval_endpoints() -> None:
    labels = intervals_to_labels(7, [[1, 2], [4, 4]])
    np.testing.assert_array_equal(labels, [0, 1, 1, 0, 1, 0, 0])


@pytest.mark.parametrize("intervals", [[[-1, 1]], [[2, 1]], [[1, 7]], [[1.5, 2]]])
def test_spacecraft_labels_reject_invalid_intervals(intervals) -> None:
    with pytest.raises(ValueError):
        intervals_to_labels(7, intervals)


def test_duplicate_channel_metadata_is_excluded_not_silently_merged() -> None:
    records = [
        {"chan_id": "P-2", "anomaly_sequences": "[[1, 3]]"},
        {"chan_id": "A-1", "anomaly_sequences": "[[2, 4]]"},
        {"chan_id": "P-2", "anomaly_sequences": "[[1, 5]]"},
    ]
    selected, excluded = select_unambiguous_records(records)
    assert [record["chan_id"] for record in selected] == ["A-1"]
    assert excluded == ["P-2"]
