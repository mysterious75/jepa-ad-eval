"""Dataset-audit checks: do not invent condition labels or hide bad inputs."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.audit_skab_context import audit_dataset, reference_overlap, summarize_frame


def test_labelled_run_reports_anomaly_and_changepoint_separately() -> None:
    frame = pd.DataFrame({
        "datetime": pd.date_range("2020-01-01", periods=5, freq="s").astype(str),
        "Current": [1, 1, 2, 3, 3],
        "anomaly": [0, 0, 1, 1, 0],
        "changepoint": [0, 0, 1, 0, 0],
    })
    result = summarize_frame(frame)
    assert result["sensor_columns"] == ["Current"]
    assert result["anomaly"]["positive_rows"] == 2
    assert result["anomaly"]["events"] == 1
    assert result["anomaly"]["normal_prefix_rows"] == 2
    assert result["changepoint"]["positive_rows"] == 1
    assert result["condition_label_columns"] == []
    assert result["first_timestamp"] == "2020-01-01T00:00:00"


def test_normal_reference_without_labels_is_not_silently_given_labels() -> None:
    frame = pd.DataFrame({"datetime": ["2020-01-01", "2020-01-02"], "Current": [1, 2]})
    result = summarize_frame(frame)
    assert result["anomaly"] is None
    assert result["changepoint"] is None


def test_invalid_binary_labels_are_rejected() -> None:
    frame = pd.DataFrame({"datetime": ["2020-01-01"], "Current": [1], "anomaly": [2]})
    with pytest.raises(ValueError, match="binary"):
        summarize_frame(frame)


def test_reference_overlap_counts_identical_rows_and_labelled_faults() -> None:
    reference = pd.DataFrame({
        "datetime": ["2020-01-01 00:00:00", "2020-01-01 00:00:01", "2020-01-01 00:00:02"],
        "Current": [10, 11, 12],
        "operating_mode": ["normal", "normal", "normal"],
    })
    run = pd.DataFrame({
        "datetime": ["2020-01-01 00:00:01", "2020-01-01 00:00:02", "2020-01-01 00:00:03"],
        "Current": [11, 99, 13],
        "anomaly": [0, 1, 1],
    })
    result = reference_overlap(reference, run)
    assert result["overlapping_timestamps"] == 2
    assert result["matching_sensor_rows"] == 1
    assert result["overlapping_anomaly_rows"] == 1
    assert result["matching_anomaly_rows"] == 0


def test_dataset_audit_lists_unlabelled_reference_and_fault_runs(tmp_path) -> None:
    for name in ("anomaly-free", "valve1", "valve2", "other"):
        (tmp_path / name).mkdir()
    reference = pd.DataFrame({"datetime": ["2020-01-01", "2020-01-02"], "Current": [1, 2]})
    reference.to_csv(tmp_path / "anomaly-free" / "anomaly-free.csv", sep=";", index=False)
    run = reference.assign(anomaly=[0, 1], changepoint=[0, 1])
    for name in ("valve1", "valve2", "other"):
        run.to_csv(tmp_path / name / "0.csv", sep=";", index=False)
    result = audit_dataset(tmp_path)
    assert result["fault_run_count"] == 3
    assert result["reference"]["anomaly"] is None
    assert result["categories"]["valve2"]["runs"] == 1
    assert result["categories"]["valve2"]["anomaly_events"] == 1
    assert result["categories"]["valve2"]["missing_anomaly_labels"] == 0
    assert result["categories"]["valve2"]["gaps_over_two_seconds"] == 1
    assert result["categories"]["valve2"]["first_timestamp"] == "2020-01-01T00:00:00"
    assert result["categories"]["valve2"]["last_timestamp"] == "2020-01-02T00:00:00"
    assert result["explicit_condition_labels_found"] is False
    assert result["runs_not_after_reference"] == ["valve1/0.csv", "valve2/0.csv", "other/0.csv"]
