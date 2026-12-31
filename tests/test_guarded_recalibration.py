"""Behavioral checks for label-free, sequential guarded calibration."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_guarded_skab import (
    SENSORS,
    _load_data,
    _verify_checkout,
    _w1_factory,
    check_w1_causality,
    evaluate_statuses,
    run_comparison,
    score_policies,
    summarize_runs,
    valid_score_mask,
)
from src.detectors.guarded_recalibration import ContextSupportGate, GuardedQuantile


def test_alert_and_unsupported_context_do_not_update_reference_scores() -> None:
    calibrator = GuardedQuantile([1, 2, 3, 4], quantile=0.75, window_size=4)
    original_threshold = calibrator.threshold
    alert = calibrator.step(100, context_supported=True)
    unknown = calibrator.step(2, context_supported=False)
    assert alert.status == "alert" and not alert.updated
    assert unknown.status == "unknown" and not unknown.updated
    assert calibrator.threshold == original_threshold
    assert calibrator.accepted_updates == 0


def test_normal_score_updates_only_after_current_decision() -> None:
    calibrator = GuardedQuantile([1, 2, 3, 4], quantile=0.75, window_size=4)
    prior_threshold = calibrator.threshold
    decision = calibrator.step(2, context_supported=True)
    assert decision.status == "normal" and decision.updated
    assert decision.threshold == prior_threshold
    assert calibrator.accepted_updates == 1


def test_nonfinite_and_missing_context_are_unknown_not_normal() -> None:
    calibrator = GuardedQuantile([1, 2, 3, 4], quantile=0.75, window_size=4)
    assert calibrator.step(np.nan, context_supported=True).status == "unknown"
    assert calibrator.step(1, context_supported=None).status == "unknown"
    assert calibrator.accepted_updates == 0
    with pytest.raises(ValueError, match="context"):
        calibrator.step(1, context_supported="yes")


def test_guarded_decisions_are_identical_until_future_streams_diverge() -> None:
    prefix = [(2, True), (3, True), (100, True), (2, False)]
    def run(stream):
        calibrator = GuardedQuantile([1, 2, 3, 4], quantile=0.75, window_size=4)
        return [calibrator.step(score, context_supported=context) for score, context in stream]
    assert run(prefix + [(1, True)])[:len(prefix)] == run(prefix + [(1000, True)])[:len(prefix)]


def test_context_support_marks_unseen_and_missing_as_unavailable_for_updates() -> None:
    rng = np.random.default_rng(0)
    gate = ContextSupportGate(bank_size=100, neighbors=5).fit(
        rng.normal(size=(300, 2)), rng.normal(size=(200, 2))
    )
    supported, available, _ = gate.evaluate(np.array([[0.0, 0.0], [100.0, 100.0], [np.nan, 1.0]]))
    assert supported[0] and available[0]
    assert not supported[1] and available[1]
    assert not supported[2] and not available[2]


def test_unknown_during_a_fault_is_not_counted_as_an_alert_success() -> None:
    labels = np.array([0, 1, 1, 0])
    statuses = np.array(["unknown", "unknown", "alert", "normal"])
    metrics = evaluate_statuses(labels, statuses)
    assert metrics["anomaly_points"] == 2
    assert metrics["anomaly_alert_points"] == 1
    assert metrics["anomaly_point_recall"] == 0.5
    assert metrics["unknown_anomaly_points"] == 1
    assert metrics["events"] == 1
    assert metrics["events_alerted"] == 1
    assert metrics["events_with_unknown"] == 1


def test_gap_boundary_is_unknown_but_next_valid_observation_can_be_scored() -> None:
    timestamps = pd.to_datetime([
        "2020-01-01 00:00:00", "2020-01-01 00:00:01",
        "2020-01-01 00:00:05", "2020-01-01 00:00:06",
    ])
    result = valid_score_mask(timestamps, [False, True, True, True], [np.nan, 2, 3, 4])
    assert result.tolist() == [False, True, False, True]
    with pytest.raises(ValueError, match="strictly increasing"):
        valid_score_mask(timestamps[[0, 1, 1, 3]], [False, True, True, True], [np.nan, 2, 3, 4])


def test_all_policies_preserve_unknowns_and_use_the_same_available_scores() -> None:
    class FakeW1:
        def predict(self, scores):
            self.received = np.asarray(scores).copy()
            return np.where(self.received > 4, 0.001, 0.5)

    wrapper = FakeW1()
    result, updated = score_policies(
        np.array([np.nan, 2, 100, 3, 5]),
        np.array([False, True, False, True, True]),
        np.array([True, True, True, False, True]),
        np.array([1, 2, 3, 4]), wrapper,
    )
    assert wrapper.received.tolist() == [2, 3, 5]
    assert result["fixed"].tolist() == ["unknown", "normal", "unknown", "normal", "alert"]
    assert result["w1"].tolist() == ["unknown", "normal", "unknown", "normal", "alert"]
    assert result["guarded"].tolist() == ["unknown", "normal", "unknown", "unknown", "alert"]
    assert updated.tolist() == [False, True, False, False, False]


def test_metrics_reject_invalid_status_and_do_not_merge_events_across_runs() -> None:
    with pytest.raises(ValueError, match="status"):
        evaluate_statuses(np.array([0]), np.array(["maybe"]))
    first = evaluate_statuses(np.array([0, 1]), np.array(["alert", "unknown"]))
    second = evaluate_statuses(np.array([1]), np.array(["alert"]))
    total = summarize_runs([first, second])
    assert total["events"] == 2
    assert total["events_alerted"] == 1
    assert total["events_with_unknown"] == 1
    assert total["anomaly_points"] == 2
    assert total["anomaly_point_recall"] == 0.5
    assert total["normal_alerts_per_1000"] == 1000


def test_w1_causality_check_detects_future_dependent_predictions() -> None:
    class FutureDependentW1:
        def fit(self, scores):
            return self

        def predict(self, scores):
            scores = np.asarray(scores)
            return np.full(len(scores), 0.1 if scores[-1] > 0 else 0.9)

    with pytest.raises(ValueError, match="future"):
        check_w1_causality(FutureDependentW1, np.arange(30, dtype=float))


def test_w1_causality_check_rejects_batch_stream_disagreement() -> None:
    class BatchDependentW1:
        def fit(self, scores):
            return self

        def predict(self, scores):
            return np.full(len(scores), 0.5 if len(scores) > 1 else 0.8)

    with pytest.raises(ValueError, match="batch and sequential"):
        check_w1_causality(BatchDependentW1, np.arange(30, dtype=float))


def test_full_comparison_is_label_independent_and_keeps_gap_unknown(monkeypatch, tmp_path) -> None:
    class PastOnlyW1:
        def fit(self, scores):
            self.threshold = np.quantile(scores, 0.995, method="higher")

        def predict(self, scores):
            return np.where(np.asarray(scores) > self.threshold, 0.001, 0.5)

    rng = np.random.default_rng(19)
    reference = pd.DataFrame(rng.normal(size=(4000, len(SENSORS))), columns=SENSORS)
    reference.insert(0, "datetime", pd.date_range("2020-01-01", periods=len(reference), freq="s"))
    observations = pd.DataFrame(rng.normal(size=(6, len(SENSORS))), columns=SENSORS)
    observations.insert(0, "datetime", pd.to_datetime([
        "2020-01-02 00:00:00", "2020-01-02 00:00:01", "2020-01-02 00:00:02",
        "2020-01-02 00:00:07", "2020-01-02 00:00:08", "2020-01-02 00:00:09",
    ]))
    observations.loc[4, SENSORS[0]] = np.nan
    observations["anomaly"] = [0, 0, 1, 1, 1, 0]
    groups = {"valve1": {"0.csv": observations}, "valve2": {"0.csv": observations.copy()}}
    monkeypatch.setattr("scripts.evaluate_guarded_skab._load_data", lambda _: (reference, groups))
    first = run_comparison(tmp_path, PastOnlyW1)
    for runs in groups.values():
        runs["0.csv"]["anomaly"] = [1, 0, 0, 0, 1, 0]
    second = run_comparison(tmp_path, PastOnlyW1)
    for group in groups:
        before = first["groups"][group]["summary"]
        after = second["groups"][group]["summary"]
        for policy in ("fixed", "w1", "guarded"):
            assert before[policy]["unknown_points"] == after[policy]["unknown_points"]
            assert before[policy]["normal_alert_points"] + before[policy]["anomaly_alert_points"] == (
                after[policy]["normal_alert_points"] + after[policy]["anomaly_alert_points"]
            )
        # First point, post-gap point, missing-sensor point and its successor.
        assert before["fixed"]["unknown_points"] == 4
        assert before["w1"]["unknown_points"] == 4
        assert before["guarded"]["updates"] == after["guarded"]["updates"]


def test_data_preflight_rejects_test_reference_overlap(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("scripts.evaluate_guarded_skab._verify_checkout", lambda *_: None)
    data = tmp_path / "data"
    for folder in ("anomaly-free", "valve1", "valve2"):
        (data / folder).mkdir(parents=True)

    def frame(start, labelled):
        result = pd.DataFrame(np.ones((3, len(SENSORS))), columns=SENSORS)
        result.insert(0, "datetime", pd.date_range(start, periods=3, freq="s"))
        if labelled:
            result["anomaly"] = [0, 1, 1]
            result["changepoint"] = [0, 1, 0]
        return result

    frame("2020-01-01", False).to_csv(data / "anomaly-free" / "anomaly-free.csv", sep=";", index=False)
    for group, count, start in (("valve1", 16, "2020-01-02"), ("valve2", 4, "2020-01-03")):
        for index in range(count):
            frame(start, True).to_csv(data / group / f"{index}.csv", sep=";", index=False)
    reference, groups = _load_data(tmp_path)
    assert len(reference) == 3 and len(groups["valve1"]) == 16 and len(groups["valve2"]) == 4
    missing = frame("2020-01-02", True)
    missing.loc[1, SENSORS[0]] = np.nan
    missing.to_csv(data / "valve1" / "0.csv", sep=";", index=False)
    _, groups = _load_data(tmp_path)
    assert pd.isna(groups["valve1"]["0.csv"].loc[1, SENSORS[0]])
    frame("2020-01-01", True).to_csv(data / "valve1" / "0.csv", sep=";", index=False)
    with pytest.raises(ValueError, match="overlaps"):
        _load_data(tmp_path)


def test_checkout_verification_rejects_wrong_or_dirty_source(monkeypatch, tmp_path) -> None:
    replies = {"rev-parse": "expected-revision", "status": ""}
    def fake_run(command, **_kwargs):
        return SimpleNamespace(stdout=replies[command[3]])
    monkeypatch.setattr("scripts.evaluate_guarded_skab.subprocess.run", fake_run)
    assert _verify_checkout(tmp_path, "expected-revision") == "expected-revision"
    with pytest.raises(ValueError, match="clean tracked checkout"):
        _verify_checkout(tmp_path, "different-revision")
    replies["status"] = " M tsfm_public/toolkit/conformal.py"
    with pytest.raises(ValueError, match="clean tracked checkout"):
        _verify_checkout(tmp_path, "expected-revision")


def test_w1_factory_uses_pinned_source_and_effective_epoch_key(monkeypatch, tmp_path) -> None:
    captured = {}
    class Wrapper:
        def __init__(self, **kwargs):
            captured.update(kwargs)
    module = SimpleNamespace(
        __file__=str(tmp_path / "tsfm_public" / "toolkit" / "conformal.py"),
        AdaptiveWeightedConformalScoreWrapper=Wrapper,
    )
    monkeypatch.setattr("scripts.evaluate_guarded_skab._verify_checkout", lambda *_: None)
    monkeypatch.setattr("scripts.evaluate_guarded_skab.importlib.import_module", lambda _: module)
    monkeypatch.syspath_prepend(str(tmp_path))
    _w1_factory(tmp_path)()
    assert captured["window_size"] == 1000
    assert captured["false_alarm"] == 0.005
    assert captured["weighting_params"]["epochs"] == 1
    assert "n_epochs" not in captured["weighting_params"]
    assert captured["weighting_params"]["stride"] == 1
    module.__file__ = str(tmp_path.parent / "other_checkout" / "conformal.py")
    with pytest.raises(ValueError, match="not from the pinned checkout"):
        _w1_factory(tmp_path)
