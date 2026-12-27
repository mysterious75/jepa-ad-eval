import numpy as np

from src.evaluation.metrics import (
    detection_delay,
    false_alerts,
    f1_at_threshold,
    point_adjusted_f1,
)


def test_detection_delay_from_onset_to_first_alarm():
    result = detection_delay(
        np.array([1, 1, 1, 1, 1]),
        np.array([1, 2, 3, 4, 5]),
        np.array([100, 80, 50, 30, 10]),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0]),
        threshold=0.5,
        anomaly_rul=60,
    )
    assert result["engines_detected"] == 1
    assert result["median_detection_delay"] == 1.0
    assert result["median_rul_at_first_alarm"] == 30.0


def test_false_alerts_per_engine_and_day():
    result = false_alerts(
        np.array([200, 180, 160, 140, 120]),
        np.array([1.0, 0.0, 1.0, 0.0, 0.0]),
        threshold=0.5,
        healthy_rul=125,
        n_engines=1,
        end_cycle=np.array([1, 2, 3, 4, 5]),
        cycles_per_day=2.0,
    )
    assert result["hits_on_normal"] == 2
    assert result["per_engine"] == 2.0
    assert result["per_day"] == 0.8


def test_point_adjusted_f1_rewards_segment_detection():
    y = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.0, 0.8, 0.0, 0.1])
    raw = f1_at_threshold(y, scores, 0.5)
    adjusted = point_adjusted_f1(y, scores, 0.5)
    assert raw < 1.0
    assert adjusted == 1.0
