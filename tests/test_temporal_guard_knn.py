"""Checks for the post-hoc, past-pair kNN comparison baseline."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.temporal_guard_knn import PastPairKNN


def test_past_pair_knn_uses_no_later_points_and_marks_missing_unknown() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(size=(200, 3))
    calibration = rng.normal(size=(100, 3))
    observations = rng.normal(size=(40, 3))
    detector = PastPairKNN().fit(train, calibration)
    original, available = detector.score(observations)
    changed = observations.copy()
    changed[25:] += 100
    rescored, _ = detector.score(changed)
    np.testing.assert_allclose(original[:25], rescored[:25], equal_nan=True)
    changed = observations.copy()
    changed[10, 1] = np.nan
    missing, available = detector.score(changed)
    assert not available[0] and not available[10] and not available[11]
    assert np.isnan(missing[10]) and np.isnan(missing[11])
    assert available[12]


def test_past_pair_knn_calibrates_from_a_separate_sequence() -> None:
    rng = np.random.default_rng(1)
    train = rng.normal(size=(200, 2))
    calibration = rng.normal(size=(100, 2))
    detector = PastPairKNN(bank_size=40, neighbors=5).fit(train, calibration)
    scores, available = detector.score(calibration)
    assert detector.bank_count_ == 40
    assert detector.threshold_ == pytest.approx(np.quantile(scores[available], 0.995, method="higher"))
