"""Shift-robust TemporalGuard variant using a causal trailing baseline.

The standard ``TemporalGuard`` measures deviations from fixed reference
statistics. If a new run starts in a different operating regime (a constant
level shift on some sensors), every point can alert forever. This variant
instead centres each sensor by the median of its own recent past (excluding
the current observation), then applies the same level/change/forecast
components in that locally centred space.

Properties and limits, stated plainly:

- Causal: the centre at time ``t`` uses only observations before ``t``.
- A constant level shift is absorbed once enough shifted history exists;
  the first ``min_history`` points are ``unknown``.
- A fault that persists longer than ``baseline_window`` points is gradually
  absorbed into the baseline. Window choice trades shift adaptation against
  sustained-fault sensitivity; it is not a safety guarantee.
- Missing values inside the baseline window are skipped by the median, but
  a missing current or previous observation still yields ``unknown``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.detectors.temporal_guard import TemporalGuard


class AdaptiveTemporalGuard(TemporalGuard):
    """TemporalGuard scored against a trailing-median baseline."""

    def __init__(
        self,
        *args,
        baseline_window: int = 512,
        min_history: int = 32,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(baseline_window, int) or baseline_window < 2:
            raise ValueError("baseline_window must be an integer of at least 2")
        if not isinstance(min_history, int) or not 1 <= min_history <= baseline_window:
            raise ValueError("min_history must be between 1 and baseline_window")
        self.baseline_window = baseline_window
        self.min_history = min_history

    def _transform(self, observations: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(observations, dtype=float))
        past_median = (
            frame.rolling(self.baseline_window, min_periods=self.min_history)
            .median()
            .shift(1)
            .to_numpy()
        )
        return (observations - past_median) / self.scale_
