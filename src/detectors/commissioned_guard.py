"""Run-local commissioning for a fitted TemporalGuard.

Motivation: reference-calibrated thresholds assume the incoming run shares
the reference operating regime. When a run instead starts in a different
but stable regime, within-run score ranking can remain informative while
the reference threshold alerts on nearly every point. Commissioning sets
the threshold from the run's own initial segment.

Explicit assumption: the first ``commission_points`` available observations
of the run are normal. Those points are reported as ``unknown`` (never as
normal), and no decision is made until enough commissioning points exist.
If a run starts inside a fault, the threshold is contaminated and this
module cannot detect that from scores alone. No labels are used.
"""
from __future__ import annotations

import numpy as np

from src.detectors.temporal_guard import GuardScores, TemporalGuard


class CommissionedGuard:
    """Wrap a fitted TemporalGuard with input-run threshold commissioning."""

    def __init__(
        self,
        guard: TemporalGuard,
        commission_points: int = 200,
        quantile: float = 0.995,
    ) -> None:
        if not hasattr(guard, "thresholds_"):
            raise ValueError("guard must be fitted before commissioning")
        if not isinstance(commission_points, int) or commission_points < 2:
            raise ValueError("commission_points must be an integer of at least 2")
        if not 0 < quantile < 1:
            raise ValueError("quantile must be in (0, 1)")
        self.guard = guard
        self.commission_points = commission_points
        self.quantile = float(quantile)
        self.last_threshold_: float | None = None

    def score(self, observations: np.ndarray) -> GuardScores:
        """Score a run; commissioning points are ``unknown``, never normal."""
        raw = self.guard.score(observations)
        status = np.full(len(raw.status), "unknown", dtype="<U7")
        available_idx = np.flatnonzero(raw.available)
        self.last_threshold_ = None
        if len(available_idx) > self.commission_points:
            warmup = available_idx[: self.commission_points]
            threshold = float(
                np.quantile(raw.fusion[warmup], self.quantile, method="higher")
            )
            self.last_threshold_ = threshold
            rest = available_idx[self.commission_points :]
            status[rest] = np.where(raw.fusion[rest] > threshold, "alert", "normal")
        return GuardScores(
            level=raw.level,
            persistence=raw.persistence,
            forecast=raw.forecast,
            fusion=raw.fusion,
            available=raw.available,
            status=status,
            top_sensor=raw.top_sensor,
        )
