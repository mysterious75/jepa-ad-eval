"""Past-only, calibrated multivariate sensor anomaly scores.

TemporalGuard is an exploratory combination of simple established techniques,
not a JEPA model or a claim of a novel algorithm. A score at time t uses the
current and previous observations, with no look-ahead. Non-finite input causes
an explicit unknown status rather than an imputed normal result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GuardScores:
    """Per-observation scores; the first and unavailable points are NaN."""

    level: np.ndarray
    persistence: np.ndarray
    forecast: np.ndarray
    fusion: np.ndarray
    available: np.ndarray
    status: np.ndarray
    top_sensor: np.ndarray


def _array_2d(values: np.ndarray, name: str, min_rows: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < 1:
        raise ValueError(f"{name} must have at least {min_rows} rows and one feature")
    return arr


def _center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - center), axis=0)
    std = np.std(values, axis=0)
    scale = np.where(mad > 1e-8, mad, np.where(std > 1e-8, std, 1.0))
    return center, scale


def _top_mean(values: np.ndarray, fraction: float) -> np.ndarray:
    count = max(1, int(np.ceil(values.shape[1] * fraction)))
    return np.partition(values, values.shape[1] - count, axis=1)[:, -count:].mean(axis=1)


class TemporalGuard:
    """Fit on reference data, calibrate separately, then score new sequences.

    Fitted parameters and thresholds never use labels or incoming test data.
    The caller is responsible for ensuring reference and calibration sequences
    precede the scored sequence and are appropriate as normal references.
    """

    def __init__(
        self,
        ridge: float = 0.1,
        top_fraction: float = 0.2,
        normalization_quantile: float = 0.95,
        threshold_quantile: float = 0.995,
    ) -> None:
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if not 0 < top_fraction <= 1:
            raise ValueError("top_fraction must be in (0, 1]")
        if not 0 < normalization_quantile < 1 or not 0 < threshold_quantile < 1:
            raise ValueError("quantiles must be in (0, 1)")
        self.ridge = float(ridge)
        self.top_fraction = float(top_fraction)
        self.normalization_quantile = float(normalization_quantile)
        self.threshold_quantile = float(threshold_quantile)
        self._fitted = False

    def _transform(self, observations: np.ndarray) -> np.ndarray:
        """Map raw observations to the space where components are computed."""
        return (observations - self.center_) / self.scale_

    def fit(self, reference: np.ndarray, calibration: np.ndarray) -> "TemporalGuard":
        """Fit on one sequence and calibrate on a separate, later sequence."""
        reference = _array_2d(reference, "reference", min_rows=3)
        calibration = _array_2d(calibration, "calibration", min_rows=2)
        if reference.shape[1] != calibration.shape[1]:
            raise ValueError("reference and calibration feature counts must match")
        if not np.isfinite(reference).all() or not np.isfinite(calibration).all():
            raise ValueError("reference and calibration must contain only finite values")

        self._fitted = False
        self.n_features_ = reference.shape[1]
        self.center_, self.scale_ = _center_scale(reference)
        z = self._transform(reference)
        pairs = np.isfinite(z[1:]).all(axis=1) & np.isfinite(z[:-1]).all(axis=1)
        previous, current = z[:-1][pairs], z[1:][pairs]
        if len(previous) < 2:
            raise ValueError("reference has too few usable consecutive observations")
        design = np.column_stack((previous, np.ones(len(previous))))
        gram = design.T @ design / len(design)
        penalty = np.eye(design.shape[1]) * self.ridge
        penalty[-1, -1] = 0.0
        self.coef_ = np.linalg.solve(gram + penalty, design.T @ current / len(design))
        prediction_error = current - design @ self.coef_
        self.error_center_, self.error_scale_ = _center_scale(prediction_error)
        self.change_center_, self.change_scale_ = _center_scale(current - previous)

        self._fitted = True
        raw = self._raw_scores(calibration)
        valid = raw["available"]
        if not valid.any():
            self._fitted = False
            raise ValueError("calibration has no consecutive available observations")
        self.component_scales_ = {
            name: max(float(np.quantile(raw[name][valid], self.normalization_quantile)), 1e-8)
            for name in ("level", "forecast")
        }
        fusion = np.maximum(
            raw["level"][valid] / self.component_scales_["level"],
            raw["forecast"][valid] / self.component_scales_["forecast"],
        )
        self.thresholds_ = {
            name: float(np.quantile(raw[name][valid], self.threshold_quantile, method="higher"))
            for name in ("level", "persistence", "forecast")
        }
        self.thresholds_["fusion"] = float(
            np.quantile(fusion, self.threshold_quantile, method="higher")
        )
        return self

    def _raw_scores(self, observations: np.ndarray) -> dict[str, np.ndarray]:
        n = len(observations)
        transformed = self._transform(observations)
        available = np.zeros(n, dtype=bool)
        if n > 1:
            finite = np.isfinite(transformed).all(axis=1)
            available[1:] = finite[1:] & finite[:-1]
        indices = np.flatnonzero(available)
        output = {
            "available": available,
            "level": np.full(n, np.nan),
            "persistence": np.full(n, np.nan),
            "forecast": np.full(n, np.nan),
            "level_sensor": np.full((n, self.n_features_), np.nan),
            "forecast_sensor": np.full((n, self.n_features_), np.nan),
        }
        if not len(indices):
            return output

        previous = transformed[indices - 1]
        current = transformed[indices]
        design = np.column_stack((previous, np.ones(len(previous))))
        level_sensor = np.abs(current)
        change_sensor = np.abs((current - previous - self.change_center_) / self.change_scale_)
        error_sensor = np.abs((current - design @ self.coef_ - self.error_center_) / self.error_scale_)
        output["level"][indices] = _top_mean(level_sensor, self.top_fraction)
        output["persistence"][indices] = _top_mean(change_sensor, self.top_fraction)
        output["forecast"][indices] = _top_mean(error_sensor, self.top_fraction)
        output["level_sensor"][indices] = level_sensor
        output["forecast_sensor"][indices] = error_sensor
        return output

    def score(self, observations: np.ndarray) -> GuardScores:
        """Return current-point anomaly scores and explicit unknown statuses.

        A forecast error at t is available only after observing x[t]. It is a
        detection score, not by itself a forecast of a future failure.
        """
        if not self._fitted:
            raise RuntimeError("fit must be called before scoring")
        observations = _array_2d(observations, "observations")
        if observations.shape[1] != self.n_features_:
            raise ValueError("observation feature count differs from fitted model")
        raw = self._raw_scores(observations)
        available = raw["available"]
        fusion = np.full(len(observations), np.nan)
        level_part = raw["level"][available] / self.component_scales_["level"]
        forecast_part = raw["forecast"][available] / self.component_scales_["forecast"]
        fusion[available] = np.maximum(level_part, forecast_part)
        status = np.full(len(observations), "unknown", dtype="<U7")
        status[available] = "normal"
        status[available & (fusion > self.thresholds_["fusion"])] = "alert"
        top_sensor = np.full(len(observations), -1, dtype=int)
        indices = np.flatnonzero(available)
        if len(indices):
            use_forecast = forecast_part > level_part
            level_top = np.argmax(raw["level_sensor"][indices], axis=1)
            forecast_top = np.argmax(raw["forecast_sensor"][indices], axis=1)
            top_sensor[indices] = np.where(use_forecast, forecast_top, level_top)
        return GuardScores(
            level=raw["level"], persistence=raw["persistence"],
            forecast=raw["forecast"], fusion=fusion, available=available,
            status=status, top_sensor=top_sensor,
        )
