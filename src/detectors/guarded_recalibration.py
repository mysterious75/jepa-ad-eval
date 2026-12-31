"""Exploratory, label-free guards for rolling anomaly-score calibration.

The context gate is a reference-support heuristic, not a verified operating
mode classifier. Updating only accepted observations can still admit faults
and bias calibration. This module makes those choices measurable; it does not
claim guaranteed false-alarm control or safe deployment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.detectors.temporal_guard import _array_2d, _center_scale


@dataclass(frozen=True)
class GuardDecision:
    status: str
    threshold: float
    updated: bool


class GuardedQuantile:
    """Decide against prior scores, then update only on supported normal scores."""

    def __init__(self, calibration_scores, quantile: float = 0.995, window_size: int = 1000) -> None:
        scores = np.asarray(calibration_scores, dtype=float)
        if (scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all()
                or not 0 < quantile < 1 or not isinstance(window_size, int) or window_size < 2):
            raise ValueError("calibration scores, quantile, and window size must be valid")
        self.quantile = float(quantile)
        self.window_size = window_size
        self._scores = deque(scores[-window_size:].tolist(), maxlen=window_size)
        self.accepted_updates = 0

    @property
    def threshold(self) -> float:
        return float(np.quantile(np.asarray(self._scores), self.quantile, method="higher"))

    def step(self, score: float, *, context_supported: bool | None) -> GuardDecision:
        """Score the current point first; future points never affect this decision."""
        if context_supported is not None and not isinstance(context_supported, (bool, np.bool_)):
            raise ValueError("context_supported must be bool or None")
        score = float(score)
        threshold = self.threshold
        if not np.isfinite(score) or context_supported is None or not context_supported:
            return GuardDecision("unknown", threshold, False)
        if score > threshold:
            return GuardDecision("alert", threshold, False)
        self._scores.append(score)
        self.accepted_updates += 1
        return GuardDecision("normal", threshold, True)


class ContextSupportGate:
    """Nearest-reference support check for measured context-like features."""

    def __init__(self, bank_size: int = 512, neighbors: int = 5,
                 quantile: float = 0.995, seed: int = 0) -> None:
        if (not isinstance(bank_size, int) or bank_size < 1
                or not isinstance(neighbors, int) or neighbors < 1 or not 0 < quantile < 1):
            raise ValueError("bank size, neighbors, and quantile must be valid")
        self.bank_size = bank_size
        self.neighbors = neighbors
        self.quantile = float(quantile)
        self.seed = seed
        self._fitted = False

    def fit(self, reference: np.ndarray, calibration: np.ndarray) -> "ContextSupportGate":
        reference = _array_2d(reference, "reference context", min_rows=2)
        calibration = _array_2d(calibration, "calibration context", min_rows=1)
        if reference.shape[1] != calibration.shape[1]:
            raise ValueError("reference and calibration context feature counts must match")
        if not np.isfinite(reference).all() or not np.isfinite(calibration).all():
            raise ValueError("reference and calibration context must be finite")
        self._fitted = False
        self.n_features_ = reference.shape[1]
        self.center_, self.scale_ = _center_scale(reference)
        normalized = (reference - self.center_) / self.scale_
        count = min(self.bank_size, len(reference))
        indices = np.random.default_rng(self.seed).choice(len(reference), count, replace=False)
        self.model_ = NearestNeighbors(n_neighbors=min(self.neighbors, count), algorithm="brute")
        self.model_.fit(normalized[indices])
        distances, _ = self.model_.kneighbors((calibration - self.center_) / self.scale_)
        self.threshold_ = float(np.quantile(distances.mean(axis=1), self.quantile, method="higher"))
        self._fitted = True
        return self

    def evaluate(self, context: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("fit must be called before context evaluation")
        context = _array_2d(context, "context")
        if context.shape[1] != self.n_features_:
            raise ValueError("context feature count differs from fitted gate")
        available = np.isfinite(context).all(axis=1)
        distances = np.full(len(context), np.nan)
        if available.any():
            normalized = (context[available] - self.center_) / self.scale_
            nearest, _ = self.model_.kneighbors(normalized)
            distances[available] = nearest.mean(axis=1)
        supported = available & (distances <= self.threshold_)
        return supported, available, distances
