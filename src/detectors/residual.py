"""Conditional-residual kNN detector (Night 8 winner of the physics screen).

Fit on healthy windows only: per-regime sensor means as a function of the
operating settings (nearest regime center), sensor standardization, and a
healthy residual bank. Score = mean euclidean distance to the k nearest bank
residuals. Inference is numpy-only (regime assignment by nearest stored
center; no sklearn at predict time).

Defaults: bank 100, k 20 (the config most folds selected), 6 regimes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ResidualDetector:
    def __init__(self, n_regimes: int = 6, bank_size: int = 100, k: int = 20):
        self.n_regimes = n_regimes
        self.bank_size = bank_size
        self.k = k

    def fit(self, sensors: np.ndarray, settings: np.ndarray) -> "ResidualDetector":
        from sklearn.cluster import KMeans

        sensors = np.asarray(sensors, np.float64)
        settings = np.asarray(settings, np.float64)
        self.sensor_mu = sensors.mean(0)
        self.sensor_sd = sensors.std(0) + 1e-12
        x = (sensors - self.sensor_mu) / self.sensor_sd
        km = KMeans(n_clusters=self.n_regimes, random_state=0, n_init=10).fit(settings)
        self.centers = km.cluster_centers_
        d_train = np.sqrt(((settings[:, None, :] - self.centers[None]) ** 2).sum(-1)).min(1)
        self.center_radius = float(np.quantile(d_train, 0.99)) + 1e-12
        self.regime_means = np.stack([
            x[km.labels_ == r].mean(0) if (km.labels_ == r).any() else x.mean(0)
            for r in range(self.n_regimes)])
        res = x - self.regime_means[self._regime(x, settings)]
        rng = np.random.default_rng(0)
        n = min(self.bank_size, len(res))
        self.bank = res[rng.choice(len(res), n, replace=False)]
        return self

    def _regime(self, x: np.ndarray, settings: np.ndarray) -> np.ndarray:
        d = ((settings[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def context_warning(self, settings: np.ndarray) -> dict:
        """Flag query settings outside the fitted operating envelope."""
        settings = np.asarray(settings, np.float64)
        d = np.sqrt(((settings[:, None, :] - self.centers[None]) ** 2).sum(-1)).min(1)
        frac = float((d > 3.0 * self.center_radius).mean())
        return {"out_of_hull_fraction": frac, "warn": frac > 0.05,
                "radius": self.center_radius}

    def residual(self, sensors: np.ndarray, settings: np.ndarray) -> np.ndarray:
        sensors = np.asarray(sensors, np.float64)
        settings = np.asarray(settings, np.float64)
        x = (sensors - self.sensor_mu) / self.sensor_sd
        return x - self.regime_means[self._regime(x, settings)]

    def predict_score(self, sensors: np.ndarray, settings: np.ndarray) -> np.ndarray:
        res = self.residual(sensors, settings)
        d2 = ((res ** 2).sum(1)[:, None] + (self.bank ** 2).sum(1)[None, :]
              - 2 * res @ self.bank.T)
        d = np.sqrt(np.maximum(d2, 0.0))
        kk = min(self.k, d.shape[1])
        part = np.partition(d, kk - 1, axis=1)[:, :kk]
        return part.mean(1)

    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "residual_detector.npz", sensor_mu=self.sensor_mu,
                 sensor_sd=self.sensor_sd, centers=self.centers,
                 regime_means=self.regime_means, bank=self.bank,
                 center_radius=np.array([self.center_radius]))
        (d / "residual_detector.json").write_text(json.dumps(
            {"n_regimes": self.n_regimes, "bank_size": int(len(self.bank)),
             "k": self.k}), encoding="utf-8")

    @classmethod
    def load(cls, directory) -> "ResidualDetector":
        d = Path(directory)
        cfg = json.loads((d / "residual_detector.json").read_text(encoding="utf-8"))
        obj = cls(**cfg)
        z = np.load(d / "residual_detector.npz")
        obj.sensor_mu, obj.sensor_sd = z["sensor_mu"], z["sensor_sd"]
        obj.centers, obj.regime_means, obj.bank = z["centers"], z["regime_means"], z["bank"]
        obj.center_radius = float(z["center_radius"][0])
        return obj
