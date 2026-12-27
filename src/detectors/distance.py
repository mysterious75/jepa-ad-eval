"""Packaged cheap detector: distance-to-healthy kNN with optional bank curation.

Numpy-only inference (no torch): fit on healthy training windows, score new windows
by their mean distance to the k nearest healthy references. Optional regime-aware
banks (score only against healthy windows of the same operating regime).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _distances(bank: np.ndarray, query: np.ndarray) -> np.ndarray:
    b2 = (bank ** 2).sum(1)[None, :]
    q2 = (query ** 2).sum(1)[:, None]
    return np.sqrt(np.maximum(q2 + b2 - 2 * query @ bank.T, 0.0))


class DistanceDetector:
    def __init__(self, bank_size: int | None = 500, k: int = 5, weighted: bool = False,
                 n_regimes: int = 6, regime_aware: bool = False, seed: int = 0):
        self.bank_size = bank_size
        self.k = k
        self.weighted = weighted
        self.n_regimes = n_regimes
        self.regime_aware = regime_aware
        self.seed = seed
        self.bank: np.ndarray | None = None
        self.bank_regime: np.ndarray | None = None
        self._centroids: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._mean: np.ndarray | None = None

    def fit(self, windows: np.ndarray, conditions: np.ndarray | None = None) -> "DistanceDetector":
        rng = np.random.default_rng(self.seed)
        x = np.asarray(windows, dtype=np.float64)
        self._mean = x.mean(axis=0)
        self._scale = x.std(axis=0) + 1e-9
        x = (x - self._mean) / self._scale
        idx = np.arange(len(x))
        if self.bank_size is not None and self.bank_size < len(x):
            idx = np.sort(rng.choice(len(x), self.bank_size, replace=False))
        self.bank = x[idx]
        if self.regime_aware and conditions is not None:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=self.n_regimes, random_state=0, n_init=10).fit(conditions)
            self._centroids = km.cluster_centers_
            self.bank_regime = km.labels_[idx]
        return self

    def score(self, windows: np.ndarray, conditions: np.ndarray | None = None) -> np.ndarray:
        if self.bank is None:
            raise RuntimeError("detector is not fitted")
        x = (np.asarray(windows, dtype=np.float64) - self._bank_mean()) / self._scale
        if self.regime_aware and conditions is not None and self.bank_regime is not None:
            labels = self._regime_of(conditions)
            out = np.empty(len(x))
            for r in np.unique(labels):
                q = labels == r
                b = self.bank[self.bank_regime == r]
                if len(b) < self.k:
                    b = self.bank
                out[q] = self._knn(b, x[q])
            return out
        return self._knn(self.bank, x)

    def _bank_mean(self) -> np.ndarray:
        return self._mean

    def _regime_of(self, conditions: np.ndarray) -> np.ndarray:
        d = ((conditions[:, None, :] - self._centroids[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def _knn(self, bank: np.ndarray, query: np.ndarray) -> np.ndarray:
        d = _distances(bank, query)
        k = min(self.k, d.shape[1])
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        dk = np.take_along_axis(d, idx, axis=1)
        if self.weighted:
            w = 1.0 / (dk + 1e-6)
            return (w * dk).sum(1) / w.sum(1)
        return dk.mean(1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"bank": self.bank, "scale": self._scale, "mean": self._mean}
        if self.bank_regime is not None:
            arrays["bank_regime"] = self.bank_regime
        if self._centroids is not None:
            arrays["centroids"] = self._centroids
        np.savez_compressed(path, **arrays)
        meta = {"bank_size": self.bank_size, "k": self.k, "weighted": self.weighted,
                "n_regimes": self.n_regimes, "regime_aware": self.regime_aware,
                "seed": self.seed}
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DistanceDetector":
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        obj = cls(**meta)
        z = np.load(path)
        obj.bank = z["bank"]
        obj.bank_regime = z["bank_regime"] if "bank_regime" in z.files else None
        obj._centroids = z["centroids"] if "centroids" in z.files else None
        obj._scale = z["scale"]
        obj._mean = z["mean"]
        return obj
