"""Baseline anomaly detectors for comparison with 1D-JEPA."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score


class MahalanobisScorer:
    name = "mahalanobis"

    def __init__(self, per_regime: bool = False, min_samples: int = 30):
        self.per_regime = per_regime
        self.min_samples = min_samples

    def fit(self, x: np.ndarray, regimes: np.ndarray | None = None) -> "MahalanobisScorer":
        flat = x.reshape(len(x), -1).astype(np.float64)
        self.mean_ = flat.mean(axis=0)
        self.cov_ = LedoitWolf().fit(flat).precision_
        self.regime_stats_: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if self.per_regime and regimes is not None:
            regimes = np.asarray(regimes)
            for regime in np.unique(regimes):
                mask = regimes == regime
                if mask.sum() < self.min_samples:
                    continue
                group = flat[mask]
                self.regime_stats_[int(regime)] = (
                    group.mean(axis=0),
                    LedoitWolf().fit(group).precision_,
                )
        return self

    def score(self, x: np.ndarray, regimes: np.ndarray | None = None) -> np.ndarray:
        flat = x.reshape(len(x), -1).astype(np.float64)
        if regimes is not None and self.regime_stats_:
            regimes = np.asarray(regimes)
            scores = np.empty(len(flat))
            for regime in np.unique(regimes):
                mask = regimes == regime
                if int(regime) in self.regime_stats_:
                    mean, cov = self.regime_stats_[int(regime)]
                else:
                    mean, cov = self.mean_, self.cov_
                d = flat[mask] - mean
                scores[mask] = np.einsum("ij,jk,ik->i", d, cov, d)
            return scores
        d = flat - self.mean_
        return np.einsum("ij,jk,ik->i", d, self.cov_, d)


class PCAScorer:
    name = "pca"

    def __init__(self, variance: float = 0.95):
        self.variance = variance

    def fit(self, x: np.ndarray) -> "PCAScorer":
        flat = x.reshape(len(x), -1).astype(np.float64)
        self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(flat)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        flat = x.reshape(len(x), -1).astype(np.float64)
        rec = self.pca_.inverse_transform(self.pca_.transform(flat))
        return ((flat - rec) ** 2).mean(axis=1)


class IsolationForestScorer:
    name = "isolation_forest"

    def __init__(self, contamination: float = 0.05, seed: int = 42,
                 per_regime: bool = False, min_samples: int = 30, n_jobs: int = -1):
        self.contamination = contamination
        self.seed = seed
        self.per_regime = per_regime
        self.min_samples = min_samples
        self.n_jobs = n_jobs

    def fit(self, x: np.ndarray, regimes: np.ndarray | None = None) -> "IsolationForestScorer":
        flat = x.reshape(len(x), -1)
        self.model_ = IsolationForest(
            contamination=self.contamination, random_state=self.seed, n_jobs=self.n_jobs
        ).fit(flat)
        self.regime_models_: dict[int, IsolationForest] = {}
        if self.per_regime and regimes is not None:
            regimes = np.asarray(regimes)
            for regime in np.unique(regimes):
                mask = regimes == regime
                if mask.sum() < self.min_samples:
                    continue
                self.regime_models_[int(regime)] = IsolationForest(
                    contamination=self.contamination, random_state=self.seed, n_jobs=self.n_jobs
                ).fit(flat[mask])
        return self

    def score(self, x: np.ndarray, regimes: np.ndarray | None = None) -> np.ndarray:
        flat = x.reshape(len(x), -1)
        if regimes is not None and self.regime_models_:
            regimes = np.asarray(regimes)
            scores = -self.model_.score_samples(flat)
            for regime in np.unique(regimes):
                if int(regime) in self.regime_models_:
                    mask = regimes == regime
                    scores[mask] = -self.regime_models_[int(regime)].score_samples(flat[mask])
            return scores
        return -self.model_.score_samples(flat)


class LSTMDecoder(nn.Module):
    def __init__(self, n_features: int, latent_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden)
        self.decoder = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        h0 = self.latent_to_hidden(z).unsqueeze(0).repeat(2, 1, 1)
        c0 = torch.zeros_like(h0)
        dec_in = self.latent_to_hidden(z).unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(dec_in, (h0, c0))
        return self.out(out)


class LSTMAEDetector:
    name = "lstm_ae"

    def __init__(self, latent_dim: int = 32, hidden: int = 64, epochs: int = 60,
                 batch_size: int = 128, lr: float = 1e-3, seed: int = 42,
                 score_slice: int | None = None, min_epoch: int = 0):
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.score_slice = score_slice
        self.min_epoch = min_epoch

    def fit(self, x: np.ndarray, val_x: np.ndarray | None = None,
            val_mask: np.ndarray | None = None,
            val_y: np.ndarray | None = None) -> "LSTMAEDetector":
        torch.manual_seed(self.seed)
        n_features = x.shape[-1]
        self.model_ = LSTMDecoder(n_features, self.latent_dim, self.hidden)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        xt = torch.as_tensor(x, dtype=torch.float32)
        n = len(xt)
        best_auroc, best_epoch, best_state = -1.0, -1, None
        for epoch in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                batch = xt[idx]
                rec = self.model_(batch)
                loss = F.mse_loss(rec, batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val_x is not None and val_mask is not None and val_y is not None:
                self.model_.eval()
                scores = self.score(val_x)
                y = np.asarray(val_y)[val_mask]
                if len(np.unique(y)) > 1:
                    auroc = float(roc_auc_score(y, scores[val_mask]))
                    if auroc > best_auroc and epoch >= self.min_epoch:
                        best_auroc, best_epoch = auroc, epoch
                        best_state = {
                            k: v.detach().clone() for k, v in self.model_.state_dict().items()
                        }
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.best_val_auroc_ = float(best_auroc)
        self.best_epoch_ = int(best_epoch)
        self.model_.eval()
        return self

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        xt = torch.as_tensor(x, dtype=torch.float32)
        rec = self.model_(xt)
        err = (rec - xt) ** 2
        if self.score_slice is not None:
            err = err[:, :, : self.score_slice]
        return err.mean(dim=(1, 2)).numpy()


def build_baselines(seed: int = 42) -> list:
    return [
        MahalanobisScorer(),
        PCAScorer(variance=0.95),
        IsolationForestScorer(contamination=0.05, seed=seed),
        LSTMAEDetector(seed=seed),
    ]
