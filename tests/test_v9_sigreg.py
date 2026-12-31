"""Regression tests for SIGReg model-selection state restoration."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v9_sigreg as v  # noqa: E402


class DummyModel(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(0.0))


def _dummy_splits():
    n_tr, n_va, n_te = 12, 6, 7
    train = {
        "ctx": np.zeros((n_tr, 8, 1), dtype=np.float32),
        "fut": np.zeros((n_tr, 4, 1), dtype=np.float32),
        "conditions": np.zeros((n_tr, 1), dtype=np.float32),
        "rul": np.ones(n_tr, dtype=np.float32),
        "y": np.zeros(n_tr, dtype=int),
        "engine": np.zeros(n_tr, dtype=int),
        "clear": np.ones(n_tr, dtype=bool),
    }
    base_va = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    val = {
        "ctx": np.zeros((n_va, 8, 1), dtype=np.float32),
        "fut": np.repeat(base_va[:, None, None], 4, axis=1),
        "conditions": np.zeros((n_va, 1), dtype=np.float32),
        "rul": np.ones(n_va, dtype=np.float32),
        "y": base_va.astype(int),
        "engine": np.arange(n_va, dtype=int),
        "clear": np.ones(n_va, dtype=bool),
    }
    test = {
        "ctx": np.zeros((n_te, 8, 1), dtype=np.float32),
        "fut": np.zeros((n_te, 4, 1), dtype=np.float32),
        "conditions": np.zeros((n_te, 1), dtype=np.float32),
        "rul": np.ones(n_te, dtype=np.float32),
        "y": np.array([0, 0, 0, 1, 1, 1, 0], dtype=int),
        "engine": np.arange(n_te, dtype=int),
        "clear": np.ones(n_te, dtype=bool),
    }
    return {"train": train, "val": val, "test": test}


def test_fit_split_restores_selected_epoch_state(monkeypatch):
    test_epochs = []

    def fake_train_epoch(model, opt, ctx, w, healthy, split, lam):
        with torch.no_grad():
            model.p.add_(1.0)

    def fake_embed_ctx(model, ctx, w):
        p = float(model.p.detach())
        arr = np.asarray(ctx)
        if len(arr) == 11:
            test_epochs.append(p)
            return np.zeros((len(arr), 1), dtype=np.float32)
        base = arr[:, 0, 0].astype(np.float32)
        if not np.any(base):
            return np.zeros((len(arr), 1), dtype=np.float32)
        if p == 1.0:
            return base[:, None]
        return (1.0 - base)[:, None]

    monkeypatch.setattr(v, "EPOCHS", 3)
    monkeypatch.setattr(v, "LAMBDAS", (0.05,))
    monkeypatch.setattr(v, "JEPA1D", DummyModel)
    monkeypatch.setattr(v, "train_epoch", fake_train_epoch)
    monkeypatch.setattr(v, "embed_ctx", fake_embed_ctx)
    monkeypatch.setattr(
        v, "random_embeddings", lambda n_feat, ctx, seed=0: np.zeros((len(ctx), 1))
    )
    monkeypatch.setattr(
        v,
        "paired_bootstrap",
        lambda a, b, y, unit, seed=0: {
            "mean_diff": 0.0,
            "ci95": [0.0, 0.0],
            "frac_positive": 0.0,
            "n_valid": 1,
        },
    )

    ctx_tr = np.zeros((20, 8, 1), dtype=np.float32)
    base_va = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    ctx_va = np.zeros((6, 8, 1), dtype=np.float32)
    ctx_va[:, 0, 0] = base_va
    ctx_te = np.zeros((11, 8, 1), dtype=np.float32)

    out, _, _ = v.fit_split(
        ctx_tr,
        np.zeros((20, 1), dtype=np.float32),
        np.ones(20, dtype=bool),
        ctx_va,
        np.zeros((6, 1), dtype=np.float32),
        base_va.astype(int),
        ctx_te,
        np.zeros((11, 1), dtype=np.float32),
        np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=int),
        np.arange(11),
        "unit",
    )

    assert out["best_epoch"] == 0
    assert test_epochs == [1.0]


def test_fd002_folds_restores_selected_epoch_state(monkeypatch, tmp_path):
    import config as config_mod
    import data_pipeline as dp
    import models.jepa_1d as jepa_mod
    import night2_gate
    import night3_sweep
    import night4_screen
    import night5_fairness

    splits = _dummy_splits()
    test_epochs = []

    def fake_train_epoch_fut(model, opt, ctx, fut, cond, lam):
        with torch.no_grad():
            model.p.add_(1.0)

    def fake_pooled(model, x_np, conditions, encoder="ema"):
        p = float(model.p.detach())
        arr = np.asarray(x_np)
        n = len(arr)
        base = arr[:, 0, 0].astype(np.float32)
        if encoder == "online" and n == 7:
            test_epochs.append(p)
            return base[:, None]
        if n == 6:
            if p == 1.0:
                return base[:, None]
            return (1.0 - base)[:, None]
        return np.zeros((n, 1), dtype=np.float32)

    def fake_dist(bank, query):
        return np.abs(query[:, None, 0] - bank[None, :, 0])

    def fake_prefix_knn(d_bank_query, k_max):
        score = d_bank_query.mean(axis=1)
        return {k: score for k in (1, 3, 5, 10, 20)}

    def fake_strict_auroc(scores, split):
        mask = split["clear"].astype(bool)
        return float(roc_auc_score(split["y"][mask], scores[mask]))

    monkeypatch.setattr(v, "EPOCHS", 2)
    monkeypatch.setattr(v, "LAMBDAS", (0.05,))
    monkeypatch.setattr(v, "ROOT", tmp_path)
    (tmp_path / "data" / "external").mkdir(parents=True)
    monkeypatch.setattr(v, "train_epoch_fut", fake_train_epoch_fut)

    monkeypatch.setattr(jepa_mod, "build_model", lambda *a, **k: DummyModel())
    monkeypatch.setattr(
        config_mod,
        "load_config",
        lambda path: {
            "data": {"healthy_rul": 0},
            "model": {},
            "train": {"ema_momentum": 0.996},
        },
    )
    monkeypatch.setattr(dp, "load_split", lambda name, base: splits[name])
    monkeypatch.setattr(
        night2_gate,
        "paired_bootstrap",
        lambda a, b, split, rng: {
            "mean_diff": 0.0,
            "ci95": [0.0, 0.0],
            "frac_positive": 0.0,
            "n_valid": 1,
        },
    )
    monkeypatch.setattr(night3_sweep, "strict_auroc", fake_strict_auroc)
    monkeypatch.setattr(night4_screen, "pooled", fake_pooled)
    monkeypatch.setattr(
        night5_fairness, "bank_variants", lambda bank_cond, n: {"all": np.arange(n)}
    )
    monkeypatch.setattr(night5_fairness, "dist", fake_dist)
    monkeypatch.setattr(night5_fairness, "prefix_knn", fake_prefix_knn)

    v.run_fd002_folds()

    assert len(test_epochs) == 5
    assert test_epochs == [1.0] * 5
