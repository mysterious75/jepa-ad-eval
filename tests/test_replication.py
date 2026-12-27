from __future__ import annotations

import numpy as np

from scripts.frozen_config import PINNED_SHA256, canonical_sha256, load_frozen
from scripts.replication import pool
from src.metrics_extra import extra_metrics


def test_frozen_config_is_pinned() -> None:
    cfg = load_frozen()
    assert canonical_sha256(cfg) == PINNED_SHA256
    assert cfg["bank_size"] == 250 and cfg["k"] == 20


def test_frozen_config_detects_change() -> None:
    cfg = dict(load_frozen())
    cfg["bank_size"] = 500
    assert canonical_sha256(cfg) != PINNED_SHA256


def _fake_fold(fold: int) -> dict:
    rng = np.random.default_rng(fold)
    n = 40
    engines = np.repeat(np.arange(4), n // 4)
    y = (np.arange(n) % 4 == 0).astype(int)
    out = {"fold": fold, "test_val_scores": {}}
    for m in ("jepa", "rndenc", "raw_fut", "pca32"):
        s = y + rng.normal(0, 0.5, n)
        out["test_val_scores"][m] = {"test": s.tolist(), "test_y": y.tolist(),
                                    "test_engine": engines.tolist()}
    return out


def test_pool_offsets_engines_across_folds(tmp_path, monkeypatch) -> None:
    import scripts.replication as rep
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    (tmp_path / "data" / "processed_fd002" / "replication").mkdir(parents=True)
    p = pool("fd002", [_fake_fold(0), _fake_fold(1)])
    engines = np.array(p["pooled"]["jepa"]["_engine"])
    f0, f1 = set(engines[engines < 10000]), set(engines[engines >= 10000])
    assert len(f0) == 4 and len(f1) == 4
    assert not (f0 & f1)
    assert "jepa_vs_rndenc" in p["pooled"]


def test_extra_metrics_shapes() -> None:
    rng = np.random.default_rng(0)
    n = 60
    split = {"y": (np.arange(n) % 2).astype(int), "engine": np.repeat(np.arange(3), 20),
             "rul": np.linspace(100, 1, n), "clear": np.ones(n, bool)}
    m = extra_metrics(rng.normal(size=n), split)
    assert set(m) == {"auroc_strict", "auprc_strict", "auroc_relaxed", "spearman_mean"}
    assert 0.0 <= m["auroc_strict"] <= 1.0
