"""Night 3 sweep: unit tests for the pre-registered selection plumbing.

The real-data tests skip when the processed FD002/FD004 artifacts are absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.night3_sweep import lr_scale_constant, spearman_by_engine, strict_auroc


def test_lr_scale_constant_warmup_then_flat():
    assert lr_scale_constant(0, 2) == pytest.approx(0.5)
    assert lr_scale_constant(1, 2) == pytest.approx(1.0)
    assert lr_scale_constant(2, 2) == pytest.approx(1.0)
    assert lr_scale_constant(49, 2) == pytest.approx(1.0)


def test_strict_auroc_uses_clear_mask_only():
    split = {
        "clear": np.array([True, True, True, True, False]),
        "y": np.array([0, 0, 1, 1, 0]),
    }
    scores = np.array([0.1, 0.2, 0.8, 0.9, -100.0])  # last window is masked out
    assert strict_auroc(scores, split) == pytest.approx(1.0)
    scores = np.array([0.9, 0.8, 0.2, 0.1, 100.0])
    assert strict_auroc(scores, split) == pytest.approx(0.0)


def test_spearman_by_engine_negative_when_score_tracks_degradation():
    split = {
        "engine": np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2]),
        "rul": np.array([100, 80, 60, 40, 20, 100, 80, 60, 40, 20]),
    }
    scores = -split["rul"].astype(float)  # higher score when RUL lower
    res = spearman_by_engine(scores, split)
    assert res["n_engines"] == 2
    assert res["median"] == pytest.approx(-1.0)
    assert res["frac_negative"] == 1.0


def _processed(name: str) -> Path:
    return Path(f"data/processed_{name}")


@pytest.mark.parametrize("name,n_train,n_val,n_test", [("fd002", 180, 40, 40), ("fd004", 174, 37, 38)])
def test_engine_splits_disjoint_and_complete(name, n_train, n_val, n_test):
    from src.data_pipeline import load_metadata

    d = _processed(name)
    if not (d / "metadata.json").exists():
        pytest.skip("processed data not available")
    meta = load_metadata(d)
    sets = {k: set(v) for k, v in meta["split_engines"].items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    assert (len(sets["train"]), len(sets["val"]), len(sets["test"])) == (n_train, n_val, n_test)


@pytest.mark.parametrize("name", ["fd002", "fd004"])
def test_knn_bank_is_healthy_only(name):
    from src.data_pipeline import load_split

    d = _processed(name)
    if not (d / "train.npz").exists():
        pytest.skip("processed data not available")
    train = load_split("train", d)
    healthy_rul = 125
    bank_mask = train["rul"] > healthy_rul
    assert bank_mask.sum() > 0
    assert bank_mask.sum() < len(train["rul"])
    assert (train["rul"][bank_mask] > healthy_rul).all()
    assert (train["rul"][~bank_mask] <= healthy_rul).all()


@pytest.mark.parametrize("name", ["fd002", "fd004"])
def test_windows_share_preprocessing_between_bank_and_queries(name):
    """Bank (train fut) and queries (val/test fut) must come from the same npz space."""
    from src.data_pipeline import load_metadata, load_split

    d = _processed(name)
    if not (d / "train.npz").exists():
        pytest.skip("processed data not available")
    train = load_split("train", d)
    val = load_split("val", d)
    test = load_split("test", d)
    meta = load_metadata(d)
    assert train["fut"].shape[1:] == val["fut"].shape[1:] == test["fut"].shape[1:]
    assert train["fut"].shape[-1] == len(meta["features"])
    for split in (train, val, test):
        assert np.isfinite(split["fut"]).all()
        assert np.isfinite(split["ctx"]).all()

def test_raw_knn5_reference_reproduces_from_processed_windows():
    """Preprocessing parity: saved raw-kNN reference equals a fresh kNN on the npz windows."""
    from sklearn.neighbors import NearestNeighbors

    from src.data_pipeline import load_split

    d = _processed("fd002")
    if not (d / "night_baselines_scores.npz").exists():
        pytest.skip("reference scores not available")
    train = load_split("train", d)
    test = load_split("test", d)
    z = np.load(d / "night_baselines_scores.npz")
    healthy = train["rul"] > 125
    bank = train["fut"][healthy].reshape(int(healthy.sum()), -1)
    queries = test["fut"].reshape(len(test["fut"]), -1)
    nn = NearestNeighbors(n_neighbors=5).fit(bank)
    dist, _ = nn.kneighbors(queries)
    assert np.allclose(dist.mean(axis=1), z["raw_knn5_fut_single__test"], atol=1e-6)
