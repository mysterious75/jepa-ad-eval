import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.audit2_stats import auroc_rank, average_precision, engine_bootstrap


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.integers(0, 2, 200)
        s = rng.integers(0, 5, 200).astype(float)
        assert auroc_rank(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def _synthetic(n_engines=40, windows=30, delta=0.15, seed=0):
    rng = np.random.default_rng(seed)
    eng = np.repeat(np.arange(n_engines), windows)
    base = rng.normal(0, 1, len(eng)) + np.repeat(rng.normal(0, 1, n_engines), windows)
    y = (np.arange(len(eng)) % windows) > (windows // 2)
    return eng, y, base + y * delta, base


def test_engine_bootstrap_recovers_known_effect():
    eng, y, a, b = _synthetic(delta=0.6)
    mean, lo, hi = engine_bootstrap(eng, y, a, b, B=500, seed=0)
    assert 0.02 < mean < 0.40
    assert lo > 0


def test_engine_bootstrap_null_contains_zero():
    contains = 0
    for seed in range(100):
        eng, y, a, b = _synthetic(delta=0.0, seed=seed)
        _, lo, hi = engine_bootstrap(eng, y, a, b, B=200, seed=seed)
        contains += int(lo <= 0 <= hi)
    assert contains >= 90


def test_engine_bootstrap_is_wider_than_window_bootstrap():
    # 20 engines, labels and scores fully engine-level: only 20 independent units
    rng = np.random.default_rng(0)
    n_eng, windows = 20, 50
    eng = np.repeat(np.arange(n_eng), windows)
    lab = rng.integers(0, 2, n_eng)
    val = rng.normal(0, 1, n_eng)
    y = np.repeat(lab, windows).astype(bool)
    noise = rng.normal(0, 0.01, len(eng))
    a = np.repeat(val + lab * 1.0, windows) + noise
    b = np.repeat(val, windows) + noise
    _, lo_e, hi_e = engine_bootstrap(eng, y, a, b, B=300, seed=0)
    diffs = []
    for _ in range(300):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(auroc_rank(y[idx], a[idx]) - auroc_rank(y[idx], b[idx]))
    w = np.percentile(diffs, 97.5) - np.percentile(diffs, 2.5)
    assert (hi_e - lo_e) > 2 * w
