import numpy as np

from scripts.release_independent_check import auc, dl_meta, paired_unit_bootstrap


def test_auc_and_bootstrap():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(20), np.zeros(20)]
    s = np.r_[rng.normal(1, 0.5, 20), rng.normal(0, 0.5, 20)]
    units = np.repeat(np.arange(10), 4)
    assert auc(y, s) > 0.8
    r = paired_unit_bootstrap(s, s, units, y, seed=0)
    assert abs(r["mean_diff"]) < 1e-9
    assert 1900 <= r["n_valid"] <= 2000


def test_dl_meta_matches_known():
    rows = {"a": [0.2, 0.05], "b": [0.1, 0.05]}
    r = dl_meta(rows)
    assert abs(r["pooled"] - 0.15) < 1e-9
    assert abs(r["I2"] - 50.0) < 1e-9
    assert r["k"] == 2
