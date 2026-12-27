from __future__ import annotations

import numpy as np

from scripts.night4_screen import knn_scores
from scripts.night5_fairness import K_GRID, bank_variants, prefix_knn


def test_prefix_knn_matches_knn_scores() -> None:
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(64, 5))
    query = rng.normal(size=(17, 5))
    d = np.sqrt(np.maximum((query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :]
                           - 2 * query @ bank.T, 0.0))
    out = prefix_knn(d, max(K_GRID))
    for k in K_GRID:
        np.testing.assert_allclose(out[k], knn_scores(bank, query, k), atol=1e-9)


def test_bank_variants_sizes_unique_and_complete() -> None:
    rng = np.random.default_rng(0)
    cond = rng.normal(size=(3000, 3))
    v = bank_variants(cond, 3000)
    assert len(v["size100"]) == 100
    assert len(v["all"]) == 3000
    assert len(np.unique(v["size500"])) == 500
    assert len(v["stride4"]) == 750
    assert v["regimebal"].max() < 3000
    assert (np.diff(v["size1000"]) > 0).all()
