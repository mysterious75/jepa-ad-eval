from __future__ import annotations

import numpy as np

from scripts.night4_screen import (engine_spearman, knn_scores, self_baseline_scores,
                                  strict_auroc)


def test_knn_k1_is_nearest_distance() -> None:
    bank = np.array([[0.0], [2.0], [10.0]])
    query = np.array([[1.0]])
    assert np.isclose(knn_scores(bank, query, k=1)[0], 1.0)


def test_knn_k3_is_mean_of_three_nearest() -> None:
    bank = np.array([[0.0], [2.0], [10.0], [12.0]])
    query = np.array([[1.0]])
    assert np.isclose(knn_scores(bank, query, k=3)[0], (1.0 + 1.0 + 9.0) / 3)


def test_knn_cosine_matches_euclid_on_unit_vectors() -> None:
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(20, 8))
    query = rng.normal(size=(5, 8))
    bank_u = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    query_u = query / np.linalg.norm(query, axis=1, keepdims=True)
    cos = knn_scores(bank, query, k=1, metric="cosine")
    euc = knn_scores(bank_u, query_u, k=1)
    np.testing.assert_allclose(cos, euc ** 2 / 2, atol=1e-6)


def test_knn_weighted_is_finite_and_between_min_and_mean() -> None:
    rng = np.random.default_rng(1)
    bank = rng.normal(size=(50, 4))
    query = rng.normal(size=(10, 4))
    plain = knn_scores(bank, query, k=5)
    weighted = knn_scores(bank, query, k=5, weighted=True)
    assert np.all(np.isfinite(weighted))
    assert np.all(weighted <= plain + 1e-9)


def test_self_baseline_uses_only_past_cycles() -> None:
    n = 40
    z = np.arange(n, dtype=float)[:, None]
    engine = np.zeros(n, int)
    cycle = np.arange(n)
    sc = self_baseline_scores(z, engine, cycle, n_ref=10)
    assert np.isnan(sc[:10]).all()
    scored = np.where(~np.isnan(sc))[0]
    assert scored.min() == 10
    assert cycle[scored].min() > cycle[:10].max()


def test_self_baseline_never_references_future_windows() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=(30, 3))
    engine = np.zeros(30, int)
    cycle = np.arange(30)
    sc = self_baseline_scores(z, engine, cycle, n_ref=5)
    for q in np.where(~np.isnan(sc))[0]:
        d = np.linalg.norm(z[:5] - z[q], axis=1).min()
        assert np.isclose(sc[q], d)


def test_strict_auroc_ignores_non_clear_windows() -> None:
    y = np.array([0, 1, 0, 1])
    clear = np.array([True, True, False, False])
    good = np.array([0.1, 0.9, 0.0, 0.0])
    bad = np.array([0.1, 0.9, 9.0, -9.0])
    split = {"y": y, "clear": clear}
    assert np.isclose(strict_auroc(good, split), 1.0)
    assert np.isclose(strict_auroc(bad, split), 1.0)


def test_engine_spearman_decreasing_with_rul() -> None:
    engine = np.repeat([0, 1], 20)
    rul = np.concatenate([np.linspace(100, 1, 20), np.linspace(80, 2, 20)])
    score = -rul
    assert np.isclose(engine_spearman(score, {"engine": engine, "rul": rul,
                                             "clear": np.ones(40, bool)}), -1.0)
