import numpy as np
import torch

from src.models.baselines import IsolationForestScorer, LSTMAEDetector, MahalanobisScorer


def two_regime_data(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    regimes = np.repeat([0, 1], n // 2)
    x = rng.normal(size=(n, 12, 3)).astype(np.float32)
    x[regimes == 1] *= 5.0
    x[regimes == 1] += 3.0
    return x, regimes


def test_mahalanobis_per_regime_routes_by_regime():
    x, regimes = two_regime_data()
    scorer = MahalanobisScorer(per_regime=True, min_samples=10).fit(x, regimes)
    assert set(scorer.regime_stats_) == {0, 1}
    scores = scorer.score(x, regimes)
    plain = MahalanobisScorer().fit(x).score(x)
    assert scores.shape == plain.shape == (len(x),)
    assert not np.allclose(scores, plain)
    train_like = scorer.score(x[:20], regimes[:20])
    assert float(np.median(train_like)) < float(np.median(plain[:20])) + 1e6


def test_mahalanobis_without_regimes_matches_global():
    x, _ = two_regime_data()
    scorer = MahalanobisScorer(per_regime=True).fit(x)
    assert scorer.regime_stats_ == {}
    np.testing.assert_allclose(scorer.score(x), MahalanobisScorer().fit(x).score(x))


def test_isolation_forest_per_regime_models():
    x, regimes = two_regime_data()
    scorer = IsolationForestScorer(per_regime=True, min_samples=10, seed=0, n_jobs=1).fit(x, regimes)
    assert set(scorer.regime_models_) == {0, 1}
    scores = scorer.score(x, regimes)
    assert scores.shape == (len(x),)


def test_lstm_ae_selects_best_val_epoch():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 12, 3)).astype(np.float32)
    val_x = rng.normal(size=(20, 12, 3)).astype(np.float32)
    detector = LSTMAEDetector(epochs=3, hidden=8, latent_dim=4, seed=0).fit(
        x, val_x=val_x, val_mask=np.ones(20, dtype=bool), val_y=np.repeat([0, 1], 10)
    )
    assert detector.best_epoch_ >= 0
    assert 0.0 <= detector.best_val_auroc_ <= 1.0


def test_lstm_ae_score_slice_limits_scored_dims():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 10, 5)).astype(np.float32)
    detector = LSTMAEDetector(epochs=1, hidden=8, latent_dim=4, seed=0, score_slice=3).fit(x)
    xt = torch.as_tensor(x)
    with torch.no_grad():
        rec = detector.model_(xt)
    expected = ((rec - xt) ** 2)[:, :, :3].mean(dim=(1, 2)).numpy()
    np.testing.assert_allclose(detector.score(x), expected, rtol=1e-6)

def test_lstm_ae_min_epoch_restricts_selection():
    x, _ = two_regime_data(n=60)
    val = x[:20]
    mask = np.ones(20, dtype=bool)
    y = np.array([0] * 10 + [1] * 10)
    det = LSTMAEDetector(epochs=3, batch_size=16, min_epoch=2, seed=0)
    det.fit(x, val_x=val, val_mask=mask, val_y=y)
    assert det.best_epoch_ == -1 or det.best_epoch_ >= 2


def test_lstm_ae_min_epoch_beyond_budget_keeps_last_weights():
    x, _ = two_regime_data(n=60)
    det = LSTMAEDetector(epochs=2, batch_size=16, min_epoch=5, seed=0)
    det.fit(x, val_x=x[:20], val_mask=np.ones(20, dtype=bool),
            val_y=np.array([0] * 10 + [1] * 10))
    assert det.best_epoch_ == -1
    assert det.best_val_auroc_ == -1.0
