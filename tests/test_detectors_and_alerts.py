from __future__ import annotations

import numpy as np

from src.alerting.verify import VerifyConfig, evaluate, run_engine, trend_ok
from src.detectors.distance import DistanceDetector


def _toy(n: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    engine = np.repeat(np.arange(3), n // 3)
    cycle = np.tile(np.arange(n // 3), 3)
    rul = np.tile(np.linspace(200, 0, n // 3), 3)
    score = 0.1 + 0.9 * (rul < 125) * (1 - rul / 125) + rng.normal(0, 0.02, n)
    return {"score": score, "cycle": cycle, "rul": rul, "engine": engine}


def test_detector_fit_score_and_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    det = DistanceDetector(bank_size=50, k=3).fit(x)
    s = det.score(x[:10])
    assert s.shape == (10,)
    p = tmp_path / "det.npz"
    det.save(p)
    det2 = DistanceDetector.load(p)
    np.testing.assert_allclose(det2.score(x[:10]), s, rtol=1e-10)


def test_detector_bank_size_respected() -> None:
    x = np.random.default_rng(0).normal(size=(500, 4))
    det = DistanceDetector(bank_size=100).fit(x)
    assert det.bank.shape == (100, 4)


def test_detector_regime_aware_uses_same_regime_bank() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.1, size=(100, 2)), rng.normal(50, 0.1, size=(100, 2))])
    cond = np.concatenate([np.zeros((100, 1)), np.ones((100, 1))])
    det = DistanceDetector(bank_size=None, k=1, regime_aware=True, n_regimes=2).fit(x, cond)
    s = det.score(x, cond)
    assert np.median(s) < 1.0


def test_trend_ok() -> None:
    assert trend_ok(np.array([1, 2, 3, 4]))
    assert not trend_ok(np.array([4, 3, 2, 1]))
    assert trend_ok(np.array([5.0]))


def test_run_engine_debounces() -> None:
    cfg = VerifyConfig(alert_threshold=1.0, clear_threshold=0.5, consecutive_hits=3,
                       use_trend=False)
    s = np.array([2, 2, 0, 2, 2, 2, 2, 0, 0])
    assert run_engine(s, cfg) == [5]


def test_run_engine_clears_and_rearms() -> None:
    cfg = VerifyConfig(alert_threshold=1.0, clear_threshold=0.5, consecutive_hits=2,
                       consecutive_clears=2, use_trend=False)
    s = np.array([2, 2, 0, 0, 2, 2])
    assert run_engine(s, cfg) == [1, 5]


def test_trend_gate_blocks_noisy_alarm() -> None:
    cfg = VerifyConfig(alert_threshold=1.0, clear_threshold=0.0, consecutive_hits=3,
                       trend_window=3, trend_min_frac=1.0, use_trend=True)
    s = np.array([2, 1, 2, 1, 2, 1])
    assert run_engine(s, cfg) == []
    s2 = np.array([1, 1.5, 2, 2.5, 3])
    assert run_engine(s2, cfg) == [2]


def test_evaluate_counts_pre_onset_false_alarms() -> None:
    toy = _toy()
    onsets = np.where(toy["rul"] < 60)[0]
    # one spurious alarm before onset on the first engine, then a real one after
    score = toy["score"].copy()
    e0 = np.where(toy["engine"] == 0)[0]
    score[e0[onsets[0] - 60:onsets[0] - 57]] = 5.0
    score[e0[onsets[0] + 10:onsets[0] + 13]] = 5.0
    cfg = VerifyConfig(alert_threshold=2.0, clear_threshold=0.5, consecutive_hits=3,
                       use_trend=False)
    out = evaluate(score, toy["cycle"], toy["rul"], toy["engine"], cfg)
    assert out["false_alarms_per_engine"] > 0
    assert out["detected"] >= 1
    assert out["detection_delay_median"] is not None
