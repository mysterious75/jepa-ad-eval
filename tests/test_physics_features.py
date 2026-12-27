import numpy as np
import pytest

from src.physics_features import (ConditionalResidual, CorrectedParameters, ConsistencyFeatures,
                                  EDMD, OTAlign, SlowFast, ambient)


def _healthy(n=600, seed=0, regimes=True):
    rng = np.random.default_rng(seed)
    if regimes:
        settings = np.stack([rng.choice([0.0, 42.0], n), rng.choice([0.0, 0.84], n),
                             np.full(n, 100.0)], axis=1)
    else:
        settings = np.zeros((n, 3))
    coef = np.array([[1.0] * 21, [0.5] * 21, [0.2] * 21])
    sensors = 100.0 + settings @ coef + rng.normal(scale=0.5, size=(n, 21))
    return sensors, settings


def test_ambient_sea_level_identity():
    theta, delta = ambient(np.array([0.0]), np.array([0.0]))
    assert theta[0] == pytest.approx(1.0)
    assert delta[0] == pytest.approx(1.0)


def test_corrected_unchanged_at_sea_level():
    sensors, settings = _healthy(n=50, regimes=False)
    cp = CorrectedParameters()
    out = cp._correct(sensors, settings)
    assert np.allclose(out, sensors)


def test_transform_is_stateless():
    s1, t1 = _healthy(n=300, seed=1)
    s2, t2 = _healthy(n=300, seed=2)
    cr = ConditionalResidual("poly2").fit(s1, t1)
    a = cr.transform(s2, t2)
    _ = cr.transform(s1 * 3, t1)
    b = cr.transform(s2, t2)
    assert np.array_equal(a, b)


def test_residual_zero_mean_on_healthy_train():
    s, t = _healthy(n=400, regimes=False)
    cr = ConditionalResidual("poly2").fit(s, t)
    assert np.abs(cr.transform(s, t).mean(0)).max() < 0.05


def test_regime_shift_is_not_flagged_but_degradation_is():
    rng = np.random.default_rng(3)
    sensors_a, settings_a = _healthy(n=400, seed=3)
    settings_b = np.stack([np.full(200, 42.0), np.full(200, 0.84), np.full(200, 100.0)], axis=1)
    coef = np.array([[1.0] * 21, [0.5] * 21, [0.2] * 21])
    base_b = 100.0 + settings_b @ coef
    healthy_b = base_b + rng.normal(scale=0.5, size=(200, 21))
    degraded_b = base_b + rng.normal(scale=0.5, size=(200, 21)) + 5.0
    cr = ConditionalResidual("regime_mean").fit(sensors_a, settings_a)
    d_healthy = np.linalg.norm(cr.transform(healthy_b, settings_b), axis=1)
    d_degraded = np.linalg.norm(cr.transform(degraded_b, settings_b), axis=1)
    assert d_healthy.mean() < 0.5 * d_degraded.mean()


def test_slow_part_is_causal():
    rng = np.random.default_rng(4)
    sensors = rng.normal(size=(200, 21))
    groups = np.zeros(200, int)
    sf = SlowFast(window=51).fit(sensors[:100], np.zeros((100, 3)), groups[:100])
    a = sf.transform(sensors, np.zeros((200, 3)), groups)
    perturbed = sensors.copy()
    perturbed[150:] += 100.0
    b = sf.transform(perturbed, np.zeros((200, 3)), groups)
    assert np.allclose(a[:126], b[:126])


def test_edmd_linear_system_causal_score():
    rng = np.random.default_rng(5)
    n = 400
    a = np.array([[0.9, 0.1], [-0.1, 0.8]])
    x = np.zeros((n, 2))
    x[0] = rng.normal(size=2)
    for i in range(1, n):
        x[i] = a @ x[i - 1] + 0.01 * rng.normal(size=2)
    sensors = np.tile(x, (1, 11))[:, :21] + 0.001 * rng.normal(size=(n, 21))
    settings = np.zeros((n, 3))
    groups = np.zeros(n, int)
    ed = EDMD(horizons=5).fit(sensors, settings, groups)
    normal = ed.transform(sensors, settings, groups)[:, 0]
    jumped = sensors.copy()
    jumped[300] += 50.0
    after = ed.transform(jumped, settings, groups)[:, 0]
    assert np.median(after[301:306]) > 5 * np.nanmedian(normal)


def test_ot_aligns_regime_means():
    rng = np.random.default_rng(6)
    settings = np.stack([np.repeat([0.0, 42.0], 300), np.repeat([0.0, 0.84], 300),
                         np.full(600, 100.0)], axis=1)
    sensors = rng.normal(size=(600, 21)) + np.repeat([[0.0], [10.0]], 300, axis=0)
    ot = OTAlign().fit(sensors, settings)
    out = ot.transform(sensors, settings)
    mu0 = out[:300].mean(0)
    mu1 = out[300:].mean(0)
    assert np.abs(mu0 - mu1).max() < 0.5


def test_consistency_reports_settings_r2():
    s, t = _healthy(n=300, regimes=False)
    cf = ConsistencyFeatures().fit(s, t)
    assert len(cf.settings_r2) == len(ConsistencyFeatures.FEATURES)
    assert all(-1.0 <= r <= 1.0 for r in cf.settings_r2)
