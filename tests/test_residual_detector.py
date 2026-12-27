import numpy as np
import pytest

from src.detectors.residual import ResidualDetector
from src.physics_features import ConditionalResidual


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    settings = np.stack([rng.uniform(0, 42, n), rng.uniform(0, 0.84, n),
                         rng.uniform(90, 100, n)], axis=1)
    coef = np.array([[1.0] * 21, [0.5] * 21, [0.2] * 21])
    sensors = 100.0 + settings @ coef + rng.normal(scale=0.5, size=(n, 21))
    return sensors, settings


def test_fit_predict_roundtrip(tmp_path):
    s, t = _data()
    det = ResidualDetector().fit(s, t)
    sc = det.predict_score(s, t)
    assert sc.shape == (len(s),)
    det.save(tmp_path)
    det2 = ResidualDetector.load(tmp_path)
    assert np.allclose(sc, det2.predict_score(s, t))


def test_predict_is_stateless():
    s, t = _data()
    det = ResidualDetector().fit(s, t)
    a = det.predict_score(s, t)
    _ = det.predict_score(s * 3, t)
    b = det.predict_score(s, t)
    assert np.array_equal(a, b)


def test_degraded_windows_score_higher():
    s, t = _data()
    det = ResidualDetector().fit(s, t)
    normal = det.predict_score(s, t).mean()
    degraded = det.predict_score(s + 5.0, t).mean()
    assert degraded > normal


def test_matches_conditional_residual_regime_mean():
    s, t = _data(n=300, seed=1)
    det = ResidualDetector().fit(s, t)
    cr = ConditionalResidual("regime_mean").fit(s, t)
    assert np.allclose(det.residual(s, t), cr.transform(s, t), atol=1e-8)


def test_context_warning_flags_unseen_regime():
    s, t = _data()
    det = ResidualDetector().fit(s, t)
    assert not det.context_warning(t)["warn"]
    far = t + np.array([200.0, 5.0, 100.0])
    assert det.context_warning(far)["warn"]


def test_inference_is_torch_free():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.path.insert(0, r'%s'); import numpy as np; "
        "from src.detectors.residual import ResidualDetector; "
        "rng = np.random.default_rng(0); "
        "t = rng.uniform(size=(200, 3)); x = rng.normal(size=(200, 5)) + t @ rng.normal(size=(3, 5)); "
        "d = ResidualDetector().fit(x, t); assert d.predict_score(x, t).shape == (200,); "
        "assert 'torch' not in sys.modules, 'torch imported at inference'; print('ok')" % root
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout
