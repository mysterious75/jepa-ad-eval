"""V8 additions: synthetic generator, self-baseline past-only, analysis helpers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gauntlet import self_scores  # noqa: E402
from synth_degradation import generate  # noqa: E402


def _bank_scores(bank, query, k=5):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k, len(bank))).fit(bank)
    dist, _ = nn.kneighbors(query)
    return dist.mean(1)


def test_synth_anomaly_is_detectable():
    # trivial detector on the synthetic drift world must beat chance
    from sklearn.metrics import roc_auc_score
    d = generate({"dtype": "drift", "r2": 0.9, "K": 3}, seed=0)
    uids = np.unique(d["unit"])
    tr = np.isin(d["unit"], uids[:14])
    te = np.isin(d["unit"], uids[14:])
    healthy = tr & (d["f"] < 0.3)
    s = _bank_scores(d["x"][healthy], d["x"][te])
    assert roc_auc_score(d["y"][te], s) > 0.55


def test_synth_shuffled_labels_near_chance():
    from sklearn.metrics import roc_auc_score
    d = generate({"dtype": "drift", "r2": 0.5}, seed=1)
    uids = np.unique(d["unit"])
    tr = np.isin(d["unit"], uids[:14])
    te = np.isin(d["unit"], uids[14:])
    s = _bank_scores(d["x"][tr & (d["f"] < 0.3)], d["x"][te])
    rng = np.random.default_rng(0)
    a = roc_auc_score(rng.permutation(d["y"][te]), s)
    assert abs(a - 0.5) < 0.2


def test_self_scores_use_only_first_windows():
    # a huge late-life shift must NOT leak into the reference (past-only)
    x = np.zeros((40, 2))
    unit = np.zeros(40, int)
    x[10:] = 100.0  # everything after the first 10 windows is extreme
    s = self_scores(x, unit, 10)
    assert np.allclose(s[:10], 0.0)
    assert np.all(s[10:] > 10.0)  # if the tail leaked into the std, scores would collapse
    assert np.allclose(s[10:], s[10])


def test_self_scores_per_unit():
    x = np.zeros((30, 2))
    unit = np.repeat([0, 1], 15)
    x[15:] = 5.0  # unit 1 shifted from the start
    s = self_scores(x, unit, 5)
    assert np.allclose(s[:15], 0.0)
    assert np.allclose(s[15:], 0.0)  # constant shift inside the reference -> no score


def test_synth_deterministic():
    a = generate({"K": 3}, seed=3)
    b = generate({"K": 3}, seed=3)
    assert np.allclose(a["x"], b["x"])
