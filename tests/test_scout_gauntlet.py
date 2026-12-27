"""Synthetic sanity tests for the scout gauntlet (scripts/gauntlet.py)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from gauntlet import grid_select, knn_scores, windows_of  # noqa: E402


def synthetic(n_units=6, n=80, seed=0):
    rng = np.random.default_rng(seed)
    xs, ws, units, ts, fs = [], [], [], [], []
    for u in range(n_units):
        f = np.linspace(0, 1, n)
        x = np.stack([10 * f + rng.normal(0, 0.05, n),
                      rng.normal(0, 1, n),
                      rng.normal(0, 1, n)], 1)
        xs.append(x)
        ws.append(np.full(n, u % 2))
        units.append(np.full(n, u))
        ts.append(np.arange(n))
        fs.append(f)
    d = {"x": np.concatenate(xs), "w": np.concatenate(ws)[:, None].astype(float),
         "unit": np.concatenate(units), "t": np.concatenate(ts), "f": np.concatenate(fs)}
    d["y"] = (d["f"] > 0.5).astype(int)
    return d


def test_windows_and_leakage():
    d = synthetic()
    uids = sorted(set(d["unit"].tolist()))
    train_u, test_u = uids[:4], uids[4:]
    win_tr = windows_of(d, train_u, 16)
    win_te = windows_of(d, test_u, 16)
    assert win_tr and win_te
    assert {w["unit"] for w in win_tr} == set(train_u)
    assert {w["unit"] for w in win_te} == set(test_u)
    assert not ({w["unit"] for w in win_tr} & {w["unit"] for w in win_te})


def test_label_alignment():
    d = synthetic()
    assert np.array_equal(d["y"], (d["f"] > 0.5).astype(int))


def test_trivial_detector_above_chance_and_shuffled_at_chance():
    d = synthetic()
    uids = sorted(set(d["unit"].tolist()))
    win_tr = windows_of(d, uids[:4], 16)
    win_te = windows_of(d, uids[4:], 16)
    healthy = np.array([w["f"] < 0.3 for w in win_tr])
    bank = np.stack([w["ctx"] for w in win_tr]).mean(1)[healthy]
    q = np.stack([w["ctx"] for w in win_te]).mean(1)
    y = np.array([w["f"] > 0.5 for w in win_te]).astype(int)
    s = knn_scores(bank, q, 3)
    assert roc_auc_score(y, s) > 0.5
    rng = np.random.default_rng(0)
    shuffled = [roc_auc_score(y[rng.permutation(len(y))], s) for _ in range(10)]
    assert 0.35 < float(np.mean(shuffled)) < 0.65


def test_grid_select_returns_valid_config():
    d = synthetic()
    uids = sorted(set(d["unit"].tolist()))
    win = windows_of(d, uids[:4], 16)
    x = np.stack([w["ctx"] for w in win]).mean(1)
    healthy = np.array([w["f"] < 0.3 for w in win])
    y = np.array([w["f"] > 0.5 for w in win]).astype(int)
    _, (b, k) = grid_select(x[healthy], x[~healthy], y[~healthy])
    assert b >= 5 and k >= 1
