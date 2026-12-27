"""A2/A3 leakage guards: each test fails on a specific violation."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline import load_split
from src.physics_features import ConditionalResidual

ROOT = Path(__file__).resolve().parents[1]


def _screen_src():
    return (ROOT / "scripts" / "physics_screen.py").read_text(encoding="utf-8")


def test_fit_sees_only_healthy_train_windows():
    src = _screen_src()
    assert re.search(
        r'fm\.fit\(sensors\["train"\]\[healthy\],\s*settings\["train"\]\[healthy\],\s*groups\["train"\]\[healthy\]\)',
        src), "feature map must be fit on healthy TRAIN windows of TRAIN engines only"


def test_bank_is_healthy_train_only():
    assert 'f_bank = feats["train"][healthy]' in _screen_src()


def test_grid_selection_uses_val_only():
    src = _screen_src()
    head, tail = src.split("best = max", 1)
    assert 'strict_auroc(kn[k], splits["val"])' in head
    assert 'splits["test"]' not in head, "test data must not enter the selection grid"


def test_fold_splits_are_engine_disjoint():
    checked = 0
    for ds in ("fd002", "fd004"):
        for f in range(5):
            base = ROOT / "data" / f"processed_{ds}_rep{f}"
            if not (base / "test.npz").exists():
                continue
            tr, va, te = (set(load_split(s, base)["engine"].tolist())
                          for s in ("train", "val", "test"))
            assert not (tr & va) and not (tr & te) and not (va & te), (ds, f)
            checked += 1
    if checked == 0:
        pytest.skip("processed fold artifacts not available")
    assert checked >= 2


def test_shuffled_label_control_near_chance():
    checked = 0
    for ds in ("fd002", "fd004"):
        for f in range(5):
            p = ROOT / "data" / f"processed_{ds}_rep{f}" / "physics" / f"physics_fold{f}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            for m, sc in d["test_val_scores"].items():
                assert 0.40 <= sc["shuffled_auroc"] <= 0.60, (ds, f, m, sc["shuffled_auroc"])
                checked += 1
    if checked == 0:
        pytest.skip("local per-fold score artifacts not available")
    assert checked > 0


def test_regime_change_is_absorbed_but_raw_is_not():
    # sensor = a linear function of the operating settings + noise.
    # Changing the regime with no degradation must not look anomalous to the
    # conditional residual, while raw windows do look different across regimes.
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [3, 0, 1.0], [0, 3, 2.0]])
    w = rng.normal(0, 1, (3, 4))

    def gen(regime, n):
        st = centers[regime] + rng.normal(0, 0.01, (n, 3))
        return st @ w + rng.normal(0, 0.05, (n, 4)), st

    # fit on all three regimes, as the real train file covers all regimes
    sens, sets = [], []
    for r in range(3):
        s_, st_ = gen(r, 100)
        sens.append(s_)
        sets.append(st_)
    fm = ConditionalResidual().fit(np.vstack(sens), np.vstack(sets),
                                   np.repeat([0, 1, 2], 100))
    norms = []
    raws = []
    ref_raw = None
    for r in range(3):
        s_, st_ = gen(r, 100)
        resid = fm.transform(s_, st_, np.full(100, r))
        norms.append(np.linalg.norm(resid, axis=1).mean())
        if r == 0:
            ref_raw = s_.mean(0)
        raws.append(np.linalg.norm(s_ - ref_raw, axis=1).mean())
    assert max(norms) / min(norms) < 2, f"regime change leaked into the residual: {norms}"
    assert raws[1] / raws[0] > 2 and raws[2] / raws[0] > 2, \
        f"control is meaningless: raw windows are not regime-shifted: {raws}"
