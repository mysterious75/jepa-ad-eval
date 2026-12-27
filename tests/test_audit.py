"""Audit regression guards: bootstrap correctness and selection/leakage statics."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from scripts.night2_gate import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def _split(n_engines: int = 20, per: int = 50) -> dict:
    engine = np.repeat(np.arange(n_engines), per)
    return {"engine": engine, "clear": np.ones(len(engine), bool),
            "y": (np.arange(len(engine)) % 3 == 0).astype(int)}


def test_bootstrap_identical_methods_gives_zero_ci() -> None:
    split = _split()
    s = np.linspace(0, 1, len(split["y"]))
    r = paired_bootstrap(s, s.copy(), split, np.random.default_rng(0))
    assert r["mean_diff"] == 0.0
    assert r["ci95"] == [0.0, 0.0]
    assert r["n_valid"] > 1900  # B=2000 replicates requested


def test_bootstrap_constant_shift_is_exact() -> None:
    split = _split()
    s = np.linspace(0, 1, len(split["y"]))
    r = paired_bootstrap(s + 0.5, s, split, np.random.default_rng(0))
    # a constant shift can change AUROC through ties only; scores stay order-preserving
    assert abs(r["mean_diff"]) < 1e-9


def test_bootstrap_is_paired_on_engines() -> None:
    """If methods were paired on different resamples, a per-engine anti-correlated
    perturbation would average out; pairing keeps it exact."""
    split = _split()
    base = np.linspace(0, 1, len(split["y"]))
    jepa = base.copy()
    for e in np.unique(split["engine"]):
        idx = split["engine"] == e
        jepa[idx] += 0.01 * (1 if e % 2 else -1)
    r = paired_bootstrap(jepa, base, split, np.random.default_rng(0))
    assert abs(r["mean_diff"]) < 0.01


def test_selection_happens_before_any_test_use_in_fairness() -> None:
    src = (ROOT / "scripts" / "night5_fairness.py").read_text(encoding="utf-8")
    body = src[src.index("def run("):]
    sel = body.index("best = max(grid")
    first_test = body.index("__test")
    assert sel < first_test, "test data referenced before the val-only selection"


def test_bank_features_come_from_train_split_only() -> None:
    src = (ROOT / "scripts" / "night5_fairness.py").read_text(encoding="utf-8")
    block = src[src.index("def load_features"):src.index("def run(")]
    bank_lines = [ln for ln in block.splitlines() if ln.strip().startswith("bank = ")]
    assert bank_lines, "no bank construction found"
    for ln in bank_lines:
        assert "train" in ln
        assert "val[" not in ln and "test[" not in ln


def test_alert_manager_never_sees_future_cycles() -> None:
    from src.alerting.verify import VerifyConfig, run_engine
    cfg = VerifyConfig(alert_threshold=1.0, clear_threshold=0.0, consecutive_hits=1,
                       use_trend=False)
    s = np.array([0.0, 0.0, 2.0, 0.0])
    # first alarm cannot depend on later elements
    assert run_engine(s, cfg)[0] == 2
    assert run_engine(s[:3], cfg)[0] == 2
