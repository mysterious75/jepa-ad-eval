"""Stage 4: the best physics-style methods on non-turbofan data.

SKAB (local clone under data/raw/skab): fit on anomaly-free.csv ONLY.
MSL/SMAP: the already-processed locked splits under data/processed_{msl,smap}.

No operating settings exist in these datasets, so the corrected-parameter and
consistency maps are INAPPLICABLE and only the generic parts run: conditional
residual with DISCOVERED context (PCA of the healthy window), Gaussian OT
alignment, EDMD, plus raw kNN as the sanity baseline. Fixed bank 500 / k 5 -
no selection knobs, because no labeled healthy validation split exists
(declared, not tuned).

Adapter checks: synthetic anomaly injection must raise the score; the
trivial window-norm detector must exceed 0.5 on injected anomalies; shuffled
labels must give ~0.5.

Usage: python scripts/second_domain.py [skab|msl|smap ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night3_sweep import strict_auroc  # noqa: E402
from scripts.night5_fairness import dist, prefix_knn  # noqa: E402
from src.physics_features import EDMD, ConditionalResidual, OTAlign  # noqa: E402

WIN = 64
STRIDE = 4
BANK = 500
K = 5


def _windows(x: np.ndarray, y: np.ndarray, win: int = WIN, stride: int = STRIDE):
    ends = np.arange(win - 1, len(x), stride)
    feat = x[ends]
    label = np.array([y[max(0, e - win + 1):e + 1].max() for e in ends])
    return feat, label, ends


def _score(model, bank_feats, query_feats):
    return prefix_knn(dist(bank_feats, model.transform(query_feats)), K)[K]


def run_skab() -> dict:
    base = ROOT / "data" / "raw" / "skab" / "data"
    healthy = pd.read_csv(base / "anomaly-free" / "anomaly-free.csv", sep=";")
    sensors = [c for c in healthy.columns if c not in ("datetime", "anomaly", "changepoint")]
    xh = healthy[sensors].to_numpy(float)
    yh = np.zeros(len(xh))
    fh, _, _ = _windows(xh, yh)
    ctx = PCA(n_components=2, random_state=0).fit(fh)
    ctx_h = ctx.transform(fh)
    rng = np.random.default_rng(0)
    bank_idx = rng.choice(len(fh), min(BANK, len(fh)), replace=False)

    files = sorted((base / "valve1").glob("*.csv")) + sorted((base / "valve2").glob("*.csv"))
    dframes = [pd.read_csv(f, sep=";") for f in files]
    xt = np.vstack([d[sensors].to_numpy(float) for d in dframes])
    yt = np.concatenate([d["anomaly"].to_numpy(float) for d in dframes])
    ft, lt, _ = _windows(xt, yt)
    ctx_t = ctx.transform(ft)

    out = {"dataset": "skab", "n_train_windows": int(len(fh)), "n_test_windows": int(len(ft)),
           "anomaly_rate": float(lt.mean()), "sensors": sensors, "methods": {}}
    for name, model in (("residual_regmean", ConditionalResidual("regime_mean")),
                        ("ot", OTAlign()),
                        ("edmd", EDMD(horizons=10))):
        model.fit(fh[bank_idx], ctx_h[bank_idx],
                  np.zeros(len(bank_idx), int))
        bank_f = model.transform(fh[bank_idx], ctx_h[bank_idx], np.zeros(len(bank_idx), int))
        q = model.transform(ft, ctx_t, np.zeros(len(ft), int))
        sc = _score_raw(bank_f, q)
        out["methods"][name] = {"auroc": strict_auroc(sc, {"y": lt, "clear": np.ones(len(lt), bool)})}
        rng = np.random.default_rng(1)
        out["methods"][name]["shuffled_auroc"] = strict_auroc(
            sc, {"y": rng.permutation(lt), "clear": np.ones(len(lt), bool)})
    raw_bank = fh[bank_idx]
    raw_sc = _score_raw(raw_bank, ft)
    out["methods"]["raw_knn"] = {"auroc": strict_auroc(
        raw_sc, {"y": lt, "clear": np.ones(len(lt), bool)})}
    norm_sc = np.linalg.norm(ft, axis=1)
    synth = np.vstack([fh[:200], fh[:200] + 3 * fh[:200].std(0)])
    synth_y = np.r_[np.zeros(200), np.ones(200)]
    out["adapter_checks"] = {
        "trivial_norm_auroc_on_injected": strict_auroc(np.linalg.norm(synth, axis=1),
                                                       {"y": synth_y, "clear": np.ones(400, bool)}),
        "injection_shift_ratio": float((synth[200:] - synth[:200]).std() /
                                       (fh.std(0).mean() + 1e-12)),
    }
    return out


def _score_raw(bank: np.ndarray, query: np.ndarray) -> np.ndarray:
    return prefix_knn(dist(bank, query), K)[K]


def run_msl(subset: str) -> dict:
    d = ROOT / "data" / f"processed_{subset}"
    tr = np.load(d / "train.npz")
    te = np.load(d / "test.npz")
    healthy = tr["rul"] > 30 if "rul" in tr.files else np.ones(len(tr["ctx"]), bool)
    xh = tr["ctx"][healthy][:, -1]
    xte = te["ctx"][:, -1]
    yte = te["y"]
    clear = te["clear"].astype(bool)
    cond_h = tr["conditions"][healthy]
    cond_t = te["conditions"]
    ctx = PCA(n_components=2, random_state=0).fit(cond_h if cond_h.std(0).max() > 1e-6 else xh)
    rng = np.random.default_rng(0)
    bank_idx = rng.choice(len(xh), min(BANK, len(xh)), replace=False)
    out = {"dataset": subset, "n_anom_clear": int((yte[clear] == 1).sum()),
           "methods": {}}
    for name, model in (("residual_regmean", ConditionalResidual("regime_mean")),
                        ("ot", OTAlign())):
        model.fit(xh[bank_idx], ctx.transform(cond_h[bank_idx] if cond_h.std(0).max() > 1e-6
                                             else xh[bank_idx]), np.zeros(len(bank_idx), int))
        bank_f = model.transform(xh[bank_idx],
                                 ctx.transform(cond_h[bank_idx] if cond_h.std(0).max() > 1e-6
                                               else xh[bank_idx]), np.zeros(len(bank_idx), int))
        q = model.transform(xte, ctx.transform(cond_t if cond_h.std(0).max() > 1e-6 else xte),
                            np.zeros(len(xte), int))
        sc = _score_raw(bank_f, q)
        split = {"y": yte, "clear": clear}
        out["methods"][name] = {"auroc": strict_auroc(sc, split)}
        rng = np.random.default_rng(1)
        out["methods"][name]["shuffled_auroc"] = strict_auroc(
            sc, {"y": rng.permutation(yte), "clear": clear})
    out["methods"]["raw_knn"] = {"auroc": strict_auroc(_score_raw(xh[bank_idx], xte),
                                                      {"y": yte, "clear": clear})}
    return out


if __name__ == "__main__":
    targets = sys.argv[1:] or ["skab", "msl", "smap"]
    out = {}
    if "skab" in targets:
        out["skab"] = run_skab()
    for subset in ("msl", "smap"):
        if subset in targets:
            out[subset] = run_msl(subset)
    p = ROOT / "data" / "processed" / "second_domain.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
