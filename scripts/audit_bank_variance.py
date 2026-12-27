"""B3: bank-sampling variance at each method's frozen (val-selected) config.

Re-draws the bank subset with 20 different sampling seeds (same size / same
regime-balanced rule), scores the locked test split, and reports
mean/std/min/max AUROC per method and dataset. No selection happens here:
the config is frozen from night5_fairness.json.

Output: data/processed_{ds}/audit/audit_bank_variance.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 456, 789, 1011)
N_DRAWS = 20


def draw(vname: str, n: int, cond: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if vname.startswith("size"):
        return np.sort(rng.choice(n, int(vname[4:]), replace=False))
    if vname == "all":
        return np.arange(n)
    if vname == "stride4":
        return np.arange(0, n, 4)
    if vname == "regimebal":
        reg = KMeans(n_clusters=6, random_state=0, n_init=10).fit(cond).labels_
        keep = []
        for r in np.unique(reg):
            idx = np.where(reg == r)[0]
            keep.extend(rng.choice(idx, min(500, len(idx)), replace=False).tolist())
        return np.array(sorted(keep))
    raise SystemExit(vname)


def main() -> None:
    for ds in sys.argv[1:] or ["fd002", "fd004"]:
        d = ROOT / "data" / f"processed_{ds}"
        fair = json.loads((d / "night5" / "night5_fairness.json").read_text(encoding="utf-8"))
        feats = np.load(d / "night5" / "night5_features.npz")
        te = np.load(d / "test.npz")
        m = te["clear"].astype(bool)
        train = np.load(d / "train.npz")
        cond = train["conditions"][train["rul"] > 125]
        out = {}
        for method, names in {
            "jepa": [f"jepa_s{s}" for s in SEEDS],
            "rndenc": [f"rndenc_s{s}" for s in SEEDS],
            "raw_fut": ["raw_fut"],
            "pca32": ["pca32"],
        }.items():
            names = [n for n in names if f"{n}__bank" in feats.files]
            vname, k = fair["selected"][method].rsplit("_k", 1)
            k = int(k)
            aucs = []
            for seed in range(N_DRAWS):
                idx = draw(vname, len(feats["raw_ctx__bank"]), cond, seed)
                scores = []
                for n in names:
                    bank, q = feats[f"{n}__bank"][idx], feats[f"{n}__test"]
                    dist = np.sqrt(np.maximum((q ** 2).sum(1)[:, None]
                                              + (bank ** 2).sum(1)[None, :] - 2 * q @ bank.T,
                                              0.0))
                    ii = np.argpartition(dist, k - 1, axis=1)[:, :k]
                    scores.append(np.take_along_axis(dist, ii, axis=1).mean(1))
                aucs.append(roc_auc_score(te["y"][m], np.mean(scores, axis=0)[m]))
            out[method] = {"config": fair["selected"][method],
                           "mean": float(np.mean(aucs)), "std": float(np.std(aucs)),
                           "min": float(np.min(aucs)), "max": float(np.max(aucs))}
            print(ds, method, {k2: (round(v, 4) if isinstance(v, float) else v)
                               for k2, v in out[method].items()}, flush=True)
        best_base = max(out[b]["max"] for b in ("rndenc", "raw_fut", "pca32"))
        out["verdict"] = {"jepa_min": out["jepa"]["min"], "best_baseline_max": best_base,
                          "robust": bool(out["jepa"]["min"] > best_base)}
        print(ds, "VERDICT", out["verdict"], flush=True)
        (d / "audit").mkdir(exist_ok=True)
        (d / "audit" / "audit_bank_variance.json").write_text(json.dumps(out, indent=1),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
