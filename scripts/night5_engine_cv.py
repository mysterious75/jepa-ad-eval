"""W1c: engine-level 5-fold CV of score quality (narrows CIs on small holdouts).

No training and no selection: takes each method's VAL-selected (bank, k) from
night5_fairness.json, scores the locked test engines, then reports mean +- std of
pooled AUROC across 5 engine folds (folds are partitions of test engines only,
so this is an aggregation, not a new selection).

Usage: python scripts/night5_engine_cv.py fd001 [fd003 ...]
Output: appended to data/processed_{ds}/night5/night5_fairness.json under "engine_cv"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night5_fairness import SEEDS, bank_variants, dist, prefix_knn  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402


def fold_cv(score: np.ndarray, split: dict, n_folds: int = 5, seed: int = 0) -> dict:
    engines = np.unique(split["engine"])
    rng = np.random.default_rng(seed)
    rng.shuffle(engines)
    folds = np.array_split(engines, n_folds)
    aucs = []
    for f in folds:
        m = split["clear"].astype(bool) & np.isin(split["engine"], f)
        y = split["y"][m]
        if len(np.unique(y)) > 1:
            aucs.append(roc_auc_score(y, score[m]))
    return {"mean": float(np.mean(aucs)), "std": float(np.std(aucs)), "folds": len(aucs)}


def main() -> None:
    for dataset in sys.argv[1:]:
        d = ROOT / "data" / f"processed_{dataset}"
        fair = json.loads((d / "night5" / "night5_fairness.json").read_text(encoding="utf-8"))
        feats = np.load(d / "night5" / "night5_features.npz")
        test = load_split("test", d)
        variants = bank_variants(feats["raw_ctx__bank"], len(feats["raw_ctx__bank"]))
        methods = {"jepa": [f"jepa_s{s}" for s in SEEDS], "rndenc": [f"rndenc_s{s}" for s in SEEDS],
                   "raw_fut": ["raw_fut"], "raw_ctx": ["raw_ctx"], "pca32": ["pca32"]}
        out = {}
        for method, names in methods.items():
            names = [n for n in names if f"{n}__bank" in feats.files]
            vname, k = fair["selected"][method].rsplit("_k", 1)
            k = int(k)
            idx = variants[vname]
            scores = [prefix_knn(dist(feats[f"{n}__bank"][idx], feats[f"{n}__test"]), k)[k]
                      for n in names]
            cv = fold_cv(np.mean(scores, axis=0), test)
            out[method] = cv
            print(dataset, method, cv)
        fair["engine_cv"] = out
        (d / "night5" / "night5_fairness.json").write_text(json.dumps(fair, indent=1),
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
