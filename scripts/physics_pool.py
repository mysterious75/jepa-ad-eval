"""Pool physics screen results across folds and pair them against JEPA/baselines.

Usage: python scripts/physics_pool.py fd002
Reads data/processed_{ds}_rep{f}/physics/physics_fold{f}.json and the matching
replication_fold{f}.json (same fold, same windows), pools test windows with
engine offsets fold*10000, and runs the paired engine bootstrap (B=2000) of
each physics method against jepa / rndenc / raw_fut / pca32.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night3_sweep import strict_auroc  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

B = 2000


def fast_paired_bootstrap(a: np.ndarray, b: np.ndarray, split: dict,
                          rng: np.random.Generator) -> dict:
    """Same procedure as scripts.night2_gate.paired_bootstrap (engine resample,
    AUROC difference, percentile CI) with engine indices precomputed."""
    engines, inv = np.unique(split["engine"], return_inverse=True)
    order = np.argsort(inv)
    sizes = np.bincount(inv)
    starts = np.r_[0, np.cumsum(sizes)]
    idx_by_engine = [order[starts[i]:starts[i + 1]] for i in range(len(engines))]
    y, clear = split["y"], split["clear"].astype(bool)
    diffs = []
    for _ in range(B):
        pick = rng.integers(0, len(engines), len(engines))
        idx = np.concatenate([idx_by_engine[i] for i in pick])
        mask = clear[idx]
        yy = y[idx][mask]
        if len(np.unique(yy)) < 2:
            continue
        diffs.append(roc_auc_score(yy, a[idx][mask]) - roc_auc_score(yy, b[idx][mask]))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "frac_positive": float((diffs > 0).mean()), "n_valid": int(len(diffs))}


def main(dataset: str) -> dict:
    physics, repl = {}, {}
    for f in range(5):
        pp = ROOT / "data" / f"processed_{dataset}_rep{f}" / "physics" / f"physics_fold{f}.json"
        rp = (ROOT / "data" / f"processed_{dataset}_rep{f}" / "replication"
              / f"replication_fold{f}.json")
        if pp.exists() and rp.exists():
            physics[f] = json.loads(pp.read_text(encoding="utf-8"))
            repl[f] = json.loads(rp.read_text(encoding="utf-8"))
    if not physics:
        raise SystemExit("no folds with both physics and replication JSONs")
    folds = sorted(physics)
    methods = sorted(set.intersection(*(set(physics[f]["test_val_scores"])
                                        for f in folds)))
    out = {"dataset": dataset, "folds": folds, "methods": {}}
    stack = {}
    for src, names in (("physics", methods),
                       ("repl", ["jepa", "rndenc", "raw_fut", "pca32"])):
        for m in names:
            y, eng, sc = [], [], []
            for f in folds:
                j = physics[f] if src == "physics" else repl[f]
                s = j["test_val_scores"][m]
                y.extend(s["test_y"])
                eng.extend([e + f * 10000 for e in s["test_engine"]])
                sc.extend(s["test"])
            stack[m] = (np.array(y), np.array(eng), np.array(sc))
    split = {"y": stack[methods[0]][0], "engine": stack[methods[0]][1],
             "clear": np.ones(len(stack[methods[0]][0]), bool)}
    for m in methods:
        y, eng, sc = stack[m]
        r = {"auroc": strict_auroc(sc, {"y": y, "clear": split["clear"]})}
        for base in ("jepa", "rndenc", "raw_fut"):
            rng = np.random.default_rng(0)
            r[f"vs_{base}"] = fast_paired_bootstrap(sc, stack[base][2], split, rng)
        out["methods"][m] = r
        print(f"{m:18s} AUROC {r['auroc']:.4f}  " + "  ".join(
            f"vs {b} {r[f'vs_{b}']['mean_diff']:+.4f} "
            f"[{r[f'vs_{b}']['ci95'][0]:+.4f},{r[f'vs_{b}']['ci95'][1]:+.4f}]"
            for b in ("jepa", "rndenc", "raw_fut")))
    p = ROOT / "data" / f"processed_{dataset}" / "physics"
    p.mkdir(parents=True, exist_ok=True)
    (p / "physics_pooled.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main(sys.argv[1])
