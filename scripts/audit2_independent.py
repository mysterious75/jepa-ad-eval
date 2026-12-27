"""A4: from-scratch reimplementation of the physics conditional residual and raw kNN.

Uses project code ONLY for data loading (src.data_pipeline.load_split) and the
split files. Everything else is written here: standardization, KMeans regimes,
per-regime means, kNN distances, the bank/k grid, AUROC (src.audit2_stats, also
written from scratch).

    python scripts/audit2_independent.py fd002 0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import auroc_rank  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)
SIZES = (100, 250, 500, 1000, 2000)


def knn_prefix(d_bank, X, kmax):
    """Prefix kNN mean distances for k=1..kmax (own implementation, chunked)."""
    out = np.empty((len(X), kmax))
    for i in range(0, len(X), 512):
        chunk = X[i:i + 512]
        d = np.sqrt(((chunk[:, None, :] - d_bank[None]) ** 2).sum(-1)) if len(d_bank) < 600 else None
        if d is None:
            d = np.empty((len(chunk), len(d_bank)))
            for j in range(len(d_bank)):
                d[:, j] = np.sqrt(((chunk - d_bank[j]) ** 2).sum(1))
        d.sort(axis=1)
        out[i:i + 512] = np.cumsum(d[:, :kmax], axis=1) / np.arange(1, kmax + 1)
    return out


def bank_sets(cond, n, rng):
    out = {}
    for size in SIZES:
        if size < n:
            out[f"size{size}"] = np.sort(rng.choice(n, size, replace=False))
    out["all"] = np.arange(n)
    out["stride4"] = np.arange(0, n, 4)
    from sklearn.cluster import KMeans
    reg = KMeans(6, random_state=0, n_init=10).fit(cond).labels_
    keep = []
    for r in np.unique(reg):
        idx = np.flatnonzero(reg == r)
        keep.extend(rng.choice(idx, min(500, len(idx)), replace=False).tolist())
    out["regimebal"] = np.array(sorted(keep))
    return out


def grid_select(d_bank, d_val, val_y, variants):
    grid = {}
    kn = knn_prefix(d_bank, d_val, max(K_GRID))
    for name, idx in variants.items():
        sub = d_bank[idx]
        kns = knn_prefix(sub, d_val, max(K_GRID)) if name != "all" else kn
        for k in K_GRID:
            grid[f"{name}_k{k}"] = auroc_rank(val_y, kns[:, k - 1])
    best = max(grid, key=grid.get)
    name, k = best.rsplit("_k", 1)
    return best, int(k), variants[name], grid[best]


def main(dataset, fold):
    base = ROOT / "data" / f"processed_{dataset}_rep{fold}"
    train, val, test = load_split("train", base), load_split("val", base), load_split("test", base)
    healthy = train["rul"] > 125
    raw = np.loadtxt(ROOT / "data" / "raw" / "CMAPSS" / f"train_{dataset.upper()}.txt")
    index = {(int(u), int(c)): i for i, (u, c) in enumerate(zip(raw[:, 0], raw[:, 1]))}

    def rows(sp):
        return np.array([index[(int(e), int(c))] for e, c in zip(sp["engine"], sp["end_cycle"])])

    r_train, r_val, r_test = rows(train), rows(val), rows(test)
    settings = {"train": raw[r_train, 2:5], "val": raw[r_val, 2:5], "test": raw[r_test, 2:5]}
    sensors = {"train": raw[r_train, 5:26], "val": raw[r_val, 5:26], "test": raw[r_test, 5:26]}

    # own standardization: healthy train windows only
    mu = sensors["train"][healthy].mean(0)
    sd = sensors["train"][healthy].std(0) + 1e-8
    z = {s: (v - mu) / sd for s, v in sensors.items()}

    from sklearn.cluster import KMeans
    km = KMeans(6, random_state=0, n_init=10).fit(settings["train"][healthy])
    regime = {s: km.predict(settings[s]) for s in settings}
    rmeans = {r: z["train"][healthy][regime["train"][healthy] == r].mean(0)
              for r in range(6)}
    resid = {s: z[s] - np.stack([rmeans[r] for r in regime[s]]) for s in z}

    rng = np.random.default_rng(0)
    variants = bank_sets(settings["train"][healthy], int(healthy.sum()), rng)
    y_val = val["clear"].astype(bool)
    val_y = val["y"][y_val]

    # --- physics residual ---
    best, k, idx, val_auc = grid_select(resid["train"][healthy], resid["val"][y_val], val_y, variants)
    bank = resid["train"][healthy][idx]
    test_scores = knn_prefix(bank, resid["test"], k)[:, k - 1]
    own_phys = auroc_rank(test["y"][test["clear"].astype(bool)],
                         test_scores[test["clear"].astype(bool)])

    # --- raw kNN ---
    raw_x = {s: sp["fut"].reshape(len(sp["fut"]), -1)
             for s, sp in (("train", train), ("val", val), ("test", test))}
    best_raw, k_raw, idx_raw, val_auc_raw = grid_select(raw_x["train"][healthy], raw_x["val"][y_val],
                                                       val_y, variants)
    raw_scores = knn_prefix(raw_x["train"][healthy][idx_raw], raw_x["test"], k_raw)[:, k_raw - 1]
    own_raw = auroc_rank(test["y"][test["clear"].astype(bool)],
                         raw_scores[test["clear"].astype(bool)])

    phys = json.loads((base / "physics" / f"physics_fold{fold}.json").read_text(encoding="utf-8"))
    rep = json.loads((base / "replication" / f"replication_fold{fold}.json")
                     .read_text(encoding="utf-8"))
    out = {"dataset": dataset, "fold": fold,
           "physics_own": own_phys, "physics_project": phys["test"]["1b_regmean"],
           "physics_own_config": best, "physics_project_config": phys["selected"]["1b_regmean"],
           "raw_own": own_raw, "raw_project": rep["test"]["raw_fut"],
           "raw_own_config": best_raw, "raw_project_config": rep["selected"]["raw_fut"]["config"],
           "raw_val_auc_own": val_auc_raw}
    print(json.dumps(out, indent=1), flush=True)
    p = ROOT / "data" / "processed_fd002" / "audit2"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"independent_{dataset}_fold{fold}.json").write_text(json.dumps(out, indent=1),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
