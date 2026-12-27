"""D3: robustness of the physics conditional residual to regime misspecification.

FD002 fold 0, honest bank/k frozen (selected on val before perturbation, then
never re-selected). Perturbations apply to query-time operating settings only.

    python scripts/audit2_robustness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.night3_sweep import strict_auroc  # noqa: E402
from scripts.night5_fairness import bank_variants, dist, prefix_knn  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.physics_features import ConditionalResidual, load_raw, raw_index, window_rows  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)


def main():
    base = ROOT / "data" / "processed_fd002_rep0"
    splits = {s: load_split(s, base) for s in ("train", "val", "test")}
    raw = load_raw(ROOT / "data" / "raw" / "CMAPSS" / "train_FD002.txt")
    index = raw_index(raw)
    settings, sensors = {}, {}
    for s, sp in splits.items():
        settings[s], sensors[s] = window_rows(raw, sp["engine"], sp["end_cycle"], index)
    healthy = splits["train"]["rul"] > 125
    fm = ConditionalResidual().fit(sensors["train"][healthy], settings["train"][healthy],
                                   splits["train"]["engine"][healthy])
    feats = {s: fm.transform(sensors[s], settings[s], splits[s]["engine"]) for s in splits}
    bank = feats["train"][healthy]
    variants = bank_variants(settings["train"][healthy], int(healthy.sum()))
    d_val = dist(bank, feats["val"])
    grid = {}
    for name, idx in variants.items():
        kn = prefix_knn(d_val[:, idx], max(K_GRID))
        for k in K_GRID:
            grid[f"{name}_k{k}"] = strict_auroc(kn[k], splits["val"])
    best = max(grid, key=grid.get)
    name, k = best.rsplit("_k", 1)
    k = int(k)
    idx = variants[name]

    def auroc(settings_view):
        f = fm.transform(sensors["test"], settings_view, splits["test"]["engine"])
        return strict_auroc(prefix_knn(dist(bank[idx], f), k)[k], splits["test"])

    std = settings["train"][healthy].std(0)
    mean = settings["train"][healthy].mean(0)
    rng = np.random.default_rng(0)
    n = len(settings["test"])
    t = np.linspace(0, 1, n)
    perms = rng.permutation(n)
    mis = settings["test"].copy()
    sel = rng.random(n) < 0.10
    mis[sel] = settings["test"][perms[sel]]
    cases = {
        "honest": settings["test"],
        "noise_1pct": settings["test"] + 0.01 * std * rng.normal(size=(n, 3)),
        "noise_5pct": settings["test"] + 0.05 * std * rng.normal(size=(n, 3)),
        "drift_5pct": settings["test"] + 0.05 * std * t[:, None],
        "missing_mach": np.column_stack([settings["test"][:, 0], np.full(n, mean[1]),
                                        settings["test"][:, 2]]),
        "unseen_regime": mean + 1.3 * (settings["test"] - mean),
        "mislabel_10pct": mis,
    }
    out = {"dataset": "fd002", "fold": 0, "frozen_config": best, "auroc": {}}
    for cname, sv in cases.items():
        out["auroc"][cname] = auroc(sv)
    out["degradation"] = {c: out["auroc"]["honest"] - v
                          for c, v in out["auroc"].items() if c != "honest"}
    p = ROOT / "data" / "processed_fd002" / "audit2"
    p.mkdir(exist_ok=True)
    (p / "robustness_fd002_fold0.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
