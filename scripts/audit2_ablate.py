"""B2: ablation of the physics conditional residual - what carries the gain.

Variants (same 30-cell val-only grid, same bank rule, one config each):
  primary     all sensors, f on (altitude, Mach, TRA)   [= 1b_regmean, from JSON]
  no_tra      regimes from (altitude, Mach) only
  alt_only    regimes from altitude only
  mach_only   regimes from Mach only
  resid_raw   residual features concatenated with standardized raw sensors
  info5       the 5 sensors with the best VAL kNN AUROC (val-chosen subset)

    python scripts/audit2_ablate.py fd002 0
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


def grid_run(f_bank, f_val, val, f_test, test, variants):
    d_val = dist(f_bank, f_val)
    grid = {}
    for name, idx in variants.items():
        kn = prefix_knn(d_val[:, idx], max(K_GRID))
        for k in K_GRID:
            grid[f"{name}_k{k}"] = strict_auroc(kn[k], val)
    best = max(grid, key=grid.get)
    name, k = best.rsplit("_k", 1)
    k = int(k)
    idx = variants[name]
    t = prefix_knn(dist(f_bank[idx], f_test), k)[k]
    return best, grid[best], strict_auroc(t, test), t


def main(dataset, fold):
    base = ROOT / "data" / f"processed_{dataset}_rep{fold}"
    splits = {s: load_split(s, base) for s in ("train", "val", "test")}
    raw = load_raw(ROOT / "data" / "raw" / "CMAPSS" / f"train_{dataset.upper()}.txt")
    index = raw_index(raw)
    settings, sensors = {}, {}
    for s, sp in splits.items():
        settings[s], sensors[s] = window_rows(raw, sp["engine"], sp["end_cycle"], index)
    healthy_rul = 125
    healthy = splits["train"]["rul"] > healthy_rul
    groups = {s: sp["engine"] for s, sp in splits.items()}
    variants = bank_variants(settings["train"][healthy], int(healthy.sum()))

    def view(set_sel=None, sensor_sel=None):
        st = {s: (settings[s] if set_sel is None else settings[s][:, set_sel]) for s in settings}
        sn = {s: (sensors[s] if sensor_sel is None else sensors[s][:, sensor_sel])
              for s in sensors}
        fm = ConditionalResidual().fit(sn["train"][healthy], st["train"][healthy],
                                       groups["train"][healthy])
        return {s: fm.transform(sn[s], st[s], groups[s]) for s in splits}, fm, sn, st

    out = {"dataset": dataset, "fold": fold, "variants": {}}

    for name, set_sel, sensor_sel in (
            ("no_tra", [0, 1], None), ("alt_only", [0], None), ("mach_only", [1], None)):
        feats, _, _, _ = view(set_sel, sensor_sel)
        best, vauc, tauc, _ = grid_run(feats["train"][healthy], feats["val"], splits["val"],
                                      feats["test"], splits["test"], variants)
        out["variants"][name] = {"config": best, "val": vauc, "test": tauc}
        print(f"[{dataset} f{fold}] {name}: {best} val {vauc:.4f} test {tauc:.4f}", flush=True)

    feats, fm, sn, st = view()
    z = {s: (sn[s] - sn["train"][healthy].mean(0)) / (sn["train"][healthy].std(0) + 1e-8)
         for s in sn}
    fr = {s: np.hstack([feats[s], z[s]]) for s in splits}
    best, vauc, tauc, _ = grid_run(fr["train"][healthy], fr["val"], splits["val"],
                                  fr["test"], splits["test"], variants)
    out["variants"]["resid_raw"] = {"config": best, "val": vauc, "test": tauc}
    print(f"[{dataset} f{fold}] resid_raw: {best} val {vauc:.4f} test {tauc:.4f}", flush=True)

    # val-chosen sensor subset (k=20, bank size500 fixed for the ranking only)
    bank = feats["train"][healthy]
    idx500 = variants.get("size500", variants["all"])
    d_val = dist(bank[idx500], feats["val"])
    kn = prefix_knn(d_val, 20)[20]
    single = []
    for j in range(sn["val"].shape[1]):
        dv = dist(bank[idx500][:, j:j + 1], feats["val"][:, j:j + 1])
        single.append(strict_auroc(prefix_knn(dv, 20)[20], splits["val"]))
    top5 = list(np.argsort(single)[::-1][:5])
    feats5, _, _, _ = view(None, top5)
    best, vauc, tauc, _ = grid_run(feats5["train"][healthy], feats5["val"], splits["val"],
                                  feats5["test"], splits["test"], variants)
    out["variants"]["info5"] = {"config": best, "val": vauc, "test": tauc,
                               "sensors": [int(x) for x in top5]}
    print(f"[{dataset} f{fold}] info5 {top5}: {best} val {vauc:.4f} test {tauc:.4f}", flush=True)

    p = base / "audit2"
    p.mkdir(exist_ok=True)
    (p / f"ablate_fold{fold}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
