"""A3 controls for the physics method (FD002 fold 0):

1. honest AUROC (selected config, val-only selection);
2. deliberate leak: fit f and the bank on ALL engines incl. val/test healthy
   windows -> how far the leaky number rises above the honest one;
3. injected monotone degradation into a held-out val engine (healthy window
   sequence) -> first-alert delay in cycles at the val 99.5th-percentile
   threshold.

    python scripts/audit2_controls.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.night5_fairness import bank_variants, dist, prefix_knn  # noqa: E402
from scripts.night3_sweep import strict_auroc  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.physics_features import ConditionalResidual, load_raw, raw_index, window_rows  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)


def main():
    dataset, fold = "fd002", 0
    base = ROOT / "data" / f"processed_{dataset}_rep{fold}"
    splits = {s: load_split(s, base) for s in ("train", "val", "test")}
    raw = load_raw(ROOT / "data" / "raw" / "CMAPSS" / f"train_{dataset.upper()}.txt")
    index = raw_index(raw)
    settings, sensors = {}, {}
    for s, sp in splits.items():
        settings[s], sensors[s] = window_rows(raw, sp["engine"], sp["end_cycle"], index)
    healthy = splits["train"]["rul"] > 125
    variants = bank_variants(settings["train"][healthy], int(healthy.sum()))

    def score(fm, bank):
        f = {s: fm.transform(sensors[s], settings[s], splits[s]["engine"]) for s in splits}
        d_val = dist(bank, f["val"])
        d_test = dist(bank, f["test"])
        grid = {}
        for name, idx in variants.items():
            kn = prefix_knn(d_val[:, idx], max(K_GRID))
            for k in K_GRID:
                grid[f"{name}_k{k}"] = strict_auroc(kn[k], splits["val"])
        best = max(grid, key=grid.get)
        name, k = best.rsplit("_k", 1)
        k = int(k)
        idx = variants[name]
        t = prefix_knn(d_test[:, idx], k)[k]
        v = prefix_knn(d_val[:, idx], k)[k]
        return best, strict_auroc(t, splits["test"]), t, v, f

    fm = ConditionalResidual().fit(sensors["train"][healthy], settings["train"][healthy],
                                   splits["train"]["engine"][healthy])
    honest_cfg, honest, t_scores, v_scores, feats = score(fm, feats_bank := None) if False else (None, None, None, None, None)
    feats = {s: fm.transform(sensors[s], settings[s], splits[s]["engine"]) for s in splits}
    bank = feats["train"][healthy]
    honest_cfg, honest, t_scores, v_scores, _ = score(fm, bank)

    # deliberate leak: fit and bank see every engine (val/test healthy windows incl.)
    all_sens = np.vstack([sensors[s] for s in splits])
    all_set = np.vstack([settings[s] for s in splits])
    all_eng = np.concatenate([splits[s]["engine"] for s in splits])
    all_rul = np.concatenate([splits[s]["rul"] for s in splits])
    fm_leak = ConditionalResidual().fit(all_sens[all_rul > 125], all_set[all_rul > 125],
                                       all_eng[all_rul > 125])
    feats_leak = {s: fm_leak.transform(sensors[s], settings[s], splits[s]["engine"])
                  for s in splits}
    bank_leak = np.vstack([feats_leak["train"][healthy],
                           feats_leak["val"][splits["val"]["rul"] > 125],
                           feats_leak["test"][splits["test"]["rul"] > 125]])
    _, leaky, _, _, _ = score(fm_leak, bank_leak)

    # classic protocol leak: pick bank/k by TEST AUROC instead of val
    f_all = {s: fm.transform(sensors[s], settings[s], splits[s]["engine"]) for s in splits}
    d_val = dist(bank, f_all["val"])
    d_test = dist(bank, f_all["test"])
    grid_test = {}
    for name, idx in variants.items():
        kv = prefix_knn(d_val[:, idx], max(K_GRID))
        kt = prefix_knn(d_test[:, idx], max(K_GRID))
        for k in K_GRID:
            grid_test[f"{name}_k{k}"] = strict_auroc(kt[k], splits["test"])
    best_test = max(grid_test, key=grid_test.get)
    test_selected_leak = grid_test[best_test]

    # injected degradation into a held-out val engine
    veng = splits["val"]["engine"]
    eng = np.unique(veng)[0]
    m = veng == eng
    order = np.argsort(splits["val"]["end_cycle"][m])
    rows = np.flatnonzero(m)[order]
    resid_std = feats["train"][healthy].std(0) + 1e-8
    t0 = len(rows) // 3
    ramp = np.clip((np.arange(len(rows)) - t0) / 30.0, 0, None)
    late = splits["train"]["rul"] < 40
    deg_dir = feats["train"][late].mean(0) - feats["train"][healthy].mean(0)
    f_inj = fm.transform(sensors["val"][rows], settings["val"][rows], veng[rows]) + \
        ramp[:, None] * deg_dir
    d_inj = prefix_knn(dist(bank[variants["size100"]] if "size100" in variants else bank,
                            f_inj), 20)[20]
    thr = np.quantile(v_scores[splits["val"]["clear"].astype(bool)], 0.995)
    hit = np.flatnonzero(d_inj > thr)
    delay = int(hit[0] - t0) if len(hit) else None

    out = {"honest_config": honest_cfg, "honest_auroc": honest,
           "leaky_config": None, "leaky_auroc": leaky,
           "leak_gap": leaky - honest,
           "test_selected_config": best_test,
           "test_selected_leak_auroc": test_selected_leak,
           "test_selected_inflation": test_selected_leak - honest,
           "injection": {"engine": int(eng), "onset_window": int(t0),
                         "n_windows": int(len(rows)), "threshold": float(thr),
                         "first_alert_delay_cycles": delay,
                         "tail_spearman": float(np.corrcoef(
                             np.argsort(np.argsort(d_inj[t0:])),
                             np.argsort(np.argsort(np.arange(len(d_inj) - t0))))[0, 1])}}
    p = ROOT / "data" / "processed_fd002" / "audit2"
    p.mkdir(exist_ok=True)
    (p / "controls_fd002_fold0.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
