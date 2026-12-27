"""Stage 1 screen: physics-informed features vs the JEPA protocol on fresh folds.

For one dataset and fold: fit every physics map on healthy TRAIN windows of the
fold only, select bank size/k on VAL with the identical grid used for JEPA and
baselines, and score TEST once. Writes
data/processed_{ds}_rep{fold}/physics/physics_fold{fold}.json.

Usage: python scripts/physics_screen.py fd002 0 [method ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.frozen_config import load_frozen  # noqa: E402
from scripts.night3_sweep import strict_auroc  # noqa: E402
from scripts.night5_fairness import bank_variants, dist, prefix_knn  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.physics_features import METHODS, load_raw, raw_index, window_rows  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)


def run(dataset: str, fold: int, method_names: list[str]) -> dict:
    base = (ROOT / "data" / f"processed_{dataset}_rep{fold}" if fold >= 0
            else ROOT / "data" / f"processed_{dataset}")
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    healthy_rul = cfg["data"]["healthy_rul"]
    raw = load_raw(ROOT / "data" / "raw" / "CMAPSS" / f"train_{dataset.upper()}.txt")
    index = raw_index(raw)
    splits = {s: load_split(s, base) for s in ("train", "val", "test")}
    settings, sensors = {}, {}
    for s, sp in splits.items():
        settings[s], sensors[s] = window_rows(raw, sp["engine"], sp["end_cycle"], index)
    healthy = splits["train"]["rul"] > healthy_rul
    groups = {s: sp["engine"] for s, sp in splits.items()}
    bank_cond = splits["train"]["conditions"][healthy]
    variants = bank_variants(bank_cond, int(healthy.sum()))

    out = {"dataset": dataset, "fold": fold, "healthy_rul": healthy_rul,
           "n_bank": int(healthy.sum()), "selected": {}, "val_auc_selected": {},
           "test": {}, "test_val_scores": {}, "minutes": {}}
    prev = base / "physics" / f"physics_fold{fold}.json"
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        for key in ("selected", "val_auc_selected", "test", "test_val_scores", "minutes"):
            out[key].update(old.get(key, {}))
    for name in method_names:
        t0 = time.time()
        fm = METHODS[name]()
        fm.fit(sensors["train"][healthy], settings["train"][healthy],
               groups["train"][healthy])
        feats = {s: fm.transform(sensors[s], settings[s], groups[s])
                 for s in ("train", "val", "test")}
        f_bank = feats["train"][healthy]
        d_val = dist(f_bank, feats["val"])
        grid = {}
        for vname, idx in variants.items():
            kn = prefix_knn(d_val[:, idx], max(K_GRID))
            for k in K_GRID:
                grid[f"{vname}_k{k}"] = strict_auroc(kn[k], splits["val"])
        best = max(grid, key=grid.get)
        vname, k = best.rsplit("_k", 1)
        k = int(k)
        idx = variants[vname]
        v_scores = prefix_knn(d_val[:, idx], k)[k]
        t_scores = prefix_knn(dist(f_bank[idx], feats["test"]), k)[k]
        out["selected"][name] = best
        out["val_auc_selected"][name] = grid[best]
        out["test"][name] = strict_auroc(t_scores, splits["test"])
        cl = splits["test"]["clear"].astype(bool)
        vl = splits["val"]["clear"].astype(bool)
        out["test_val_scores"][name] = {
            "test": t_scores[cl].tolist(), "test_y": splits["test"]["y"][cl].tolist(),
            "test_engine": splits["test"]["engine"][cl].tolist(),
            "val": v_scores[vl].tolist(), "val_y": splits["val"]["y"][vl].tolist(),
        }
        rng = np.random.default_rng(0)
        shuffled = strict_auroc(t_scores, {"y": rng.permutation(splits["test"]["y"]),
                                          "clear": splits["test"]["clear"]})
        out["test_val_scores"][name]["shuffled_auroc"] = float(shuffled)
        out["minutes"][name] = (time.time() - t0) / 60
        print(f"[{dataset} f{fold}] {name}: {best} val {grid[best]:.4f} "
              f"test {out['test'][name]:.4f} shuffled {shuffled:.3f} "
              f"({out['minutes'][name]:.1f} min)", flush=True)
    p = base / "physics"
    p.mkdir(exist_ok=True)
    (p / f"physics_fold{fold}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    dataset = sys.argv[1]
    fold = int(sys.argv[2])
    names = sys.argv[3:] or list(METHODS)
    load_frozen()
    run(dataset, fold, names)
