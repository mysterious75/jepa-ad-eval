"""B1: information-matched baselines - give every method the same access to the
operating settings, with the same 30-cell val-only bank/k grid.

Variants per family (raw kNN, random encoder, JEPA embeddings):
  plain       - the Night-7 baseline as-is
  ops_concat  - operating settings (altitude, Mach, TRA; z-scored on healthy train)
                concatenated to the feature vector, each op channel scaled to the
                median per-dimension std of the feature block (one fixed rule for
                every method, no per-method tuning)
  residual    - feature minus the healthy-train per-regime mean (the same
                conditioning idea as the physics residual, applied to embeddings)
The per-regime bank is already inside the grid (stride4 + regimebal variants).

Usage: python scripts/audit2_infofair.py fd002 0
Output: data/processed_{ds}_rep{fold}/audit2/infofair_fold{fold}.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.frozen_config import load_frozen  # noqa: E402
from scripts.night3_sweep import strict_auroc  # noqa: E402
from scripts.night5_fairness import bank_variants, dist, prefix_knn  # noqa: E402
from scripts.night4_screen import pooled  # noqa: E402
from scripts.replication import fold_dirs  # noqa: E402
from src.physics_features import load_raw, raw_index, window_rows  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import set_seed  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)


def fit_regime_means(x, regime):
    means = {}
    for r in np.unique(regime):
        means[r] = x[regime == r].mean(axis=0)
    return means


def apply_regime_means(x, regime, means):
    out = x.copy()
    for r, m in means.items():
        sel = regime == r
        out[sel] -= m
    return out


def main(dataset, fold):
    load_frozen()
    dirs = fold_dirs(dataset, fold)
    cfg = load_config(str(dirs["config"]))
    healthy_rul = cfg["data"]["healthy_rul"]
    train, val, test = load_split("train", dirs["base"]), load_split("val", dirs["base"]), \
        load_split("test", dirs["base"])
    healthy = train["rul"] > healthy_rul

    raw = load_raw(ROOT / "data" / "raw" / "CMAPSS" / f"train_{dataset.upper()}.txt")
    index = raw_index(raw)
    settings = {s: window_rows(raw, sp["engine"], sp["end_cycle"], index)[0]
                for s, sp in (("train", train), ("val", val), ("test", test))}
    from sklearn.cluster import KMeans
    centers = KMeans(n_clusters=6, random_state=0, n_init=10).fit(
        settings["train"][healthy]).cluster_centers_

    def to_regime(st):
        return np.argmin(((st[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)

    regime = {s: to_regime(settings[s]) for s in ("train", "val", "test")}

    seed = 42 + fold
    rep = json.loads((dirs["base"] / "replication" / f"replication_fold{fold}.json")
                     .read_text(encoding="utf-8"))
    ckpt = dirs["ckpt"] / f"night3-{dataset}-s{seed}-ep{rep['selected_epoch']}.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(cfg["model"], in_features=len(ck["feature_names"]),
                        ema_momentum=cfg["train"]["ema_momentum"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    set_seed(seed)
    rand = build_model(cfg["model"], in_features=len(ck["feature_names"]),
                       ema_momentum=cfg["train"]["ema_momentum"])
    rand.eval()

    feats = {}
    for name, sp in (("bank", {"ctx": train["ctx"][healthy], "fut": train["fut"][healthy],
                               "conditions": train["conditions"][healthy]}),
                     ("val", val), ("test", test)):
        feats[f"raw_fut__{name}"] = np.ascontiguousarray(
            sp["fut"].reshape(len(sp["fut"]), -1), np.float32)
        feats[f"jepa__{name}"] = pooled(model, sp["fut"], sp["conditions"])
        feats[f"rndenc__{name}"] = pooled(rand, sp["fut"], sp["conditions"])

    ops_mean = settings["train"][healthy].mean(axis=0)
    ops_std = settings["train"][healthy].std(axis=0) + 1e-8
    ops = {s: (settings[s] - ops_mean) / ops_std for s in ("train", "val", "test")}
    ops = {s: v[healthy] if s == "train" else v for s, v in ops.items()}

    variants = bank_variants(settings["train"][healthy], int(healthy.sum()))
    out = {"dataset": dataset, "fold": fold, "selected": {}, "val_auc_selected": {},
           "test": {}, "test_val_scores": {}, "minutes": {}}
    for family in ("raw_fut", "rndenc", "jepa"):
        base = {n: feats[f"{family}__{n}"] for n in ("bank", "val", "test")}
        scale = float(np.median(base["bank"].std(axis=0))) + 1e-8
        rmeans = fit_regime_means(base["bank"], regime["train"][healthy])
        view = {
            "plain": {n: base[n] for n in base},
            "ops_concat": {n: np.hstack([base[n], ops["train" if n == "bank" else n] * scale])
                           for n in base},
            "residual": {n: apply_regime_means(base[n],
                                              regime["train"][healthy] if n == "bank" else regime[n],
                                              rmeans) for n in base},
        }
        for vname, vf in view.items():
            t0 = time.time()
            name = f"{family}__{vname}"
            d_val = dist(vf["bank"], vf["val"])
            grid = {}
            for bname, idx in variants.items():
                kn = prefix_knn(d_val[:, idx], max(K_GRID))
                for k in K_GRID:
                    grid[f"{bname}_k{k}"] = strict_auroc(kn[k], val)
            best = max(grid, key=grid.get)
            bname, k = best.rsplit("_k", 1)
            k = int(k)
            idx = variants[bname]
            v_scores = prefix_knn(d_val[:, idx], k)[k]
            t_scores = prefix_knn(dist(vf["bank"][idx], vf["test"]), k)[k]
            out["selected"][name] = best
            out["val_auc_selected"][name] = grid[best]
            out["test"][name] = strict_auroc(t_scores, test)
            cl = test["clear"].astype(bool)
            vl = val["clear"].astype(bool)
            out["test_val_scores"][name] = {
                "test": t_scores[cl].tolist(), "test_y": test["y"][cl].tolist(),
                "test_engine": test["engine"][cl].tolist(),
                "val": v_scores[vl].tolist(), "val_y": val["y"][vl].tolist()}
            out["minutes"][name] = (time.time() - t0) / 60
            print(f"[{dataset} f{fold}] {name}: {best} val {grid[best]:.4f} "
                  f"test {out['test'][name]:.4f} ({out['minutes'][name]:.1f} min)", flush=True)
    p = dirs["base"] / "audit2"
    p.mkdir(exist_ok=True)
    (p / f"infofair_fold{fold}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
