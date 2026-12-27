"""W1: fairness closure - the same bank/k/composition grid for every method.

For each dataset: build features for JEPA (5 seeds, val-selected epoch), random-init
encoder (5 seeds), raw future/context windows, PCA32 and MiniRocket (5 seeds). Then for
EVERY method run the identical grid (bank sizes {100,250,500,1000,2000,all} + stride-4
dedup + regime-balanced), k {1,3,5,10,20}, select on VAL only, and report the selected
setting's test AUROC + paired engine bootstrap vs JEPA.

Features are cached in data/processed_{ds}/night5/night5_features.npz.
Output: data/processed_{ds}/night5/night5_fairness.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans  # noqa: I001
from sklearn.decomposition import PCA
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night2_gate import paired_bootstrap, pooled_auroc  # noqa: E402
from scripts.night4_screen import SEEDS, knn_scores, load_ckpt, pooled  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import set_seed  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)
SIZES = (100, 250, 500, 1000, 2000)


def bank_variants(bank_cond: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Named index subsets of the healthy bank (identical for every method)."""
    rng = np.random.default_rng(0)
    out = {}
    for size in SIZES:
        if size < n:
            out[f"size{size}"] = np.sort(rng.choice(n, size, replace=False))
    out["all"] = np.arange(n)
    out["stride4"] = np.arange(0, n, 4)
    km = KMeans(n_clusters=6, random_state=0, n_init=10).fit(bank_cond)
    reg = km.labels_
    keep = []
    for r in np.unique(reg):
        idx = np.where(reg == r)[0]
        keep.extend(rng.choice(idx, min(500, len(idx)), replace=False).tolist())
    out["regimebal"] = np.array(sorted(keep))
    return out


def prefix_knn(d_bank_query: np.ndarray, k_max: int) -> dict[int, np.ndarray]:
    """Mean distance to the k nearest for every k in K_GRID from one distance matrix."""
    kk = min(k_max, d_bank_query.shape[1])
    idx = np.argpartition(d_bank_query, kk - 1, axis=1)[:, :kk]
    dk = np.sort(np.take_along_axis(d_bank_query, idx, axis=1), axis=1)
    out = {}
    for k in K_GRID:
        out[k] = dk[:, :min(k, kk)].mean(1) if k <= kk else None
    return out


def dist(bank: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum((query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :]
                              - 2 * query @ bank.T, 0.0))


def load_features(dataset: str, cfg: dict, train: dict, val: dict, test: dict) -> dict:
    d = ROOT / "data" / f"processed_{dataset}"
    cache = d / "night5" / "night5_features.npz"
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    bank = {key: train[key][healthy] for key in ("ctx", "fut", "conditions")}
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    feats: dict[str, np.ndarray] = {}
    splits = {"bank": bank, "val": val, "test": test}
    for name, sp in splits.items():
        feats[f"raw_fut__{name}"] = np.ascontiguousarray(sp["fut"].reshape(len(sp["fut"]), -1),
                                                         np.float32)
        feats[f"raw_ctx__{name}"] = np.ascontiguousarray(sp["ctx"].reshape(len(sp["ctx"]), -1),
                                                         np.float32)
    pca = PCA(n_components=32, random_state=0).fit(feats["raw_fut__bank"])
    for name in splits:
        feats[f"pca32__{name}"] = pca.transform(feats[f"raw_fut__{name}"]).astype(np.float32)
    sel = {}
    for s in SEEDS:
        hits = sorted((d / "night3").glob(f"night3_sweep_*_s{s}.json"))
        if hits:
            tag = hits[0].name[len("night3_sweep_"):-len(f"_s{s}.json")]
            sel[s] = (tag, json.loads(hits[0].read_text(encoding="utf-8"))["selected_epoch"])
    in_features = train["fut"].shape[-1]
    for s in SEEDS:
        if s not in sel:
            print(f"  [{dataset}] seed {s}: no sweep result, skipped", flush=True)
            continue
        tag, ep = sel[s]
        ckpt = ROOT / "data" / "checkpoints" / "night3" / f"night3-{tag}-s{s}-ep{ep}.pt"
        if not ckpt.exists():
            print(f"  [{dataset}] seed {s}: no checkpoint yet, skipped", flush=True)
            continue
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = build_model(cfg["model"], in_features=len(ck["feature_names"]),
                            ema_momentum=cfg["train"]["ema_momentum"])
        model.load_state_dict(ck["model_state"])
        model.eval()
        set_seed(s)
        rand = build_model(cfg["model"], in_features=in_features,
                           ema_momentum=cfg["train"]["ema_momentum"])
        rand.eval()
        for name, sp in splits.items():
            feats[f"jepa_s{s}__{name}"] = pooled(model, sp["fut"], sp["conditions"])
            feats[f"rndenc_s{s}__{name}"] = pooled(rand, sp["fut"], sp["conditions"])
        print(f"  [{dataset}] jepa/rndenc seed {s} (ep {sel[s]})", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **feats)
    return feats


def run(dataset: str) -> dict:
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    train = load_split("train", d)
    val = load_split("val", d)
    test = load_split("test", d)
    feats = load_features(dataset, cfg, train, val, test)
    bank_cond = train["conditions"][train["rul"] > cfg["data"]["healthy_rul"]]
    n_bank = len(bank_cond)
    variants = bank_variants(bank_cond, n_bank)
    methods = {
        "jepa": [f"jepa_s{s}" for s in SEEDS],
        "rndenc": [f"rndenc_s{s}" for s in SEEDS],
        "raw_fut": ["raw_fut"],
        "raw_ctx": ["raw_ctx"],
        "pca32": ["pca32"],
    }
    out = {"dataset": dataset, "n_bank": n_bank,
           "bank_variants": {k: int(len(v)) for k, v in variants.items()},
           "grid_val": {}, "selected": {}, "test_auc": {}, "val_auc_selected": {},
           "bootstrap": {}}
    selected_scores: dict[str, np.ndarray] = {}
    for method, names in methods.items():
        names = [n for n in names if f"{n}__bank" in feats]
        if not names:
            print(f"[{dataset}] {method}: no features, skipped", flush=True)
            continue
        grid = {}
        d_val = [dist(feats[f"{name}__bank"], feats[f"{name}__val"]) for name in names]
        for vname, idx in variants.items():
            knns = [prefix_knn(dv[:, idx], max(K_GRID)) for dv in d_val]
            for k in K_GRID:
                sc_list = [knn[k] for knn in knns if knn[k] is not None]
                if not sc_list:
                    continue
                grid[f"{vname}_k{k}"] = pooled_auroc(np.mean(sc_list, axis=0), val)
        best = max(grid, key=grid.get)
        out["grid_val"][method] = grid
        out["selected"][method] = best
        out["val_auc_selected"][method] = grid[best]
        vname, k = best.rsplit("_k", 1)
        k = int(k)
        idx = variants[vname]
        t_scores = []
        for name in names:
            t_scores.append(prefix_knn(dist(feats[f"{name}__bank"][idx],
                                            feats[f"{name}__test"]), k)[k])
        selected_scores[method] = np.mean(t_scores, axis=0)
        out["test_auc"][method] = pooled_auroc(selected_scores[method], test)
        print(f"[{dataset}] {method}: selected {best} val {grid[best]:.4f} "
              f"test {out['test_auc'][method]:.4f}", flush=True)
    rng = np.random.default_rng(0)
    for base in ("rndenc", "raw_fut", "raw_ctx", "pca32"):
        out["bootstrap"][base] = paired_bootstrap(selected_scores["jepa"],
                                                 selected_scores[base], test, rng)
    j = out["test_auc"]["jepa"]
    out["jepa_above_best_baseline"] = j > max(out["test_auc"][b] for b in
                                             ("rndenc", "raw_fut", "raw_ctx", "pca32"))
    (d / "night5").mkdir(exist_ok=True)
    (d / "night5" / "night5_fairness.json").write_text(json.dumps(out, indent=1),
                                                       encoding="utf-8")
    return out


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["fd002", "fd004"]:
        run(ds)
