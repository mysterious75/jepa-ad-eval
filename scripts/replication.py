"""Stage 2: replication on fresh engine-level folds.

For each fold: build a new 3-way engine split (70/15/15 of the dataset's train-file
engines, seed 42+fold), run the data pipeline into a NEW processed dir, train one JEPA
seed (grid cut as pre-registered), then evaluate every method with the same bank/k grid
on that fold's val, and score its test. Bank indices are persisted.

Usage: python scripts/replication.py fd002 5   (folds 0..4)
Output: data/processed_{ds}_rep{f}/replication/replication_fold{f}.json
        data/processed_{ds}/replication/replication_pooled.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.frozen_config import load_frozen  # noqa: E402
from scripts.night2_gate import paired_bootstrap  # noqa: E402
from scripts.night4_screen import knn_scores, pooled  # noqa: E402
from scripts.night5_fairness import bank_variants, dist, prefix_knn  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.training.train_jepa import get_device, set_seed  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from scripts.night3_sweep import run_one, strict_auroc  # noqa: E402
import yaml  # noqa: E402

SEEDS = (42, 123, 456, 789, 1011)


def fold_dirs(dataset: str, fold: int) -> dict:
    base = ROOT / "data" / f"processed_{dataset}_rep{fold}"
    return {"base": base, "split": base / f"fixed_split_{dataset}_rep{fold}.json",
            "config": ROOT / "configs" / f"jepa_{dataset}_rep{fold}.yaml",
            "night3": base / "night3", "ckpt": base / "checkpoints",
            "log": ROOT / "logs" / f"replication_{dataset}_fold{fold}.jsonl"}


def prepare_fold(dataset: str, fold: int) -> dict:
    dirs = fold_dirs(dataset, fold)
    if (dirs["base"] / "test.npz").exists():
        return dirs
    base_cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    orig = json.loads((ROOT / base_cfg["data"]["split_file"]).read_text(encoding="utf-8"))
    units = sorted(int(u) for u in orig["train"] + orig["val"] + orig["test"])
    rng = np.random.default_rng(42 + fold)
    u = np.array(units)
    rng.shuffle(u)
    n = len(u)
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    split = {"locked": True, "created": "2026-12-22", "subset": dataset.upper(),
             "protocol": f"night7-replication-fold{fold} (new seeded split; locked originals untouched)",
             "split_seed": 42 + fold,
             "train": u[:n_train].tolist(), "val": u[n_train:n_train + n_val].tolist(),
             "test": u[n_train + n_val:].tolist()}
    dirs["base"].mkdir(parents=True, exist_ok=True)
    dirs["split"].write_text(json.dumps(split, indent=1), encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / f"jepa_{dataset}.yaml").read_text(encoding="utf-8"))
    cfg["data"]["processed_dir"] = str(dirs["base"]).replace("\\", "/")
    cfg["data"]["split_file"] = str(dirs["split"]).replace("\\", "/")
    dirs["config"].write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "src.data_pipeline", "--config",
                    str(dirs["config"])], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    return dirs


def run_fold(dataset: str, fold: int) -> dict:
    frozen = load_frozen()
    dirs = prepare_fold(dataset, fold)
    cfg = load_config(str(dirs["config"]))
    device = get_device(cfg["train"]["device"])
    grid = frozen[f"epoch_grid_{dataset}"]
    dirs["night3"].mkdir(parents=True, exist_ok=True)
    dirs["ckpt"].mkdir(parents=True, exist_ok=True)
    seed = 42 + fold
    t0 = time.time()
    res = run_one(cfg, seed, grid, dirs["night3"], dirs["ckpt"], device, dirs["log"])

    d = dirs["base"]
    train, val, test = load_split("train", d), load_split("val", d), load_split("test", d)
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    bank_cond = train["conditions"][healthy]
    feats = {}
    for name, sp in (("bank", {"ctx": train["ctx"][healthy], "fut": train["fut"][healthy],
                               "conditions": bank_cond}),
                     ("val", val), ("test", test)):
        feats[f"raw_fut__{name}"] = np.ascontiguousarray(sp["fut"].reshape(len(sp["fut"]), -1),
                                                        np.float32)
    from sklearn.decomposition import PCA  # noqa: I001
    pca = PCA(n_components=32, random_state=0).fit(feats["raw_fut__bank"])
    for name in ("bank", "val", "test"):
        feats[f"pca32__{name}"] = pca.transform(feats[f"raw_fut__{name}"]).astype(np.float32)
    ckpt = dirs["ckpt"] / f"night3-{dataset}-s{seed}-ep{res['selected_epoch']}.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(cfg["model"], in_features=len(ck["feature_names"]),
                        ema_momentum=cfg["train"]["ema_momentum"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    for name, sp in (("bank", {"fut": train["fut"][healthy], "conditions": bank_cond}),
                     ("val", val), ("test", test)):
        feats[f"jepa_s{seed}__{name}"] = pooled(model, sp["fut"], sp["conditions"])
        set_seed(seed)
        rand = build_model(cfg["model"], in_features=len(ck["feature_names"]),
                           ema_momentum=cfg["train"]["ema_momentum"])
        rand.eval()
        feats[f"rndenc_s{seed}__{name}"] = pooled(rand, sp["fut"], sp["conditions"])

    variants = bank_variants(bank_cond, len(bank_cond))
    methods = {"jepa": [f"jepa_s{seed}"], "rndenc": [f"rndenc_s{seed}"],
               "raw_fut": ["raw_fut"], "pca32": ["pca32"]}
    out = {"dataset": dataset, "fold": fold, "seed": seed,
           "selected_epoch": res["selected_epoch"], "minutes": (time.time() - t0) / 60,
           "bank_variants": {k: v.tolist() for k, v in variants.items()},
           "selected": {}, "val_auc_selected": {}, "test": {}, "test_val_scores": {}}
    for method, names in methods.items():
        d_val = [dist(feats[f"{n}__bank"], feats[f"{n}__val"]) for n in names]
        grid_auc = {}
        for vname, idx in variants.items():
            knns = [prefix_knn(dv[:, idx], 20) for dv in d_val]
            for k in (1, 3, 5, 10, 20):
                grid_auc[f"{vname}_k{k}"] = strict_auroc(np.mean([kn[k] for kn in knns], axis=0),
                                                        val)
        best = max(grid_auc, key=grid_auc.get)
        vname, k = best.rsplit("_k", 1)
        k = int(k)
        idx = variants[vname]
        t_scores = [prefix_knn(dist(feats[f"{n}__bank"][idx], feats[f"{n}__test"]), k)[k]
                    for n in names]
        v_scores = [prefix_knn(dv[:, idx], k)[k] for dv in d_val]
        out["selected"][method] = {"config": best, "bank_indices": idx.tolist()}
        out["val_auc_selected"][method] = grid_auc[best]
        out["test"][method] = strict_auroc(np.mean(t_scores, axis=0), test)
        out["test_val_scores"][method] = {
            "test": (np.mean(t_scores, axis=0)[test["clear"].astype(bool)].tolist()),
            "val": (np.mean(v_scores, axis=0)[val["clear"].astype(bool)].tolist()),
            "test_y": test["y"][test["clear"].astype(bool)].tolist(),
            "test_engine": test["engine"][test["clear"].astype(bool)].tolist(),
            "val_y": val["y"][val["clear"].astype(bool)].tolist(),
        }
        print(f"[{dataset} f{fold}] {method}: {best} val {grid_auc[best]:.4f} "
              f"test {out['test'][method]:.4f}", flush=True)
    # frozen-config numbers for the alert layer (stage 2 secondary metrics)
    frozen_bank = variants["size250"] if "size250" in variants else np.arange(len(bank_cond))
    from src.alerting.verify import VerifyConfig, evaluate
    from src.metrics_extra import extra_metrics  # noqa: E402  (added below if missing)
    j_test = np.mean([prefix_knn(dist(feats[f"{n}__bank"][frozen_bank],
                                     feats[f"{n}__test"]), 20)[20]
                      for n in methods["jepa"]], axis=0)
    j_val = np.mean([prefix_knn(dist(feats[f"{n}__bank"][frozen_bank],
                                     feats[f"{n}__val"]), 20)[20]
                     for n in methods["jepa"]], axis=0)
    thr = float(np.quantile(j_val[val["clear"].astype(bool)], 0.995))
    clr = float(np.quantile(j_val[val["clear"].astype(bool)], 0.95))
    out["alert"] = evaluate(j_test, test["end_cycle"], test["rul"], test["engine"],
                            VerifyConfig(thr, clr, consecutive_hits=1, use_trend=False))
    out["alert_verified"] = evaluate(j_test, test["end_cycle"], test["rul"], test["engine"],
                                     VerifyConfig(thr, clr, consecutive_hits=3,
                                                  trend_window=5, trend_min_frac=0.6))
    out["metrics"] = extra_metrics(j_test, test)
    (d / "replication").mkdir(exist_ok=True)
    (d / "replication" / f"replication_fold{fold}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return out


def pool(dataset: str, folds: list[dict]) -> dict:
    out = {"dataset": dataset, "folds": len(folds), "pooled": {}}
    for method in ("jepa", "rndenc", "raw_fut", "pca32"):
        y, eng, sc = [], [], []
        for fo in folds:
            s = fo["test_val_scores"][method]
            y.extend(s["test_y"])
            eng.extend([e + fo["fold"] * 10000 for e in s["test_engine"]])
            sc.extend(s["test"])
        y, eng, sc = map(np.array, (y, eng, sc))
        out["pooled"][method] = {"auroc": strict_auroc(sc, {"y": y, "clear": np.ones(len(y), bool)})}
        out["pooled"][method]["_scores"] = sc.tolist()
        out["pooled"][method]["_y"] = y.tolist()
        out["pooled"][method]["_engine"] = eng.tolist()
    split = {"y": np.array(out["pooled"]["jepa"]["_y"]),
             "engine": np.array(out["pooled"]["jepa"]["_engine"]),
             "clear": np.ones(len(out["pooled"]["jepa"]["_y"]), bool)}
    rng = np.random.default_rng(0)
    for base in ("rndenc", "raw_fut", "pca32"):
        out["pooled"][f"jepa_vs_{base}"] = paired_bootstrap(
            np.array(out["pooled"]["jepa"]["_scores"]),
            np.array(out["pooled"][base]["_scores"]), split, rng)
    (ROOT / "data" / f"processed_{dataset}" / "replication").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / f"processed_{dataset}" / "replication" /
     "replication_pooled.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    dataset = sys.argv[1]
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    folds = []
    for f in range(n_folds):
        folds.append(run_fold(dataset, f))
    p = pool(dataset, folds)
    for method, r in p["pooled"].items():
        if isinstance(r, dict) and "auroc" in r:
            print(f"POOLED {dataset} {method}: {r['auroc']:.4f}")
    for key, r in p["pooled"].items():
        if key.startswith("jepa_vs"):
            print(f"POOLED {dataset} {key}: {r['mean_diff']:+.4f} "
                  f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
