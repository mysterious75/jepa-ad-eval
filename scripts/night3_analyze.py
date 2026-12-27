"""Night 3 analysis - exactly the pre-registered analysis in docs/NIGHT3_PREREG.md.

1. Selected epoch per seed = argmax VAL strict AUROC of target_knn5 (already applied by the sweep).
2. Curve of val/test knn5 AUROC vs epoch (epoch 0 + grid), mean/std over seeds.
3. Paired engine-bootstrap 95% CI (B=2000) of JEPA(selected) - each reference, per dataset.
4. Per-engine Spearman(score, RUL) health-index summary.
Exploratory extras are labeled as such.

Run after the sweep: python scripts/night3_analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import sklearn  # noqa: F401  (must stay above torch on Windows/Python 3.13)
import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline import load_split  # noqa: E402
from src.evaluation.eval_ad import embeddings, knn_score  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402

GRID = [0, 5, 10, 20, 30, 50]
B = 2000
RNG_SEED = 0
REF_SEED_MATCHED = ["rndenc_knn5", "minirocket_knn5"]
REF_SINGLE = ["raw_knn5_fut", "pca32_knn5_ctx", "lstm_ae"]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_sweeps(dataset: str) -> dict:
    out = {}
    for p in sorted((ROOT / "data" / f"processed_{dataset}" / "night3").glob("night3_sweep_*_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[int(d["seed"])] = d
    return out


def curve_table(sweeps: dict) -> dict:
    table = {}
    for ep in GRID:
        vals, tests = [], []
        for d in sweeps.values():
            rec = next((r for r in d["records"] if r["epoch"] == ep), None)
            if rec is None or "val_auroc_knn5" not in rec:
                continue
            vals.append(rec["val_auroc_knn5"])
            tests.append(rec["test"]["auroc_strict"])
        if vals:
            table[ep] = {
                "n_seeds": len(vals),
                "val_mean": float(np.mean(vals)), "val_std": float(np.std(vals)),
                "test_mean": float(np.mean(tests)), "test_std": float(np.std(tests)),
            }
    return table


def selected_test_scores(dataset: str, sweeps: dict) -> tuple[dict, dict]:
    train = load_split("train", ROOT / "data" / f"processed_{dataset}")
    test = load_split("test", ROOT / "data" / f"processed_{dataset}")
    healthy = train["rul"] > 125
    train_cond = torch.as_tensor(train["conditions"]) if "conditions" in train else None
    test_cond = torch.as_tensor(test["conditions"]) if "conditions" in test else None
    bank_cond = train_cond[torch.as_tensor(healthy)] if train_cond is not None else None
    scores = {}
    for seed, d in sweeps.items():
        ep = d["selected_epoch"]
        ckpt_path = ROOT / "data" / "checkpoints" / "night3" / f"night3-{dataset}-s{seed}-ep{ep}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_model(cfg["model"], in_features=len(ckpt["feature_names"]),
                            ema_momentum=cfg["train"]["ema_momentum"])
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        with torch.no_grad():
            bank = embeddings(model, torch.as_tensor(train["fut"][healthy]), "ema",
                              conditions=bank_cond).mean(1)
            z = embeddings(model, torch.as_tensor(test["fut"]), "ema",
                           conditions=test_cond).mean(1)
        scores[seed] = knn_score(z, bank, k=5)
    return scores, test


def paired_bootstrap(jepa: dict, ref, engine: np.ndarray, y: np.ndarray,
                     b: int = B, seed: int = RNG_SEED) -> dict:
    rng = np.random.default_rng(seed)
    engines = np.unique(engine)
    idx_by_engine = {e: np.where(engine == e)[0] for e in engines}
    jepa_seeds = sorted(jepa)
    ref_seeds = sorted(ref) if isinstance(ref, dict) else None
    full_j = np.mean([auroc(y, jepa[s]) for s in jepa_seeds])
    full_r = np.mean([auroc(y, ref[s]) for s in ref_seeds]) if ref_seeds else auroc(y, ref)
    diffs = []
    for _ in range(b):
        sample = rng.choice(engines, size=len(engines), replace=True)
        idx = np.concatenate([idx_by_engine[e] for e in sample])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        j = np.mean([auroc(yb, jepa[s][idx]) for s in jepa_seeds])
        r = np.mean([auroc(yb, ref[s][idx]) for s in ref_seeds]) if ref_seeds else auroc(yb, ref[idx])
        diffs.append(j - r)
    diffs = np.array(diffs)
    return {
        "mean_diff": float(full_j - full_r),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "frac_positive": float((diffs > 0).mean()),
        "n_replicates": int(len(diffs)),
        "jepa_mean_auroc": float(full_j),
        "ref_mean_auroc": float(full_r),
    }


def main() -> None:
    payload = {}
    for dataset in ("fd002", "fd004"):
        sweeps = load_sweeps(dataset)
        if not sweeps:
            print(json.dumps({dataset: "sweep not finished - skipped"}))
            continue
        refs = json.loads((ROOT / "data" / f"processed_{dataset}" / "night3" /
                           "night3_references.json").read_text(encoding="utf-8"))
        z = np.load(ROOT / "data" / f"processed_{dataset}" / "night_baselines_scores.npz")
        mr_path = ROOT / "data" / f"processed_{dataset}" / "night2_minirocket_scores.npz"
        mr = np.load(mr_path) if mr_path.exists() else None
        test = load_split("test", ROOT / "data" / f"processed_{dataset}")
        clear = test["clear"].astype(bool)
        engine, y = test["engine"][clear], test["y"][clear]

        jepa_scores, _ = selected_test_scores(dataset, sweeps)
        jepa_scores = {s: v[clear] for s, v in jepa_scores.items()}
        ref_scores = {}
        for s in sorted(sweeps):
            key = f"rndenc_knn5_{s}__test"
            if key in z.files:
                ref_scores.setdefault("rndenc_knn5", {})[s] = z[key][clear]
            if mr is not None and f"minirocket_knn5_{s}__test" in mr.files:
                ref_scores.setdefault("minirocket_knn5", {})[s] = mr[f"minirocket_knn5_{s}__test"][clear]
        for name in REF_SINGLE:
            key = f"{name}_single__test"
            if key in z.files:
                ref_scores[name] = z[key][clear]

        comparisons = {}
        for name, ref in ref_scores.items():
            comparisons[name] = paired_bootstrap(jepa_scores, ref, engine, y)
        successes = {
            name: comparisons[name]["ci_low"] > 0
            for name in ("rndenc_knn5", "raw_knn5_fut", "minirocket_knn5")
            if name in comparisons
        }
        spearman = [d["test"]["spearman"]["median"] for d in sweeps.values()]
        payload[dataset] = {
            "n_seeds": len(sweeps),
            "selected_epochs": {s: d["selected_epoch"] for s, d in sweeps.items()},
            "selected_val_auroc": {s: d["val_auroc_knn5"] for s, d in sweeps.items()},
            "selected_test_auroc": {s: d["test"]["auroc_strict"] for s, d in sweeps.items()},
            "curve": curve_table(sweeps),
            "comparisons": comparisons,
            "success_by_reference": successes,
            "criterion_met": bool(successes and all(successes.values())),
            "health_index": {
                "median_spearman_per_seed": spearman,
                "median_of_seeds": float(np.median(spearman)),
                "mean_of_seeds": float(np.mean(spearman)),
            },
        }
        out = ROOT / "data" / f"processed_{dataset}" / "night3" / "night3_analysis.json"
        out.write_text(json.dumps(payload[dataset], indent=1), encoding="utf-8")
        print(json.dumps({dataset: {k: payload[dataset][k] for k in
                                    ("n_seeds", "selected_epochs", "criterion_met", "health_index")}}, indent=1))
        print(json.dumps({dataset: {"comparisons": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                                                      for kk, vv in v.items()}
                                              for k, v in comparisons.items()}}}, indent=1))
    (ROOT / "data" / "processed" / "night3_analysis_all.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
