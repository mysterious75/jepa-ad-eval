"""Phase 4: score fusion with weights optimized on validation only.

Fusion inputs map to the three score families from eval_ad:
  w1 * target_surprise_ema + w2 * target_knn5 + w3 * pred_error_ema
Scores are z-normalized with validation statistics before mixing.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import compute_score_family, fit_stats, load_model


def auroc_for(scores: np.ndarray, split: dict, definition: str = "relaxed") -> float:
    rul = split["rul"]
    if definition == "strict":
        mask = (rul > 125) | (rul < 60)
        y = (rul < 60).astype(int)
    else:
        mask = (rul > 80) | (rul < 40)
        y = (rul < 40).astype(int)
    y, s = y[mask], scores[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def main() -> None:
    cfg = load_config("configs/jepa_fd001.yaml")
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])
    cond = lambda s: torch.as_tensor(s["conditions"]) if "conditions" in s else None

    model, _ = load_model("data/checkpoints/phase1_polar_seed42-best.pt")
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    stats = fit_stats(
        model, torch.as_tensor(train["ctx"][healthy]), torch.as_tensor(train["fut"][healthy]),
        cond(train)[healthy] if cond(train) is not None else None,
    )
    val_family = compute_score_family(model, val, stats, conditions=cond(val))
    test_family = compute_score_family(model, test, stats, conditions=cond(test))

    keys = ["target_surprise_ema", "target_knn5", "pred_error_ema"]
    val_z, test_z = {}, {}
    for key in keys:
        mu, sigma = val_family[key].mean(), val_family[key].std() + 1e-12
        val_z[key] = (val_family[key] - mu) / sigma
        test_z[key] = (test_family[key] - mu) / sigma

    results = []
    for weights in itertools.product(np.arange(0, 1.01, 0.1), repeat=3):
        if abs(sum(weights) - 1.0) > 1e-6:
            continue
        val_score = sum(w * val_z[k] for w, k in zip(weights, keys))
        results.append({
            "weights": [round(float(w), 2) for w in weights],
            "val_auroc_relaxed": auroc_for(val_score, val),
        })
    ranked = sorted(results, key=lambda r: -r["val_auroc_relaxed"] if r["val_auroc_relaxed"] == r["val_auroc_relaxed"] else 1e9)
    best = ranked[0]
    w = best["weights"]
    fused_val = sum(w_i * val_z[k] for w_i, k in zip(w, keys))
    fused_test = sum(w_i * test_z[k] for w_i, k in zip(w, keys))

    singles = {
        key: {
            "val_auroc_relaxed": auroc_for(val_family[key], val),
            "test_auroc_relaxed": auroc_for(test_family[key], test),
            "test_auroc_strict": auroc_for(test_family[key], test, "strict"),
        }
        for key in keys
    }
    best_single = max(singles, key=lambda k: singles[k]["val_auroc_relaxed"])
    fusion = {
        "val_auroc_relaxed": auroc_for(fused_val, val),
        "test_auroc_relaxed": auroc_for(fused_test, test),
        "test_auroc_strict": auroc_for(fused_test, test, "strict"),
    }
    out = {
        "weights": {"target_surprise_ema": w[0], "target_knn5": w[1], "pred_error_ema": w[2]},
        "fusion": fusion,
        "best_single_mode": best_single,
        "singles": singles,
        "helps": bool(fusion["val_auroc_relaxed"] > singles[best_single]["val_auroc_relaxed"] + 1e-4),
    }
    Path("data/processed/score_fusion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if out["helps"]:
        Path("configs/score_fusion.yaml").write_text(
            "# Locked Phase 4 fusion weights (val-optimized)\n"
            f"target_surprise_ema: {w[0]}\n"
            f"target_knn5: {w[1]}\n"
            f"pred_error_ema: {w[2]}\n",
            encoding="utf-8",
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
