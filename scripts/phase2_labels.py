"""Phase 2: label-definition ablation on the fixed split (seed 42).

Definitions:
  a. strict:      clear = RUL >= 125 or RUL < 60
  b. relaxed:     clear = RUL >= 80 or RUL < 40
  c. continuous:  y = RUL < median(RUL), all windows used
Methods: the Phase-1 PolarReg JEPA checkpoint and a seed-matched LSTM-AE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import (
    compute_score_family, f1_optimal_threshold, fit_stats, load_model,
)
from src.models.baselines import LSTMAEDetector

DEFINITIONS = {
    "strict": {"healthy": 125, "anomaly": 60},
    "relaxed": {"healthy": 80, "anomaly": 40},
}


def clear_mask(rul: np.ndarray, definition: str) -> np.ndarray:
    if definition == "continuous":
        return np.ones_like(rul, dtype=bool)
    d = DEFINITIONS[definition]
    return (rul > d["healthy"]) | (rul < d["anomaly"])


def labels(rul: np.ndarray, definition: str) -> np.ndarray:
    if definition == "continuous":
        return (rul < np.median(rul)).astype(int)
    return (rul < DEFINITIONS[definition]["anomaly"]).astype(int)


def summarize_method(name: str, val_scores: np.ndarray, test_scores: np.ndarray,
                     val: dict, test: dict) -> dict:
    out = {}
    for definition in ("strict", "relaxed", "continuous"):
        mv, mt = clear_mask(val["rul"], definition), clear_mask(test["rul"], definition)
        yv, yt = labels(val["rul"], definition)[mv], labels(test["rul"], definition)[mt]
        va = float(roc_auc_score(yv, val_scores[mv])) if len(np.unique(yv)) > 1 else float("nan")
        ta = float(roc_auc_score(yt, test_scores[mt])) if len(np.unique(yt)) > 1 else float("nan")
        thr = f1_optimal_threshold(val_scores, labels(val["rul"], definition), mv)
        pred = (test_scores[mt] >= thr).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        out[definition] = {
            "val_auroc": va, "test_auroc": ta, "gap_val_minus_test": va - ta,
            "test_f1": float(f1), "threshold": thr,
            "n_val": int(mv.sum()), "n_test": int(mt.sum()),
        }
    return out


def main() -> None:
    cfg = load_config("configs/jepa_fd001.yaml")
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])
    train = load_split("train", cfg["data"]["processed_dir"])
    val_cond = torch_cond(val)
    test_cond = torch_cond(test)
    train_cond = torch_cond(train)

    model, _ = load_model("data/checkpoints/phase1_polar_seed42-best.pt")
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    hctx = train["ctx"][healthy]
    hfut = train["fut"][healthy]
    stats = fit_stats(
        model, torch_from(hctx), torch_from(hfut),
        train_cond[healthy] if train_cond is not None else None,
    )
    val_family = compute_score_family(model, val, stats, conditions=val_cond)
    test_family = compute_score_family(model, test, stats, conditions=test_cond)

    detector = LSTMAEDetector(seed=42)
    detector.fit(train["ctx"][healthy])
    lstm_val = detector.score(val["ctx"])
    lstm_test = detector.score(test["ctx"])

    results = {"jepa": {}, "lstm_ae": {}}
    for mode in val_family:
        results["jepa"][mode] = summarize_method(
            mode, val_family[mode], test_family[mode], val, test
        )
    results["lstm_ae"]["reconstruction_mse"] = summarize_method(
        "lstm_ae", lstm_val, lstm_test, val, test
    )

    gaps = {}
    for definition in ("strict", "relaxed", "continuous"):
        values = [
            abs(results[method][mode][definition]["gap_val_minus_test"])
            for method in results for mode in results[method]
            if results[method][mode][definition]["gap_val_minus_test"] == results[method][mode][definition]["gap_val_minus_test"]
        ]
        gaps[definition] = float(np.mean(values)) if values else float("nan")
    results["mean_abs_gap"] = gaps
    best = min((d for d in gaps if gaps[d] == gaps[d]), key=lambda d: gaps[d])
    results["most_honest_definition"] = best

    out = Path("data/processed/label_ablation.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"mean_abs_gap": gaps, "most_honest_definition": best}, indent=2))


def torch_cond(split: dict):
    import torch

    return torch.as_tensor(split["conditions"]) if "conditions" in split else None


def torch_from(x: np.ndarray):
    import torch

    return torch.as_tensor(x)


if __name__ == "__main__":
    main()
