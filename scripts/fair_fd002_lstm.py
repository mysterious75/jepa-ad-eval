"""Fair FD002 comparison: LSTM-AE, 5 seeds, full 100-epoch budget.

Same protocol as the JEPA runs: locked engine split, per-regime normalized
windows from the shared FD002 pipeline, healthy-only training, F1-optimal
threshold from validation only. Metrics use the same summarize() function as
eval_ad, for both strict and relaxed labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import f1_optimal_threshold, relaxed_labels
from src.evaluation.metrics import summarize
from src.models.baselines import LSTMAEDetector

SEEDS = [42, 123, 456, 789, 1011]
EPOCHS = 100


def metrics_for(scores_val: np.ndarray, scores_test: np.ndarray, split_val: dict,
                split_test: dict, definition: str, healthy_rul: int,
                anomaly_rul: int) -> dict:
    if definition == "strict":
        mask_val = split_val["clear"].astype(bool)
        y_val = split_val["y"].astype(int)
        mask_test = split_test["clear"].astype(bool)
        y_test = split_test["y"].astype(int)
    else:
        mask_val, y_val = relaxed_labels(split_val["rul"])
        mask_test, y_test = relaxed_labels(split_test["rul"])
    threshold = f1_optimal_threshold(scores_val, y_val, mask_val)
    summary = summarize(
        y_test[mask_test], scores_test[mask_test], threshold,
        split_test["rul"][mask_test], split_test["engine"][mask_test],
        split_test["end_cycle"][mask_test],
        healthy_rul=healthy_rul, anomaly_rul=anomaly_rul,
    )
    summary["threshold"] = threshold
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--prefix", default="fair_lstm_v2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    train = load_split("train", data["processed_dir"])
    val = load_split("val", data["processed_dir"])
    test = load_split("test", data["processed_dir"])
    healthy = train["rul"] > data["healthy_rul"]
    out_dir = Path(args.out_dir or data["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        out = out_dir / f"{args.prefix}_seed{seed}.json"
        if out.exists():
            print(f"skip seed {seed} (already done)")
            continue
        started = time.time()
        detector = LSTMAEDetector(epochs=EPOCHS, seed=seed).fit(
            train["ctx"][healthy],
            val_x=val["ctx"],
            val_mask=val["clear"].astype(bool),
            val_y=val["y"].astype(int),
        )
        torch.save(detector.model_.state_dict(),
                   out_dir / f"{args.prefix}_seed{seed}-best.pt")
        val_scores = detector.score(val["ctx"])
        test_scores = detector.score(test["ctx"])
        record = {
            "seed": seed,
            "epochs": EPOCHS,
            "selection": "best val AUROC (strict clear mask), checkpoint restored",
            "best_epoch": detector.best_epoch_,
            "best_val_auroc": detector.best_val_auroc_,
            "minutes": (time.time() - started) / 60.0,
            "strict": metrics_for(val_scores, test_scores, val, test, "strict",
                                  data["healthy_rul"], data["anomaly_rul"]),
            "relaxed": metrics_for(val_scores, test_scores, val, test, "relaxed",
                                   data["healthy_rul"], data["anomaly_rul"]),
        }
        out.write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
        print(json.dumps({
            "seed": seed,
            "best_epoch": record["best_epoch"],
            "best_val_auroc": round(record["best_val_auroc"], 4),
            "minutes": round(record["minutes"], 1),
            "strict_auroc": round(record["strict"]["auroc"], 4),
            "relaxed_auroc": round(record["relaxed"]["auroc"], 4),
        }))


if __name__ == "__main__":
    main()
