"""Phase 5: FD002 evaluation - LSTM-AE baseline and full JEPA checkpoint report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import evaluate, f1_optimal_threshold
from src.evaluation.metrics import summarize
from src.models.baselines import LSTMAEDetector


def labels_and_mask(rul: np.ndarray, definition: str):
    if definition == "strict":
        return ((rul > 125) | (rul < 60)), (rul < 60).astype(int)
    return ((rul > 80) | (rul < 40)), (rul < 40).astype(int)


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])

    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    detector = LSTMAEDetector(seed=42)
    detector.fit(train["ctx"][healthy])
    val_scores = detector.score(val["ctx"])
    test_scores = detector.score(test["ctx"])
    mask_v, y_v = labels_and_mask(val["rul"], "strict")
    threshold = f1_optimal_threshold(val_scores, y_v, mask_v)
    mask_t, y_t = labels_and_mask(test["rul"], "strict")
    summary = summarize(
        y_t[mask_t], test_scores[mask_t], threshold,
        test["rul"][mask_t], test["engine"][mask_t], test["end_cycle"][mask_t],
        healthy_rul=cfg["data"]["healthy_rul"], anomaly_rul=cfg["data"]["anomaly_rul"],
    )
    lstm = {
        "val_auroc_strict": float(roc_auc_score(y_v[mask_v], val_scores[mask_v])),
        "test_auroc_strict": summary["auroc"],
        "test_auprc": summary["auprc"],
        "test_f1": summary["f1"],
        "median_detection_delay": summary["median_detection_delay"],
        "false_alerts_per_engine": summary["per_engine"],
    }
    for definition in ("strict", "relaxed"):
        mv, yv = labels_and_mask(val["rul"], definition)
        mt, yt = labels_and_mask(test["rul"], definition)
        lstm[f"val_auroc_{definition}"] = float(roc_auc_score(yv[mv], val_scores[mv]))
        lstm[f"test_auroc_{definition}"] = float(roc_auc_score(yt[mt], test_scores[mt]))

    jepa = evaluate("data/checkpoints/ph5_fd002_polar-best.pt", cfg)
    out = {"lstm_ae": lstm, "jepa": jepa}
    Path("data/processed_fd002/phase5_fd002.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "lstm_ae": lstm,
        "jepa_best_mode": jepa["best_mode"],
        "jepa_modes": {k: {"val": round(v["val_auroc"], 4), "test": round(v["auroc"], 4), "f1": round(v["f1"], 4)}
                        for k, v in jepa["modes"].items()},
        "jepa_diagnostics": jepa["diagnostics"],
    }, indent=2))


if __name__ == "__main__":
    main()
