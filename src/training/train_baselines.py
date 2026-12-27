"""Train and evaluate baseline anomaly detectors on C-MAPSS FD001."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.data_pipeline import load_metadata, load_split
from src.evaluation.metrics import summarize
from src.models.baselines import build_baselines


def evaluate_baselines(cfg: dict, save: bool = True) -> dict:
    healthy_rul = cfg["data"]["healthy_rul"]
    quantile = cfg["eval"]["threshold_quantile"]
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])

    healthy = train["rul"] > healthy_rul
    x_train = train["ctx"][healthy]
    results = {}
    for detector in build_baselines(seed=cfg["train"]["seed"]):
        detector.fit(x_train)
        val_scores = detector.score(val["ctx"])
        test_scores = detector.score(test["ctx"])
        healthy_val = val["rul"] > healthy_rul
        pool = val_scores[healthy_val] if healthy_val.sum() >= 20 else val_scores[val["rul"] > 60]
        threshold = float(np.quantile(pool, quantile))
        clear = test["clear"].astype(bool)
        summary = summarize(
            test["y"][clear], test_scores[clear], threshold,
            test["rul"][clear], test["engine"][clear], test["end_cycle"][clear],
            healthy_rul=healthy_rul,
            anomaly_rul=cfg["data"]["anomaly_rul"],
            cycles_per_day=cfg["eval"].get("cycles_per_day"),
        )
        summary["auroc_all_windows"] = float(roc_auc_score(test["y"], test_scores))
        results[detector.name] = summary
        print(json.dumps({detector.name: {k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in summary.items()}}), flush=True)

    if save:
        out = Path(cfg["data"]["processed_dir"]) / "baseline_results.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def markdown_table(results: dict) -> str:
    lines = ["| Detector | AUROC | AUPRC | F1 | PA-F1 | Detected engines | Median delay | False alerts/engine |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['auroc']:.4f} | {r['auprc']:.4f} | {r['f1']:.4f} | "
            f"{r['point_adjusted_f1']:.4f} | {r['engines_detected']}/{r['engines']} | "
            f"{r['median_detection_delay']} | {r['per_engine']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline AD detectors")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    args = parser.parse_args()
    results = evaluate_baselines(load_config(args.config))
    print(markdown_table(results))


if __name__ == "__main__":
    main()
