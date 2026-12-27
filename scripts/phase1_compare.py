"""Phase 1: seed-matched LSTM-AE vs PolarReg JEPA comparison on the fixed split.

Runs one seed at a time (--seed) and appends to the results file; once every seed is
present, writes mean +/- std and a paired t-test to data/processed/baseline_comparison.json.
"""
from __future__ import annotations

import argparse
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
from src.training.train_jepa import train

SEEDS = [42, 123, 456]
RESULTS = Path("data/processed/phase1_results.json")


def lstm_ae_row(cfg: dict, seed: int) -> dict:
    train_split = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])
    healthy = train_split["rul"] > cfg["data"]["healthy_rul"]
    detector = LSTMAEDetector(seed=seed)
    detector.fit(train_split["ctx"][healthy])
    val_scores = detector.score(val["ctx"])
    test_scores = detector.score(test["ctx"])
    clear_val = val["clear"].astype(bool)
    threshold = f1_optimal_threshold(val_scores, val["y"], clear_val)
    if np.isnan(threshold):
        threshold = float(np.quantile(val_scores[val["rul"] > cfg["data"]["healthy_rul"]], 0.995))
    clear_test = test["clear"].astype(bool)
    summary = summarize(
        test["y"][clear_test], test_scores[clear_test], threshold,
        test["rul"][clear_test], test["engine"][clear_test], test["end_cycle"][clear_test],
        healthy_rul=cfg["data"]["healthy_rul"], anomaly_rul=cfg["data"]["anomaly_rul"],
    )
    return {
        "method": "lstm_ae",
        "seed": seed,
        "score_mode": "reconstruction_mse",
        "val_auroc": float(roc_auc_score(val["y"][clear_val], val_scores[clear_val])),
        "test_auroc": summary["auroc"],
        "test_auprc": summary["auprc"],
        "test_f1": summary["f1"],
        "median_detection_delay": summary["median_detection_delay"],
        "false_alerts_per_engine": summary["per_engine"],
        "threshold": threshold,
    }


def jepa_row(cfg: dict, seed: int) -> dict:
    cfg = json.loads(json.dumps(cfg))
    cfg["train"].update({
        "seed": seed,
        "regularizer": "polarreg",
        "lambda_cov": 0.0,
        "total_epochs": 20,
        "min_epochs": 20,
        "patience": 20,
    })
    run_name = f"phase1_polar_seed{seed}"
    train(cfg, run_name=run_name)
    result = evaluate(f"data/checkpoints/{run_name}-best.pt", cfg)
    primary = result["best_mode"]
    mode = result["modes"][primary]
    target = result["modes"]["target_surprise_ema"]
    return {
        "method": "jepa_polarreg",
        "seed": seed,
        "score_mode": primary,
        "val_auroc": mode["val_auroc"],
        "test_auroc": mode["auroc"],
        "test_auprc": mode["auprc"],
        "test_f1": mode["f1"],
        "median_detection_delay": mode["median_detection_delay"],
        "false_alerts_per_engine": mode["per_engine"],
        "target_surprise_val_auroc": target["val_auroc"],
        "target_surprise_test_auroc": target["auroc"],
        "pooled_participation_ratio": result["diagnostics"]["pooled_participation_ratio"],
        "token_participation_ratio": result["diagnostics"]["token_participation_ratio"],
        "threshold": mode["threshold"],
    }


def aggregate() -> dict:
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    out: dict = {"rows": rows}
    for method in ("lstm_ae", "jepa_polarreg"):
        subset = [r for r in rows if r["method"] == method]
        stats = {}
        for key in ("val_auroc", "test_auroc", "test_auprc", "test_f1",
                    "median_detection_delay", "false_alerts_per_engine"):
            values = [r[key] for r in subset if r.get(key) == r.get(key)]
            stats[key] = {
                "mean": float(np.mean(values)) if values else float("nan"),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                "n": len(values),
            }
        out[method] = stats
    lstm = {r["seed"]: r for r in rows if r["method"] == "lstm_ae"}
    jepa = {r["seed"]: r for r in rows if r["method"] == "jepa_polarreg"}
    common = sorted(set(lstm) & set(jepa))
    if len(common) > 1:
        from scipy import stats as sps

        a = np.array([lstm[s]["test_auroc"] for s in common])
        b = np.array([jepa[s]["test_auroc"] for s in common])
        t_stat, p_value = sps.ttest_rel(a, b)
        out["paired_ttest_test_auroc"] = {
            "seeds": common,
            "lstm_ae": a.tolist(),
            "jepa_polarreg": b.tolist(),
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant_p05": bool(p_value < 0.05),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 seed-matched comparison")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-jepa", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []
    rows = [r for r in rows if r["seed"] != args.seed]
    if not args.skip_baseline:
        rows.append(lstm_ae_row(cfg, args.seed))
        print(json.dumps(rows[-1]), flush=True)
    if not args.skip_jepa:
        rows.append(jepa_row(cfg, args.seed))
        print(json.dumps(rows[-1]), flush=True)
    RESULTS.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = aggregate()
    Path("data/processed/baseline_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
