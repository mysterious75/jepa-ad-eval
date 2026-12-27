"""Phase D: pooled FD002+FD004 metric table (AUROC, AUPRC, raw F1).

AUROC/AUPRC are computed on per-dataset percentile-ranked scores (score scales
differ across datasets, so ranks are pooled, not raw scores). F1 uses each
dataset's val-derived F1-optimal threshold and pools the confusion counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.eval_ad import relaxed_labels

DATASETS = {
    "FD002": ("data/processed_fd002/night_baselines_scores.npz",
              "data/processed_fd002/night_baselines.json"),
    "FD004": ("data/processed_fd004/night_baselines_scores.npz",
              "data/processed_fd004/night_baselines.json"),
}
METHODS = {
    "jepa_knn5_single": ("jepa_knn5", "single"),
    "lstm_ae_single": ("lstm_ae", "single"),
    "raw_knn5_fut_single": ("raw_knn5_fut", "single"),
    "raw_knn5_ctx_single": ("raw_knn5_ctx", "single"),
    "pca16_knn5_ctx_single": ("pca16_knn5_ctx", "single"),
    "pca32_knn5_ctx_single": ("pca32_knn5_ctx", "single"),
    "mahalanobis_single": ("mahalanobis", "single"),
    "rndenc_knn5_42": ("rndenc_knn5", "42"),
    "iforest_42": ("iforest", "42"),
}


def main() -> None:
    out: dict[str, dict] = {}
    for definition in ("strict", "relaxed"):
        rows = {}
        for method, (json_name, seed_key) in METHODS.items():
            y_all, pct_all, pred_all = [], [], []
            for tag, (npz_path, json_path) in DATASETS.items():
                z = np.load(npz_path)
                meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
                if definition == "strict":
                    mask = z["test__clear"].astype(bool)
                    y = z["test__y"].astype(int)
                else:
                    mask, y = relaxed_labels(z["test__rul"])
                scores = z[f"{method}__test"]
                thr = meta["methods"][json_name]["per_seed"][seed_key][definition]["threshold"]
                s = scores[mask]
                y_all.append(y[mask])
                pct_all.append(rankdata(s) / len(s))
                pred_all.append((s >= thr).astype(int))
            y_cat = np.concatenate(y_all)
            pct_cat = np.concatenate(pct_all)
            pred_cat = np.concatenate(pred_all)
            tp = int(((pred_cat == 1) & (y_cat == 1)).sum())
            fp = int(((pred_cat == 1) & (y_cat == 0)).sum())
            fn = int(((pred_cat == 0) & (y_cat == 1)).sum())
            rows[method] = {
                "auroc": float(roc_auc_score(y_cat, pct_cat)),
                "auprc": float(average_precision_score(y_cat, pct_cat)),
                "f1": float(2 * tp / max(2 * tp + fp + fn, 1e-12)),
                "tp": tp, "fp": fp, "fn": fn,
            }
        out[definition] = rows
    Path("data/processed/pooled_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for definition, rows in out.items():
        print(f"== pooled {definition} ==")
        for method, r in sorted(rows.items(), key=lambda kv: -kv[1]["auroc"]):
            print(f"{method:22s} AUROC {r['auroc']:.4f}  AUPRC {r['auprc']:.4f}  F1 {r['f1']:.4f}")


if __name__ == "__main__":
    main()
