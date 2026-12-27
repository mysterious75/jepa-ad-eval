"""Night 3 references: tabulate existing baseline scores under the locked protocol.

Reads the score npz files produced by Night 1/2 (same splits, normalization, seeds) and
reports val/test strict AUROC per reference method, so Phase 3 can pair them with the
sweep's val-selected JEPA epochs.

Reference families (per data/processed_*/night_baselines_scores.npz + night2_minirocket_scores.npz):
  rndenc_knn5_{seed}      random-init encoder + kNN (5 inits)
  raw_knn5_fut_single    raw future-window kNN
  raw_knn5_ctx_single    raw context-window kNN
  pca16/pca32_knn5_ctx   PCA + kNN
  iforest_{seed}, mahalanobis_single, lstm_ae_single
  minirocket_knn5_{seed} MiniRocket + kNN (5 seeds)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def strict(scores: np.ndarray, y: np.ndarray, clear: np.ndarray) -> float:
    m = clear.astype(bool)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], scores[m]))


def summarize(npz_path: Path, labels: dict | None = None) -> dict:
    z = np.load(npz_path)
    if labels is not None:
        val_y, val_clear = labels["val__y"], labels["val__clear"]
        test_y, test_clear = labels["test__y"], labels["test__clear"]
    else:
        val_y, val_clear = z["val__y"], z["val__clear"]
        test_y, test_clear = z["test__y"], z["test__clear"]
    out = {}
    for key in z.files:
        if key.endswith("__val"):
            base = key[: -len("__val")]
            tkey = base + "__test"
            if tkey not in z.files:
                continue
            fam = re.sub(r"_\d+$", "", base)
            out.setdefault(fam, {})[base] = {
                "val_auroc": strict(z[key], val_y, val_clear),
                "test_auroc": strict(z[tkey], test_y, test_clear),
            }
    return out


def main() -> None:
    for name in ("fd002", "fd004"):
        d = ROOT / "data" / f"processed_{name}"
        base = np.load(d / "night_baselines_scores.npz")
        labels = {k: base[k] for k in ("val__y", "val__clear", "test__y", "test__clear")}
        refs = summarize(d / "night_baselines_scores.npz")
        mr = d / "night2_minirocket_scores.npz"
        if mr.exists():
            refs["minirocket_knn5"] = summarize(mr, labels).get("minirocket_knn5", {})
        summary = {}
        for fam, runs in refs.items():
            vals = [r["val_auroc"] for r in runs.values()]
            tests = [r["test_auroc"] for r in runs.values()]
            summary[fam] = {
                "n": len(runs),
                "val_auroc_mean": float(np.mean(vals)),
                "test_auroc_mean": float(np.mean(tests)),
                "test_auroc_std": float(np.std(tests)),
                "per_run": runs,
            }
        out = d / "night3" / "night3_references.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(name, json.dumps({k: (v["n"], round(v["test_auroc_mean"], 4))
                                for k, v in summary.items()}))


if __name__ == "__main__":
    main()
