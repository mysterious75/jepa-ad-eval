"""Phase 1 gate: JEPA vs distance/random/convolution baselines on extra datasets.

Reads the windowed npz splits and the frozen per-window scores produced by
night_baselines.py / night2_minirocket.py, then reports:
- pooled strict AUROC/AUPRC/F1 (val-only threshold) and per-channel median AUROC
- paired bootstrap CI (resampling channels) of JEPA minus each baseline
- the pre-registered gate verdict for this dataset

Gate rule (from the run directive): pass if JEPA beats raw-window kNN, random-init
encoder kNN and MiniRocket+kNN by >= 0.05 AUROC with a paired-bootstrap CI excluding
zero, on the primary metric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
B = 2000
GATE_MARGIN = 0.05
RNG_SEED = 42


def pooled_auroc(scores, split, idx=None) -> float:
    m = split["clear"].astype(bool)
    if idx is not None:
        m = m & idx
    y = split["y"][m]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores[m]))


def per_channel_auroc(scores, split) -> np.ndarray:
    out = []
    for e in np.unique(split["engine"]):
        m = (split["engine"] == e) & split["clear"].astype(bool)
        y = split["y"][m]
        if len(np.unique(y)) < 2:
            continue
        out.append(roc_auc_score(y, scores[m]))
    return np.array(out)


def paired_bootstrap(jepa_s: np.ndarray, base_s: np.ndarray, split: dict,
                     rng: np.random.Generator) -> dict:
    engines = np.unique(split["engine"])
    diffs = []
    for _ in range(B):
        pick = rng.choice(engines, size=len(engines), replace=True)
        idx = np.concatenate([np.where(split["engine"] == e)[0] for e in pick])
        mask = split["clear"][idx].astype(bool)
        y = split["y"][idx][mask]
        if len(np.unique(y)) < 2:
            continue
        diffs.append(roc_auc_score(y, jepa_s[idx][mask]) - roc_auc_score(y, base_s[idx][mask]))
    diffs = np.array(diffs)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "frac_positive": float((diffs > 0).mean()),
        "n_valid": int(len(diffs)),
    }


def f1_at_threshold(scores, y, th) -> float:
    pred = scores >= th
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base-prefix", default="night_baselines")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = ROOT / args.dir
    out = Path(args.out) if args.out else d / "night2_gate.json"
    val, test = np.load(d / "val.npz"), np.load(d / "test.npz")
    base = np.load(d / f"{args.base_prefix}_scores.npz")
    mr = np.load(d / "night2_minirocket_scores.npz")

    scores = {"raw_knn5_fut": base["raw_knn5_fut_single__test"],
              "raw_knn5_ctx": base["raw_knn5_ctx_single__test"],
              "rndenc_knn5": base["rndenc_knn5_42__test"],
              "minirocket_knn5": mr["minirocket_knn5_42__test"],
              "jepa_knn5": base["jepa_knn5_single__test"]}
    val_scores = {"raw_knn5_fut": base["raw_knn5_fut_single__val"],
                  "raw_knn5_ctx": base["raw_knn5_ctx_single__val"],
                  "rndenc_knn5": base["rndenc_knn5_42__val"],
                  "minirocket_knn5": mr["minirocket_knn5_42__val"],
                  "jepa_knn5": base["jepa_knn5_single__val"]}
    result = {"dir": args.dir, "gate_margin": GATE_MARGIN, "bootstrap": B, "methods": {}}
    rng = np.random.default_rng(RNG_SEED)
    jepa = scores["jepa_knn5"]
    for name, s in scores.items():
        m = test["clear"].astype(bool)
        y, st = test["y"][m], s[m]
        auroc = float(roc_auc_score(y, st)) if len(np.unique(y)) > 1 else float("nan")
        entry = {
            "pooled_auroc": auroc,
            "pooled_auprc": float(_auprc(y, st)),
            "per_channel_median_auroc": float(np.median(per_channel_auroc(s, test)))
            if len(per_channel_auroc(s, test)) else float("nan"),
            "n_channels_scored": int(len(per_channel_auroc(s, test))),
            "val_auroc": pooled_auroc(val_scores[name], val),
        }
        vm = val["clear"].astype(bool)
        th = _f1_threshold(val_scores[name][vm], val["y"][vm])
        entry["f1_at_val_threshold"] = f1_at_threshold(st, y, th)
        if name != "jepa_knn5":
            entry["paired_bootstrap_vs_jepa"] = paired_bootstrap(jepa, s, test, rng)
        result["methods"][name] = entry
        print(f"{name:16s} AUROC {auroc:.4f}  ch-median {entry['per_channel_median_auroc']:.4f}  "
              f"val {entry['val_auroc']:.4f}  F1 {entry['f1_at_val_threshold']:.4f}", flush=True)

    gate_methods = ["raw_knn5_fut", "rndenc_knn5", "minirocket_knn5"]
    passed = []
    for name in gate_methods:
        e = result["methods"][name]["paired_bootstrap_vs_jepa"]
        ok = (e["mean_diff"] >= GATE_MARGIN and e["ci95"][0] > 0)
        passed.append(ok)
        print(f"gate {name}: diff {e['mean_diff']:+.4f} CI {e['ci95'][0]:+.4f}..{e['ci95'][1]:+.4f} -> {'PASS' if ok else 'FAIL'}")
    result["gate"] = {"required": gate_methods, "margin": GATE_MARGIN,
                      "per_baseline_pass": dict(zip(gate_methods, passed)),
                      "dataset_pass": bool(all(passed))}
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("dataset gate:", "PASS" if result["gate"]["dataset_pass"] else "FAIL", "saved", out)


def _auprc(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, s)


def _f1_threshold(scores, y) -> float:
    order = np.argsort(-scores)
    s, t = scores[order], y[order].astype(int)
    tp = np.cumsum(t)
    fp = np.cumsum(1 - t)
    fn = t.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    best = int(np.argmax(f1))
    if best + 1 < len(s) and s[best + 1] < s[best]:
        return float((s[best] + s[best + 1]) / 2.0)
    return float(s[best])


if __name__ == "__main__":
    main()
