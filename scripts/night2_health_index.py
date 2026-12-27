"""Phase 0c: health-index quality - per-engine Spearman(score, RUL) on C-MAPSS test.

For every method we take frozen per-window test scores, group by engine, and compute
Spearman(score, RUL) within each engine. A good health index rises as RUL falls, so the
ideal per-engine correlation is -1. We report median/mean across engines, the fraction
of engines with negative correlation, and a bootstrap CI (over engines) for the median.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
B = 2000
RNG_SEED = 42
METHODS = [
    ("jepa_knn5", "night_baselines_scores.npz", "jepa_knn5_single__test"),
    ("raw_knn5_fut", "night_baselines_scores.npz", "raw_knn5_fut_single__test"),
    ("raw_knn5_ctx", "night_baselines_scores.npz", "raw_knn5_ctx_single__test"),
    ("rndenc_knn5", "night_baselines_scores.npz", "rndenc_knn5_42__test"),
    ("lstm_ae", "night_baselines_scores.npz", "lstm_ae_single__test"),
    ("minirocket_knn5", "night2_minirocket_scores.npz", "minirocket_knn5_42__test"),
]


def engine_spearman(scores: np.ndarray, engine: np.ndarray, rul: np.ndarray) -> np.ndarray:
    vals = []
    for e in np.unique(engine):
        m = engine == e
        s, r = scores[m], rul[m]
        if len(s) < 5 or np.std(s) == 0 or np.std(r) == 0:
            vals.append(np.nan)
            continue
        vals.append(float(spearmanr(s, r).statistic))
    return np.array(vals)


def bootstrap_median(vals: np.ndarray, rng: np.random.Generator) -> dict:
    vals = vals[~np.isnan(vals)]
    meds = []
    for _ in range(B):
        meds.append(np.median(rng.choice(vals, size=len(vals), replace=True)))
    meds = np.array(meds)
    return {
        "n_engines": int(len(vals)),
        "median": float(np.median(vals)),
        "mean": float(vals.mean()),
        "frac_negative": float((vals < 0).mean()),
        "median_ci95": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
        "per_engine": [float(v) for v in vals],
    }


def main() -> None:
    out = {"note": "Spearman(score, RUL) per engine; ideal -1. CI = engine bootstrap of the median.",
           "results": {}}
    rng = np.random.default_rng(RNG_SEED)
    for subset, dirname in [("FD002", "processed_fd002"), ("FD004", "processed_fd004")]:
        test = np.load(ROOT / "data" / dirname / "test.npz")
        engine, rul = test["engine"], test["rul"]
        out["results"][subset] = {}
        for name, npz_name, key in METHODS:
            z = np.load(ROOT / "data" / dirname / npz_name)
            if key not in z.files:
                out["results"][subset][name] = "missing"
                continue
            vals = engine_spearman(z[key], engine, rul)
            out["results"][subset][name] = bootstrap_median(vals, rng)
            r = out["results"][subset][name]
            print(f"{subset} {name:16s} median {r['median']:+.3f}  CI {r['median_ci95'][0]:+.3f}..{r['median_ci95'][1]:+.3f}"
                  f"  frac_neg {r['frac_negative']:.2f}  n={r['n_engines']}", flush=True)

        engines = np.unique(engine)
        rul_end = np.array([rul[engine == e][-1] for e in engines])
        out["results"][subset]["_meta"] = {
            "n_engines": int(len(engines)), "n_windows": int(len(engine)),
            "rul_at_last_window_median": float(np.median(rul_end)),
        }
    p = ROOT / "data" / "processed" / "night2_health_index.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
