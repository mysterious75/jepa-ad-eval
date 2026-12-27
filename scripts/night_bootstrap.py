"""Engine-level bootstrap for AUROC differences, single dataset or pooled.

Reads the per-window scores saved by night_baselines.py (`*_scores.npz`) and
resamples engines with replacement (B=2000), recomputing AUROC for each method of
each requested pair. Pooled mode stacks several datasets and prefixes engine ids
with the dataset tag so engines stay distinct.

Example (FD004 only):
  python scripts/night_bootstrap.py \
    --scores data/processed_fd004/night_baselines_scores.npz --tags FD004 \
    --pairs jepa_knn5_single:lstm_ae_single jepa_knn5_single:raw_knn5_fut_single \
    --out data/processed_fd004/engine_bootstrap_fd004.json

Pooled (FD002 + FD004):
  python scripts/night_bootstrap.py \
    --scores data/processed_fd002/night_baselines_scores.npz data/processed_fd004/night_baselines_scores.npz \
    --tags FD002 FD004 --pairs ... --out data/processed/pooled_bootstrap.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.eval_ad import relaxed_labels

B = 2000


def ci(values: np.ndarray, point: float) -> dict:
    return {
        "point": float(point),
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", nargs="+", required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--pairs", nargs="+", required=True,
                        help="methodA:methodB using npz key prefixes (without __val/__test)")
    parser.add_argument("--definitions", nargs="+", default=["strict", "relaxed"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=B)
    args = parser.parse_args()
    if len(args.scores) != len(args.tags):
        raise SystemExit("--scores and --tags must have the same length")

    y_strict, y_relaxed, engines = [], [], []
    scores: dict[str, list[np.ndarray]] = {}
    for path, tag in zip(args.scores, args.tags):
        z = np.load(path)
        engines.append(np.asarray([f"{tag}:{e}" for e in z["test__engine"]]))
        clear = z["test__clear"].astype(bool)
        y_strict.append(np.where(clear, z["test__y"].astype(int), -1))
        rel_mask, rel_y = relaxed_labels(z["test__rul"])
        y_relaxed.append(np.where(rel_mask, rel_y, -1))
        loaded: set[str] = set()
        for pair in args.pairs:
            for method in pair.split(":"):
                if method in loaded:
                    continue
                if f"{method}__test" not in z.files:
                    raise SystemExit(f"method {method} missing in {path}")
                scores.setdefault(method, []).append(z[f"{method}__test"])
                loaded.add(method)
    engines_arr = np.concatenate(engines)
    y_by_def = {"strict": np.concatenate(y_strict), "relaxed": np.concatenate(y_relaxed)}
    scores = {m: np.concatenate(v) for m, v in scores.items()}
    engine_index = {e: np.flatnonzero(engines_arr == e) for e in np.unique(engines_arr)}

    out: dict[str, dict] = {}
    rng = np.random.default_rng(0)
    for definition in args.definitions:
        y_all = y_by_def[definition]
        mask = y_all >= 0
        y = y_all[mask]
        for pair in args.pairs:
            a_name, b_name = pair.split(":")
            sa, sb = scores[a_name][mask], scores[b_name][mask]
            point_a = float(roc_auc_score(y, sa))
            point_b = float(roc_auc_score(y, sb))
            engine_keys = np.unique(engines_arr[mask])
            boot_a, boot_b, boot_d = [], [], []
            for _ in range(args.bootstrap):
                draw = rng.choice(engine_keys, size=len(engine_keys), replace=True)
                idx = np.concatenate([engine_index[e] for e in draw])
                idx = idx[mask[idx]]
                yy = y_all[idx]
                if len(np.unique(yy)) < 2:
                    continue
                aa = roc_auc_score(yy, scores[a_name][idx])
                bb = roc_auc_score(yy, scores[b_name][idx])
                boot_a.append(aa)
                boot_b.append(bb)
                boot_d.append(aa - bb)
            out[f"{definition}::{pair}"] = {
                "a": {a_name: ci(np.asarray(boot_a), point_a)},
                "b": {b_name: ci(np.asarray(boot_b), point_b)},
                "diff": {
                    **ci(np.asarray(boot_d), point_a - point_b),
                    "frac_replicates_positive": float((np.asarray(boot_d) > 0).mean()),
                },
                "n_engines": int(len(engine_keys)),
                "n_windows": int(mask.sum()),
            }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for key, val in out.items():
        print(f"{key}: a={val['a'] and list(val['a'].values())[0]['point']:.4f} "
              f"b={list(val['b'].values())[0]['point']:.4f} "
              f"diff={val['diff']['point']:+.4f} [{val['diff']['lo']:+.4f},{val['diff']['hi']:+.4f}] "
              f"frac+={val['diff']['frac_replicates_positive']:.3f}")


if __name__ == "__main__":
    main()
