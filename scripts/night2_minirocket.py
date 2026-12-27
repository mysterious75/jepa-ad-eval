"""Phase 0b: MiniRocket features + kNN baseline, same splits/normalization/threshold.

MiniRocket (aeon) is fit per seed on healthy training context windows; kNN (k=5, mean
Euclidean) is the same scorer used for every other embedding baseline. To keep the
10k-dim distance matrix affordable, the healthy reference set is subsampled to 2000
windows with a fixed RNG seed (identical subset across MiniRocket seeds).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.neighbors import NearestNeighbors

from scripts.night_baselines import aggregate, metrics_for  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402

K = 5
REF_CAP = 2000
SEEDS = [42, 123, 456, 789, 1011]


def knn5(ref: np.ndarray, query: np.ndarray) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=K).fit(ref)
    dist, _ = nn.kneighbors(query)
    return dist.mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--prefix", default="night2_minirocket")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    out_dir = Path(args.out_dir or data["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_split("train", data["processed_dir"])
    val = load_split("val", data["processed_dir"])
    test = load_split("test", data["processed_dir"])
    healthy = train["rul"] > data["healthy_rul"]
    ref_idx = np.where(healthy)[0]
    rng = np.random.default_rng(0)
    if len(ref_idx) > REF_CAP:
        ref_idx = np.sort(rng.choice(ref_idx, size=REF_CAP, replace=False))
    x_ref = np.ascontiguousarray(train["ctx"][ref_idx], dtype=np.float32)
    x_val = np.ascontiguousarray(val["ctx"], dtype=np.float32)
    x_test = np.ascontiguousarray(test["ctx"], dtype=np.float32)
    print(f"[{data['subset']}] ref={len(x_ref)} val={len(x_val)} test={len(x_test)}", flush=True)

    results: dict[str, dict] = {}
    scores_npz: dict[str, np.ndarray] = {}
    t0 = time.time()
    for seed in args.seeds:
        mr = MiniRocket(random_state=seed, n_jobs=1)
        mr.fit(x_ref)
        f_ref, f_val, f_test = mr.transform(x_ref), mr.transform(x_val), mr.transform(x_test)
        val_s = knn5(f_ref, f_val)
        test_s = knn5(f_ref, f_test)
        results.setdefault("minirocket_knn5", {"seeded": True, "per_seed": {}})
        results["minirocket_knn5"]["per_seed"][str(seed)] = {
            "strict": metrics_for(val_s, test_s, val, test, "strict"),
            "relaxed": metrics_for(val_s, test_s, val, test, "relaxed"),
        }
        scores_npz[f"minirocket_knn5_{seed}__val"] = val_s.astype(np.float64)
        scores_npz[f"minirocket_knn5_{seed}__test"] = test_s.astype(np.float64)
        print(f"[{data['subset']}] seed {seed} done at {time.time() - t0:.0f}s", flush=True)

    payload = {
        "config": args.config,
        "subset": data["subset"],
        "protocol": "locked: fixed engine split, per-regime normalized windows, val-only F1-optimal threshold",
        "methods": {name: {**entry, **{d: aggregate({str(s): e for s, e in entry["per_seed"].items()})[d]
                                      for d in ("strict", "relaxed")}}
                    for name, entry in results.items()},
        "notes": [
            f"MiniRocket (aeon) + kNN k={K} mean Euclidean; 5 seeds vary the MiniRocket kernel draw.",
            f"Healthy training reference subsampled to {REF_CAP} windows (seeded rng 0) for compute; identical subset for all seeds.",
            "Features are MiniRocket PPV features on the 80-cycle context window (all 20 channels).",
        ],
    }
    (out_dir / f"{args.prefix}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / f"{args.prefix}_scores.npz", **scores_npz)
    for s in ("strict", "relaxed"):
        m = payload["methods"]["minirocket_knn5"][s]["auroc"]
        print(f"{data['subset']} {s}: MiniRocket+kNN AUROC {m['mean']:.4f} +- {m['std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
