"""Adapter: TSB-AD-M multivariate series -> windowed npz splits.

Deviation from the TSB-AD per-series protocol (logged): to share one JEPA model we pool
series that have the same channel width (default 19, the second-largest group, 30 series)
and split those series into val/test halves instead of scoring each series with its own
model. The train portion of each series is the normal prefix before the `tr_` index in the
file name; labels come from the Label column on the post-`tr` evaluation timeline.
Window rule matches the MSL/SMAP adapter: y = anomaly in future span, clear = no anomaly
in context span.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.night2_prepare_extra import _windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STRIDE = 100


def prepare(src: Path, out_dir: Path, width: int, split_seed: int = 42) -> dict:
    files = sorted(src.glob("*.csv"))
    chosen = []
    for p in files:
        with p.open(encoding="utf-8") as fh:
            ncol = len(fh.readline().strip().split(",")) - 1
        if ncol == width:
            chosen.append(p)
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(chosen))
    val_ids = sorted(order[: len(chosen) // 2].tolist())
    test_ids = sorted(order[len(chosen) // 2:].tolist())

    train_parts, val_parts, test_parts = [], [], []
    for i, p in enumerate(chosen):
        df = pd.read_csv(p)
        feats = df.drop(columns=["Label"]).to_numpy(dtype=np.float64)
        labels = df["Label"].to_numpy().astype(np.int8)
        tr = int(re.search(r"_tr_(\d+)_", p.name).group(1))
        tr = min(tr, len(df) - 1)
        mean = feats[:tr].mean(0)
        std = np.maximum(feats[:tr].std(0), 1e-3)
        x = (feats - mean) / std
        w_tr = _windows(x[:tr].astype(np.float32), labels[:tr], STRIDE)
        w_ev = _windows(x[tr:].astype(np.float32), labels[tr:], STRIDE)
        train_parts.append(w_tr)
        (val_parts if i in val_ids else test_parts).append(w_ev)

    def finalize(parts: list[dict]) -> dict:
        d = {k: np.concatenate([q[k] for q in parts], axis=0) for k in parts[0]}
        n = len(d["y"])
        d["conditions"] = np.zeros((n, 3), np.float32)
        d["rul"] = np.where(d["y"] == 1, 0, 1000).astype(np.int32)
        d["engine"] = np.repeat(np.arange(len(parts)), [len(q["y"]) for q in parts]).astype(np.int16)
        d["end_cycle"] = d["start"].astype(np.int16)
        d.pop("start")
        return d

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": finalize(train_parts), "val": finalize(val_parts),
              "test": finalize(test_parts)}
    for name, d in splits.items():
        np.savez_compressed(out_dir / f"{name}.npz", **d)
    mean_len = int(np.mean([len(pd.read_csv(p)) for p in chosen]))
    meta = {
        "dataset": "tsb_ad_m",
        "source": "TSB-AD-M (thedatum.org/datasets/TSB-AD-M.zip), NeurIPS 2024 D&B benchmark",
        "features": [f"ch{i}" for i in range(width)],
        "mean": [0.0] * width, "std": [1.0] * width,
        "condition_features": ["c0", "c1", "c2"],
        "condition_mean": [0.0, 0.0, 0.0], "condition_std": [1.0, 1.0, 1.0],
        "context_len": 80, "future_len": 20, "healthy_rul": 125, "anomaly_rul": 60,
        "width": width, "n_series": len(chosen), "mean_series_length": mean_len,
        "val_series": val_ids, "test_series": test_ids,
        "stride": STRIDE,
        "label_rule": "y = anomaly in future span; clear = no anomaly in context span",
        "deviation": "series pooled by channel width and split into val/test halves instead of per-series models; "
                     "standardization per series on its pre-tr normal prefix",
        "split_counts": {k: int(len(v["y"])) for k, v in splits.items()},
        "anomaly_counts": {k: int(v["y"].sum()) for k, v in splits.items()},
        "clear_counts": {k: int(v["clear"].sum()) for k, v in splits.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (ROOT / "data" / "processed" / "fixed_split_tsbad.json").write_text(
        json.dumps({"val_series": val_ids, "test_series": test_ids, "seed": split_seed}, indent=1),
        encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/tsb_ad/TSB-AD-M")
    ap.add_argument("--out", default="data/processed_tsbad")
    ap.add_argument("--width", type=int, default=19)
    args = ap.parse_args()
    meta = prepare(ROOT / args.src, ROOT / args.out, args.width)
    print(json.dumps({k: meta[k] for k in ("width", "n_series", "split_counts",
                                          "anomaly_counts", "clear_counts")}))


if __name__ == "__main__":
    main()

