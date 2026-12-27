"""Adapter: MSL/SMAP spacecraft telemetry (Telemanom format) -> windowed npz splits.

Protocol (logged per dataset in metadata.json):
- channels are filtered to one spacecraft and the modal feature width; excluded ids logged
- features standardized with train mean/std (single regime; conditions = zeros)
- windows: context 80, future 20, stride 40
- window label y=1 if any labeled anomaly point falls in the FUTURE span
- clear mask=1 only if the CONTEXT span is anomaly-free (windows straddling an anomaly
  in their context are excluded from scoring)
- channels split (seeded) into val (threshold selection) and test halves; train windows
  come from the normal-only train files
- rul is a label proxy: 1000 for normal windows, 0 for anomalous (relaxed == strict)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTEXT, FUTURE, STRIDE = 80, 20, 40


def _intervals(seq: str) -> list[tuple[int, int]]:
    out = []
    for a, b in json.loads(seq):
        out.append((int(a), int(b)))
    return out


def _point_labels(n: int, intervals: list[tuple[int, int]]) -> np.ndarray:
    lab = np.zeros(n, dtype=np.int8)
    for a, b in intervals:
        lab[max(0, a):min(n, b + 1)] = 1
    return lab


def _windows(arr: np.ndarray, labels: np.ndarray, stride: int) -> dict:
    n, c = arr.shape
    ctx, fut, y, clear, starts = [], [], [], [], []
    for i in range(0, n - CONTEXT - FUTURE + 1, stride):
        cspan = labels[i:i + CONTEXT]
        fspan = labels[i + CONTEXT:i + CONTEXT + FUTURE]
        ctx.append(arr[i:i + CONTEXT])
        fut.append(arr[i + CONTEXT:i + CONTEXT + FUTURE])
        y.append(int(fspan.any()))
        clear.append(int(not cspan.any()))
        starts.append(i)
    return {
        "ctx": np.asarray(ctx, dtype=np.float32),
        "fut": np.asarray(fut, dtype=np.float32),
        "y": np.asarray(y, dtype=np.int8),
        "clear": np.asarray(clear, dtype=np.int8),
        "start": np.asarray(starts, dtype=np.int32),
    }


def _concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def prepare(data_dir: Path, spacecraft: str, out_dir: Path, labels_csv: Path,
            split_seed: int = 42) -> dict:
    rows = list(csv.DictReader(open(labels_csv, encoding="utf-8")))
    rows = [r for r in rows if r["spacecraft"] == spacecraft]
    widths = {}
    for r in rows:
        p = data_dir / "test" / f"{r['chan_id']}.npy"
        if p.exists():
            widths[r["chan_id"]] = np.load(p).shape[1]
    modal = max(set(widths.values()), key=list(widths.values()).count)
    kept = sorted(c for c, w in widths.items() if w == modal)
    excluded = sorted(c for c in widths if c not in kept)
    rng = np.random.default_rng(split_seed)
    shuffled = np.array(kept)
    rng.shuffle(shuffled)
    val_ids = sorted(shuffled[: len(shuffled) // 2].tolist())
    test_ids = sorted(shuffled[len(shuffled) // 2:].tolist())

    stat_sum, stat_sq, n_pts = np.zeros(modal), np.zeros(modal), 0
    for c in kept:
        tr = np.load(data_dir / "train" / f"{c}.npy")
        stat_sum += tr.sum(0)
        stat_sq += (tr ** 2).sum(0)
        n_pts += len(tr)
    mean = stat_sum / n_pts
    std = np.sqrt(np.maximum(stat_sq / n_pts - mean ** 2, 1e-8))
    std = np.maximum(std, 1e-3)

    by_id = {r["chan_id"]: r for r in rows}
    train_parts, val_parts, test_parts = [], [], []
    for c in kept:
        tr = (np.load(data_dir / "train" / f"{c}.npy") - mean) / std
        te = (np.load(data_dir / "test" / f"{c}.npy") - mean) / std
        lab_tr = np.zeros(len(tr), dtype=np.int8)
        lab_te = _point_labels(len(te), _intervals(by_id[c]["anomaly_sequences"]))
        w_tr = _windows(tr, lab_tr, STRIDE)
        w_te = _windows(te, lab_te, STRIDE)
        train_parts.append(w_tr)
        (val_parts if c in val_ids else test_parts).append(w_te)

    def finalize(parts: list[dict], channel_ids) -> dict:
        d = _concat(parts)
        n = len(d["y"])
        d["conditions"] = np.zeros((n, 3), np.float32)
        d["rul"] = np.where(d["y"] == 1, 0, 1000).astype(np.int32)
        d["engine"] = np.repeat(np.arange(len(parts)), [len(p["y"]) for p in parts]).astype(np.int16)
        d["end_cycle"] = d["start"].astype(np.int16)
        d.pop("start")
        return d

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": finalize(train_parts, kept),
              "val": finalize(val_parts, val_ids),
              "test": finalize(test_parts, test_ids)}
    for name, d in splits.items():
        np.savez_compressed(out_dir / f"{name}.npz", **d)
    meta = {
        "dataset": f"{spacecraft.lower()}_telemetry",
        "spacecraft": spacecraft,
        "source": "Telemanom SMAP/MSL data (Kaggle mirror patrickfleith/nasa-anomaly-detection-dataset-smap-msl)",
        "features": [f"ch{i}" for i in range(modal)],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "condition_features": ["c0", "c1", "c2"],
        "condition_mean": [0.0, 0.0, 0.0],
        "condition_std": [1.0, 1.0, 1.0],
        "context_len": CONTEXT, "future_len": FUTURE,
        "healthy_rul": 125, "anomaly_rul": 60,
        "n_channels_kept": len(kept), "n_channels_excluded": len(excluded),
        "excluded_channels": excluded, "feature_width": modal,
        "val_channels": val_ids, "test_channels": test_ids,
        "context_len": CONTEXT, "future_len": FUTURE, "stride": STRIDE,
        "label_rule": "y = any anomaly point in future span; clear = no anomaly point in context span",
        "split_counts": {k: int(len(v["y"])) for k, v in splits.items()},
        "anomaly_counts": {k: int(v["y"].sum()) for k, v in splits.items()},
        "clear_counts": {k: int(v["clear"].sum()) for k, v in splits.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (ROOT / "data" / "processed" / f"fixed_split_{spacecraft.lower()}.json").write_text(
        json.dumps({"val_channels": val_ids, "test_channels": test_ids, "seed": split_seed}, indent=1),
        encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/msl_smap/data/data")
    ap.add_argument("--labels", default="data/raw/msl_smap/labeled_anomalies.csv")
    ap.add_argument("--out-root", default="data")
    args = ap.parse_args()
    raw = ROOT / args.raw
    labels_csv = ROOT / args.labels
    for spacecraft in ("MSL", "SMAP"):
        out = ROOT / args.out_root / f"processed_{spacecraft.lower()}"
        meta = prepare(raw, spacecraft, out, labels_csv)
        print(spacecraft, json.dumps({k: meta[k] for k in ("n_channels_kept", "n_channels_excluded",
                                                          "split_counts", "anomaly_counts",
                                                          "clear_counts")}))


if __name__ == "__main__":
    main()
