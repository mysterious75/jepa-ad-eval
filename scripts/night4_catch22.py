"""C2: catch22 features + kNN as an additional cheap competitor (dev screen only).

catch22 per channel of the context window, concatenated, kNN k=5 on val engines.
Output: data/processed_{dataset}/night4/night4_catch22.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pycatch22
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline import load_split  # noqa: E402


def catch22_features(x: np.ndarray) -> np.ndarray:
    n, t, c = x.shape
    feats = np.empty((n, c * 22), dtype=np.float32)
    for i in range(n):
        vals = []
        for ch in range(c):
            out = pycatch22.catch22_all(x[i, :, ch].tolist(), catch24=False)
            vals.extend(out["values"])
        feats[i] = vals
    return feats


def knn(bank: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    d = np.sqrt(np.maximum((query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :]
                           - 2 * query @ bank.T, 0.0))
    idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
    return np.take_along_axis(d, idx, axis=1).mean(1)


def run(dataset: str) -> dict:
    d = ROOT / "data" / f"processed_{dataset}"
    train = load_split("train", d)
    val = load_split("val", d)
    healthy = train["rul"] > 125
    rng = np.random.default_rng(0)
    idx = np.where(healthy)[0]
    if len(idx) > 2000:
        idx = rng.choice(idx, 2000, replace=False)
    bank = catch22_features(train["ctx"][idx])
    query = catch22_features(val["ctx"])
    m = val["clear"].astype(bool)
    out = {}
    for k in (1, 3, 5, 10, 20):
        s = knn(bank, query, k)
        out[f"catch22_k{k}"] = float(roc_auc_score(val["y"][m], s[m]))
    (d / "night4").mkdir(exist_ok=True)
    (d / "night4" / "night4_catch22.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(dataset, {k: round(v, 4) for k, v in out.items()}, flush=True)
    return out


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["fd002"]:
        run(ds)
