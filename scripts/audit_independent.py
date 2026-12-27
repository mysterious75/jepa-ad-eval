"""D: independent scorer (sklearn NearestNeighbors), sanity-failure suite.

D1 raw kNN and saved random-encoder scores are recomputed without the project's
scoring code (only data loading from the npz files). D3 checks that shuffled
labels give ~0.5 and measures the AUROC inflation of a deliberate bank leak.
D2 (JEPA checkpoint embeddings) needs the model code and is covered by
audit_numbers.py against the bank-variance band.

Output: data/processed_fd002/audit/audit_independent.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]


def auroc_rank(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def knn_nn(bank: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k).fit(bank)
    dist, _ = nn.kneighbors(query)
    return dist.mean(1)


def main() -> None:
    out = {}
    for ds in ("fd002", "fd004"):
        d = ROOT / "data" / f"processed_{ds}"
        train, te = np.load(d / "train.npz"), np.load(d / "test.npz")
        m = te["clear"].astype(bool)
        healthy = train["rul"] > 125
        bank = train["fut"][healthy].reshape(healthy.sum(), -1)
        query = te["fut"].reshape(len(te["fut"]), -1)
        raw = knn_nn(bank, query, 5)
        res = {"raw_knn5_independent": auroc_rank(te["y"][m], raw[m])}

        base = np.load(d / "night_baselines_scores.npz")
        res["rndenc_seed42_from_saved_scores"] = auroc_rank(
            te["y"][m], base["rndenc_knn5_42__test"][m])

        rng = np.random.default_rng(0)
        y_shuf = te["y"][m].copy()
        rng.shuffle(y_shuf)
        res["shuffled_labels_auroc"] = auroc_rank(y_shuf, raw[m])

        leak_bank = []
        for e in np.unique(te["engine"]):
            own = (te["engine"] == e) & (te["rul"] > 125)
            leak_bank.append(te["fut"][own])
        leak_bank = np.concatenate(leak_bank + [train["fut"][healthy]]).reshape(-1, query.shape[1])
        leaked = knn_nn(leak_bank, query, 5)
        res["leaked_bank_auroc"] = auroc_rank(te["y"][m], leaked[m])
        res["leak_inflation"] = res["leaked_bank_auroc"] - res["raw_knn5_independent"]
        out[ds] = res
        print(ds, {k: round(v, 4) for k, v in res.items()}, flush=True)
    p = ROOT / "data" / "processed_fd002" / "audit" / "audit_independent.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
