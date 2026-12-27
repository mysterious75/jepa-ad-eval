"""Stage 0c: numpy-only reimplementation of raw kNN, residual kNN, self-baseline.

Splits (folds, windows) are reused from scripts/gauntlet.py to keep them
identical; the scoring, the bank/k grid and AUROC are reimplemented here in
plain numpy. Tolerance 0.01 AUROC against the stored gauntlet JSON.

Usage: python scripts/reimpl_gauntlet.py bearings_xjtu bearings_pronostia
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gauntlet import N_FOLDS, windows_of  # noqa: E402

BANK_GRID = [100, 250, 500, 1000, 2000, 10**9]
K_GRID = [1, 3, 5, 10, 20]


def dist_mean(bank, q, k):
    d = ((q[:, None, :] - bank[None, :, :]) ** 2).sum(-1) ** 0.5
    part = np.partition(d, min(k, d.shape[1]) - 1, axis=1)[:, :min(k, d.shape[1])]
    return part.mean(1)


def rank_auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    npos = (y == 1).sum()
    nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def select(bank, q, y):
    best, cfg = -1, (min(100, len(bank)), 1)
    for b in BANK_GRID:
        bb = bank[: min(b, len(bank))]
        if len(bb) < 5:
            continue
        for k in K_GRID:
            a = rank_auc(y, dist_mean(bb, q, k))
            if a > best:
                best, cfg = a, (len(bb), k)
    return cfg


def load(name):
    d = dict(np.load(ROOT / "data" / "external" / f"{name}.npz", allow_pickle=True))
    if "x" not in d:
        d["x"] = d["feat"]
    if "w" not in d:
        d["w"] = d["cond"][:, None].astype(float)
    if "f" not in d:
        f = np.zeros(len(d["unit"]))
        for u in np.unique(d["unit"]):
            m = d["unit"] == u
            tt = d["t"][m].astype(float)
            f[m] = (tt - tt.min()) / (tt.max() - tt.min() + 1e-12)
        d["f"] = f
    return d


def main() -> None:
    for name in sys.argv[1:]:
        d = load(name)
        uids = sorted(set(d["unit"].tolist()))
        stored = json.load(open(ROOT / "data" / "external" / f"{name}_gauntlet.json"))
        min_len = min((d["unit"] == u).sum() for u in uids)
        ctx_len = max(4, min(32, min_len - 1))
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(uids))
        chunk = int(np.ceil(len(uids) / N_FOLDS))
        res = {"raw": [], "res": [], "self": []}
        for fi in range(N_FOLDS):
            test_u = [uids[i] for i in perm[fi * chunk:(fi + 1) * chunk]]
            if not test_u:
                continue
            rest = [u for u in uids if u not in test_u]
            train_u, val_u = rest[1:], [rest[0]]
            wtr, wva, wte = (windows_of(d, us, ctx_len) for us in (train_u, val_u, test_u))
            healthy = np.array([w["f"] < 0.3 for w in wtr])
            x_tr = np.stack([w["ctx"] for w in wtr]).mean(1)
            wv = np.stack([w["w"] for w in wtr])
            km = KMeans(max(2, min(6, len(np.unique(np.round(wv, 6), axis=0)))), n_init=3, random_state=0).fit(wv)
            reg_tr = km.labels_
            mu, sd = x_tr[healthy].mean(0), x_tr[healthy].std(0) + 1e-8
            reg_mean = np.stack([x_tr[healthy & (reg_tr == r)].mean(0) if (healthy & (reg_tr == r)).any()
                                 else x_tr[healthy].mean(0) for r in range(km.n_clusters)])
            tr = {"raw": (x_tr - mu) / sd}
            tr["res"] = tr["raw"] - reg_mean[reg_tr]
            for split, win in (("val", wva), ("test", wte)):
                x = (np.stack([w["ctx"] for w in win]).mean(1) - mu) / sd
                rg = km.predict(np.stack([w["w"] for w in win]))
                if split == "val":
                    q = {"raw": x, "res": x - reg_mean[rg]}
                    y = (np.array([w["f"] for w in win]) > 0.5).astype(int)
                    banks = {k: v[healthy] for k, v in tr.items()}
            y_te = (np.array([w["f"] for w in wte]) > 0.5).astype(int)
            for key in ("raw", "res"):
                b, k = select(banks[key], q[key], y)
                res[key].append((y_te, dist_mean(banks[key][:b], x - reg_mean[rg] if key == "res" else x, k)))
            out = np.zeros_like(x)
            for u in np.unique(np.array([w["unit"] for w in wte])):
                m = np.array([w["unit"] for w in wte]) == u
                ft = np.array([w["f"] for w in wte])
                early = m & (ft < np.quantile(ft[m], 0.1))
                if early.sum() == 0:
                    early = m & (ft == ft[m].min())
                out[m] = (x[m] - x[early].mean(0)) / (x[early].std(0) + 1e-8)
            res["self"].append((y_te, np.linalg.norm(out, axis=1)))
        print(name)
        for key, v in res.items():
            y = np.concatenate([a for a, _ in v])
            sc = np.concatenate([b for _, b in v])
            mine = rank_auc(y, sc)
            re_json = stored["x" if key == "raw" else key]["auroc"]
            flag = "OK" if abs(mine - re_json) <= 0.01 else "MISMATCH"
            print(f"  {key}: reimpl={mine:.4f} stored={re_json:.4f} {flag}")


if __name__ == "__main__":
    main()
