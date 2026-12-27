"""Run the cheap-method gauntlet on synthetic degradation configs (V8 Stage 2).

Reuses scripts/gauntlet.py helpers with a reduced grid applied to every method.
Methods: raw kNN, context residual, context z-score, PCA, random encoder, self.
MiniRocket / IForest / LSTM-AE / JEPA are not run here (queued: write the config
as npz and run scripts/gauntlet.py on it).

Usage: python scripts/synth_run.py [--runs N] [--seed0 S]
Output: data/external/synth_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import gauntlet as G  # noqa: E402
from models.jepa_1d import Encoder1D  # noqa: E402
from synth_degradation import generate  # noqa: E402

G.BANK_GRID = [100, 500, 10**9]
G.K_GRID = [1, 5]
METHODS = ("x", "res", "zs", "pca", "rnd", "self")


def configs():
    out = []
    for K in (1, 3, 6):
        for r2 in (0.1, 0.5, 0.9):
            for dtype in ("drift", "dynamics", "variance", "regime_dep", "none"):
                for coverage in ("seen", "unseen"):
                    if coverage == "unseen" and K == 1:
                        continue
                    out.append(dict(K=K, r2=r2, dtype=dtype, coverage=coverage))
    for off in (0.5, 2.0):
        for K in (1, 3, 6):
            for r2 in (0.1, 0.9):
                out.append(dict(K=K, r2=r2, dtype="drift", coverage="seen", offset=off))
    for m in ("nl",):
        for K in (3, 6):
            for r2 in (0.5, 0.9):
                out.append(dict(K=K, r2=r2, dtype="drift", coverage="seen", mapping=m))
    for K in (3, 6):
        out.append(dict(K=K, r2=0.9, dtype="drift", coverage="seen", ctx_noise=0.2))
    return out


def run_one(d, seed=0):
    uids = sorted(set(d["unit"].tolist()))
    min_len = min((d["unit"] == u).sum() for u in uids)
    ctx_len = max(4, min(G.CTX, min_len - 1))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uids))
    chunk = int(np.ceil(len(uids) / G.N_FOLDS))
    torch.manual_seed(seed)
    encs = [Encoder1D(in_features=d["x"].shape[1], embed_dim=32, patch_size=4, depth=2, nhead=4)
            for _ in range(3)]
    for e in encs:
        e.eval()
    pooled = {m: ([], []) for m in METHODS}
    for fo in range(G.N_FOLDS):
        test_u = [uids[i] for i in perm[fo * chunk:(fo + 1) * chunk]]
        if not test_u:
            continue
        rest = [u for u in uids if u not in test_u]
        train_u, val_u = rest[1:], [rest[0]]
        win_tr, win_va, win_te = (G.windows_of(d, us, ctx_len) for us in (train_u, val_u, test_u))
        healthy = np.array([w["f"] < 0.3 for w in win_tr])
        w_tr = np.stack([w["w"] for w in win_tr])
        n_reg = max(2, min(6, len(np.unique(np.round(w_tr, 6), axis=0))))
        km = KMeans(n_reg, n_init=3, random_state=0).fit(w_tr)
        reg_tr = km.predict(w_tr)
        x_tr = np.stack([w["ctx"] for w in win_tr]).mean(1)
        mu, sd = x_tr[healthy].mean(0), x_tr[healthy].std(0) + 1e-8
        reg_mean = np.stack([x_tr[healthy & (reg_tr == r)].mean(0) if (healthy & (reg_tr == r)).any()
                             else x_tr[healthy].mean(0) for r in range(km.n_clusters)])
        reg_sd = np.stack([x_tr[healthy & (reg_tr == r)].std(0) if (healthy & (reg_tr == r)).sum() > 5
                           else x_tr[healthy].std(0) for r in range(km.n_clusters)]) + 1e-8
        pca = PCA(min(8, d["x"].shape[1], int(healthy.sum())), random_state=0).fit(x_tr[healthy])
        packs = {}
        for name, win in (("val", win_va), ("test", win_te)):
            ctx = np.stack([w["ctx"] for w in win])
            x = np.clip((ctx.mean(1) - mu) / sd, -1e4, 1e4)
            rg = km.predict(np.stack([w["w"] for w in win]))
            p = {"x": x, "y": (np.array([w["f"] for w in win]) > 0.5).astype(int),
                 "unit": np.array([w["unit"] for w in win]),
                 "f": np.array([w["f"] for w in win])}
            p["res"] = x - reg_mean[rg]
            p["zs"] = (x - reg_mean[rg]) / reg_sd[rg]
            p["pca"] = pca.transform(x)
            with torch.no_grad():
                t = torch.as_tensor(ctx, dtype=torch.float32)
                p["rnd"] = np.stack([e(t).mean(1).numpy() for e in encs]).mean(0)
            out = np.zeros_like(x)
            for u in np.unique(p["unit"]):
                m = p["unit"] == u
                early = m & (p["f"] < np.quantile(p["f"][m], 0.1))
                out[m] = (x[m] - x[early].mean(0)) / (x[early].std(0) + 1e-8)
            p["self"] = np.linalg.norm(out, axis=1)
            packs[name] = p
        src = win_tr
        banks = {}
        for key in ("x", "res", "zs", "pca", "rnd"):
            arr = np.stack([w["ctx"] for w in src]).mean(1)
            if key == "x":
                arr = np.clip((arr - mu) / sd, -1e4, 1e4)
            elif key == "res":
                arr = ((arr - mu) / sd) - reg_mean[reg_tr]
            elif key == "zs":
                arr = (((arr - mu) / sd) - reg_mean[reg_tr]) / reg_sd[reg_tr]
            elif key == "pca":
                arr = pca.transform((arr - mu) / sd)
            elif key == "rnd":
                with torch.no_grad():
                    t = torch.as_tensor(np.stack([w["ctx"] for w in src]), dtype=torch.float32)
                    arr = np.stack([e(t).mean(1).numpy() for e in encs]).mean(0)
            banks[key] = arr[healthy]
        for m in METHODS:
            if m == "self":
                s = packs["test"]["self"]
            else:
                _, (b, k) = G.grid_select(banks[m], packs["val"][m], packs["val"]["y"])
                s = G.knn_scores(banks[m][:b], packs["test"][m], k)
            pooled[m][0].append(s)
            pooled[m][1].append(packs["test"]["y"])
    res = {}
    for m in METHODS:
        s = np.concatenate(pooled[m][0])
        y = np.concatenate(pooled[m][1])
        res[m] = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    return res


def main():
    runs = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 10**9
    seeds = [0, 1, 2]
    cfgs = configs()
    out, n = [], 0
    dst = ROOT / "data" / "external" / "synth_results.json"
    if dst.exists() and "--fresh" not in sys.argv:
        out = json.load(open(dst))
    done = {(str(r["cfg"]), r["seed"]) for r in out}
    for ci, cfg in enumerate(cfgs):
        for seed in seeds:
            if n >= runs:
                break
            if (str(cfg), seed) in done:
                continue
            d = generate(cfg, seed=seed)
            a = run_one(d, seed=seed)
            vals = {m: v for m, v in a.items() if v is not None}
            winner = max(vals, key=vals.get) if vals else None
            out.append({"cfg": cfg, "seed": seed, "auroc": a, "winner": winner})
            n += 1
            if n % 10 == 0:
                json.dump(out, open(dst, "w"))
                print(f"{n} runs, last {cfg} seed {seed} -> {winner} ({vals})", flush=True)
        if n >= runs and "--all" not in sys.argv:
            break
    json.dump(out, open(dst, "w"))
    print(f"saved {len(out)} runs to {dst}")


if __name__ == "__main__":
    main()
