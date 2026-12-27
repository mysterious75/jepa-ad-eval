"""New-dataset gauntlet (docs/SCOUT_PREREG.md).

Same folds, same bank/k grid and same val-only selection for every method.
Input npz: x (n, d) features, w (n, c) context, unit, t (order), y (anomaly), f (life frac).

Labels: the default headline mode is the life-fraction proxy y = (f > 0.5),
which marks the latter half of each unit's life; it is NOT physical fault onset.
The aux adapter (`scripts/aux_adapters.py`) separately stores battery y=(f>0.5)
and milling y=(VB > 0.5*max VB), but the gauntlet default ignores the stored y
column so historical numbers remain unchanged. Use `--label-mode stored` to
run the explicit stored-label ablation where the input npz has an `y` array
(battery/milling/synthetic; not the bearing files).

Usage:
  python scripts/gauntlet.py data/external/bearings_pronostia.npz
  python scripts/gauntlet.py data/external/battery_aux.npz --label-mode stored

Methods: raw kNN, per-regime residual kNN, per-regime z-score kNN, PCA kNN,
MiniRocket kNN, random-init encoder x5, per-unit self-baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.jepa_1d import Encoder1D  # noqa: E402

CTX, STRIDE = 32, 8
BANK_GRID = [100, 250, 500, 1000, 2000, 10**9]
K_GRID = [1, 3, 5, 10, 20]
N_FOLDS = 5
SELF_N = [5, 10, 20, 30, 50]
CENTER_N = 10


class LSTMAE(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = torch.nn.LSTM(d, 16, batch_first=True)
        self.dec = torch.nn.LSTM(16, 16, batch_first=True)
        self.out = torch.nn.Linear(16, d)

    def forward(self, x):
        z, _ = self.enc(x)
        h, _ = self.dec(z)
        return self.out(h)
CAP_PER_UNIT = 300


def knn_scores(bank, query, k):
    bank = np.nan_to_num(bank)
    query = np.nan_to_num(query)
    nn = NearestNeighbors(n_neighbors=min(k, len(bank))).fit(bank)
    d, _ = nn.kneighbors(query)
    return d.mean(1)


def grid_select(bank_pool, val_q, val_y):
    best = (-1.0, (min(100, len(bank_pool)), 1))
    for b in BANK_GRID:
        bb = bank_pool[: min(b, len(bank_pool))]
        if len(bb) < 5:
            continue
        for k in K_GRID:
            if len(np.unique(val_y)) < 2:
                continue
            a = roc_auc_score(val_y, knn_scores(bb, val_q, k))
            if a > best[0]:
                best = (a, (min(b, len(bank_pool)), k))
    return best[0], best[1]


def self_scores(x, unit, n_first):
    """Past-only self-baseline: z-score each unit by its FIRST n_first windows."""
    out = np.zeros_like(x)
    for u in np.unique(unit):
        m = unit == u
        first = np.flatnonzero(m)[:n_first]
        out[m] = (x[m] - x[first].mean(0)) / (x[first].std(0) + 1e-8)
    return np.linalg.norm(out, axis=1)


def windows_of(d, uids, ctx_len):
    out = []
    labels = d.get("y")
    for u in uids:
        idx = np.flatnonzero(d["unit"] == u)
        idx = idx[np.argsort(d["t"][idx])]
        x, w, f = d["x"][idx], d["w"][idx], d["f"][idx]
        y = labels[idx] if labels is not None else None
        stride = max(STRIDE, int(np.ceil(len(x) / CAP_PER_UNIT)))
        for e in range(ctx_len, len(x) + 1, stride):
            out.append({"ctx": x[e - ctx_len:e], "w": w[e - 1], "f": f[e - 1],
                        "unit": int(u), "label": int(y[e - 1]) if y is not None else None})
    return out


def main() -> None:
    label_mode = "life_fraction"
    if "--label-mode" in sys.argv:
        i = sys.argv.index("--label-mode")
        if i + 1 >= len(sys.argv):
            raise SystemExit("--label-mode requires life_fraction or stored")
        label_mode = sys.argv[i + 1]
        if label_mode not in ("life_fraction", "stored"):
            raise SystemExit("--label-mode must be life_fraction or stored")
    if "--stored-labels" in sys.argv:
        label_mode = "stored"
    path = Path(sys.argv[1])
    d = dict(np.load(path, allow_pickle=True))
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
    uids = sorted(set(d["unit"].tolist()))
    for key in ("x", "w", "f", "t"):
        d[key] = np.nan_to_num(np.asarray(d[key], np.float64))
    min_len = min((d["unit"] == u).sum() for u in uids)
    ctx_len = max(4, min(CTX, min_len - 1))
    if ctx_len != CTX:
        print(f"  window shortened to {ctx_len} (shortest unit has {min_len} rows)")
    n_feat = d["x"].shape[1]
    n_ctx = d["w"].shape[1]
    rng = np.random.default_rng(0)
    folds = []
    if "--stratify" in sys.argv:
        wu = {u: float(np.round(np.median(d["w"][d["unit"] == u]), 6)) for u in uids}
        order = sorted(uids, key=lambda u: (wu[u], u))
        fold_of = {u: i % N_FOLDS for i, u in enumerate(order)}
        for f in range(N_FOLDS):
            test_u = [u for u in order if fold_of[u] == f]
            if not test_u:
                continue
            rest = [u for u in order if u not in test_u]
            folds.append((rest[1:], [rest[0]], test_u))
    else:
        perm = rng.permutation(len(uids))
        chunk = int(np.ceil(len(uids) / N_FOLDS))
        for f in range(N_FOLDS):
            test_u = [uids[i] for i in perm[f * chunk:(f + 1) * chunk]]
            if not test_u:
                continue
            rest = [u for u in uids if u not in test_u]
            folds.append((rest[1:], [rest[0]], test_u))
    print(f"{path.name}: units={len(uids)} feats={n_feat} ctx={n_ctx} folds={len(folds)} label_mode={label_mode}")

    torch.manual_seed(0)
    encs = [Encoder1D(in_features=n_feat, embed_dim=64, patch_size=4, depth=2, nhead=4) for _ in range(5)]
    for e in encs:
        e.eval()

    from aeon.transformations.collection.convolution_based import MiniRocket
    mr = MiniRocket(random_state=0)

    state = []
    for fold, (train_u, val_u, test_u) in enumerate(folds):
        win_tr, win_va, win_te = (windows_of(d, us, ctx_len) for us in (train_u, val_u, test_u))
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
        pca = PCA(min(8, n_feat, int(healthy.sum())), random_state=0).fit(x_tr[healthy])
        pack = {"fold": fold, "km": km, "mu": mu, "sd": sd, "reg_mean": reg_mean,
                "reg_sd": reg_sd, "pca": pca}
        for name, win in (("val", win_va), ("test", win_te)):
            ctx = np.stack([w["ctx"] for w in win])
            x = np.clip((ctx.mean(1) - mu) / sd, -1e4, 1e4)
            ww = np.stack([w["w"] for w in win])
            rg = km.predict(ww)
            if label_mode == "stored":
                if any(w.get("label") is None for w in win):
                    raise SystemExit("--label-mode stored requires an input npz with an `y` array")
                p = {"x": x, "w": ww, "reg": rg,
                     "y": np.array([w["label"] for w in win]).astype(int),
                     "unit": np.array([w["unit"] for w in win]),
                     "f": np.array([w["f"] for w in win])}
            else:
                p = {"x": x, "w": ww, "reg": rg,
                     "y": (np.array([w["f"] for w in win]) > 0.5).astype(int),
                     "unit": np.array([w["unit"] for w in win]),
                     "f": np.array([w["f"] for w in win])}
            p["res"] = x - reg_mean[rg]
            p["zs"] = (x - reg_mean[rg]) / reg_sd[rg]
            p["pca"] = pca.transform(x)
            with torch.no_grad():
                t = torch.as_tensor(ctx, dtype=torch.float32)
                p["rnd"] = np.stack([e(t).mean(1).numpy() for e in encs]).mean(0)
            mr_in = ctx if ctx.shape[1] >= 9 else np.pad(ctx, ((0, 0), (0, 9 - ctx.shape[1]), (0, 0)))
            p["mr"] = mr.fit_transform(mr_in.transpose(0, 2, 1)).astype(np.float64)
            p["ctx"] = ctx
            p["self"] = np.zeros_like(x)
            pack[name] = p
        # per-unit self baseline has no train bank: it normalizes each unit by its own first 10%
        for name in ("val", "test"):
            p, out = pack[name], np.zeros_like(pack[name]["x"])
            for u in np.unique(p["unit"]):
                m = p["unit"] == u
                early = m & (p["f"] < np.quantile(p["f"][m], 0.1))
                if early.sum() == 0:
                    early = m & (p["f"] == p["f"][m].min())
                out[m] = (p["x"][m] - p["x"][early].mean(0)) / (p["x"][early].std(0) + 1e-8)
            pack[name]["self"] = np.linalg.norm(out, axis=1)
        # deployable self variants (first N windows) and unit-centered controls
        for name in ("val", "test"):
            p = pack[name]
            for N in SELF_N:
                p[f"selfN{N}"] = self_scores(p["x"], p["unit"], N)
            for key, ck in (("x", "cx"), ("rnd", "cr")):
                cen = p[key].copy()
                for u in np.unique(p["unit"]):
                    m = p["unit"] == u
                    cen[m] = p[key][m] - p[key][m][:CENTER_N].mean(0)
                p[ck] = cen
        src = win_tr
        unit_tr = np.array([w["unit"] for w in win_tr])
        for key in ("x", "res", "zs", "pca", "rnd", "mr"):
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
            elif key == "mr":
                cx = np.stack([w["ctx"] for w in src])
                cx = cx if cx.shape[1] >= 9 else np.pad(cx, ((0, 0), (0, 9 - cx.shape[1]), (0, 0)))
                arr = mr.fit_transform(cx.transpose(0, 2, 1)).astype(np.float64)
            pack["val"]["bank_" + key] = arr[healthy]
        for key, ck in (("x", "cx"), ("rnd", "cr")):
            base = pack["val"]["bank_" + key]
            ub = unit_tr[healthy]
            cen = base.copy()
            for u in np.unique(ub):
                m = ub == u
                cen[m] = base[m] - base[m][:CENTER_N].mean(0)
            pack["val"]["bank_" + ck] = cen
        torch.manual_seed(0)
        ae = LSTMAE(n_feat)
        opt = torch.optim.Adam(ae.parameters(), 1e-3)
        xtr = torch.as_tensor(np.stack([w["ctx"] for w in win_tr])[healthy], dtype=torch.float32)
        for _ in range(15):
            perm2 = torch.randperm(len(xtr))
            for i in range(0, len(xtr), 32):
                bb = xtr[perm2[i:i + 32]]
                loss = ((ae(bb) - bb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        ae.eval()
        ae0 = LSTMAE(n_feat)
        ae0.eval()
        with torch.no_grad():
            for name in ("val", "test"):
                ct = torch.as_tensor(pack[name]["ctx"], dtype=torch.float32)
                pack[name]["ae"] = ((ae(ct) - ct) ** 2).mean(dim=(1, 2)).numpy()
                pack[name]["ae0"] = ((ae0(ct) - ct) ** 2).mean(dim=(1, 2)).numpy()
        iso = IsolationForest(random_state=0).fit(pack["val"]["bank_x"])
        for name in ("val", "test"):
            pack[name]["if"] = -iso.score_samples(pack[name][name if False else "x"])
        state.append(pack)
        print(f"  fold {fold}: train {len(win_tr)} val {len(win_va)} test {len(win_te)}")

    out = {}
    for key in ("x", "res", "zs", "pca", "rnd", "mr", "self", "if", "ae", "ae0", "cx", "cr", "selfN"):
        scores, ys, units, cfgs, vaucs = [], [], [], [], []
        for p in state:
            if key in ("self", "if", "ae", "ae0"):
                s = p["test"][key]
                cfgs.append({"fold": p["fold"], "bank": None, "k": None})
                va = roc_auc_score(p["val"]["y"], p["val"][key]) if len(np.unique(p["val"]["y"])) > 1 else None
            elif key == "selfN":
                best = (-1.0, SELF_N[0])
                for N in SELF_N:
                    if len(np.unique(p["val"]["y"])) < 2:
                        continue
                    a = roc_auc_score(p["val"]["y"], p["val"][f"selfN{N}"])
                    if a > best[0]:
                        best = (a, N)
                cfgs.append({"fold": p["fold"], "bank": None, "k": None, "N": best[1]})
                va = best[0]
                s = p["test"][f"selfN{best[1]}"]
            else:
                bank_key = {"cx": "bank_cx", "cr": "bank_cr"}.get(key, "bank_" + key)
                va, (b, k) = grid_select(p["val"][bank_key], p["val"][key], p["val"]["y"])
                cfgs.append({"fold": p["fold"], "bank": b, "k": k})
                p["cfg_" + key] = (b, k, bank_key)
                s = knn_scores(p["val"][bank_key][:b], p["test"][key], k)
            p["sc_" + key] = s
            scores.append(s)
            ys.append(p["test"]["y"])
            units.append(p["test"]["unit"])
            vaucs.append(va)
        y, s, u = np.concatenate(ys), np.concatenate(scores), np.concatenate(units)
        out[key] = {"auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None,
                    "cfg": cfgs, "val_auc": vaucs}
    names = list(out)
    for a in names:
        for bname in names:
            if a >= bname or out[a]["auroc"] is None or out[bname]["auroc"] is None:
                continue
            pu = np.concatenate([p["test"]["unit"] for p in state])
            sa = np.concatenate([p["sc_" + a] for p in state])
            sb = np.concatenate([p["sc_" + bname] for p in state])
            yy = np.concatenate([p["test"]["y"] for p in state])
            rng2 = np.random.default_rng(0)
            diffs = []
            for _ in range(2000):
                pick = rng2.choice(np.unique(pu), len(np.unique(pu)), replace=True)
                m = np.isin(pu, pick)
                if len(np.unique(yy[m])) < 2:
                    continue
                diffs.append(roc_auc_score(yy[m], sa[m]) - roc_auc_score(yy[m], sb[m]))
            out[f"{a}-{bname}"] = {"point": out[a]["auroc"] - out[bname]["auroc"],
                                   "lo": float(np.quantile(diffs, 0.025)),
                                   "hi": float(np.quantile(diffs, 0.975))}
    dst = ROOT / "data" / "external" / (path.stem + "_gauntlet.json")
    json.dump(out, open(dst, "w"), indent=1)
    pu = np.concatenate([p["test"]["unit"] for p in state])
    py = np.concatenate([p["test"]["y"] for p in state])
    sc = {"f": np.concatenate([p["test"]["f"] for p in state])}
    for key in ("x", "res", "zs", "pca", "rnd", "mr", "self", "if", "ae", "ae0", "selfN", "cx", "cr"):
        sc[key] = np.concatenate([p["sc_" + key] for p in state])
    np.savez_compressed(ROOT / "data" / "external" / (path.stem + "_scores.npz"), y=py, unit=pu, **sc)
    print({k: (round(v["auroc"], 4) if isinstance(v, dict) and v.get("auroc") is not None else v)
           for k, v in out.items() if isinstance(v, dict) and "auroc" in v})
    print("saved", dst)


if __name__ == "__main__":
    main()
