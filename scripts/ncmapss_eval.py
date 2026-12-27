"""N-CMAPSS DS02-006 evaluation: context-conditioned residual vs matched baselines.

Protocol (declared before the data is read):
- data: N-CMAPSS DS02-006 h5 (community mirror of the NASA release): W = operating
  settings (alt, Mach, TRA), Xs = 14 sensors, Y = RUL per row, unit ids.
- NaNs in Xs are interpolated within a unit; the count is logged.
- folds: 3 folds; fold f test = sorted units [3f:3f+3], val = the first remaining
  unit, train = the rest. Windows are engine-disjoint (context 80, future 20, stride 2).
- label thresholds per fold, from TRAIN units only: healthy_rul = min(125, 0.5*max
  train RUL), anomaly_rul = min(60, 0.25*max train RUL).
- normalization: KMeans(6) on train settings; per-regime sensor mean/std from train.
- methods (same inputs, per-fold val-only grid bank {100,250,500,1000,2000,all} x
  k {1,3,5,10,20}):
    raw      kNN on window-mean normalized windows
    residual kNN on window-mean (normalized x - healthy-train regime mean)
    random   random-init JEPA encoder (seed 0), mean-pooled, kNN
    minirocket MiniRocket (aeon) features, kNN
- primary metric: pooled strict AUROC over all folds' test windows; engine-level
  paired bootstrap (B=2000) over the 9 test units for the differences.
- context probe (only on this dataset, after the main result): with the frozen
  clean (bank, k), 1% settings noise, Mach dropped (set to its train mean), and a
  held-out regime (bank without the query's regime) for the residual detector.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.evaluation.eval_ad import embeddings
from src.models.jepa_1d import build_model

H5 = ROOT / "data" / "raw" / "ncmapss" / "N-CMAPSS_DS02-006.h5"
CTX, FUT, STRIDE = 80, 20, 200
BANK_GRID = [100, 250, 500, 1000, 2000, 10**9]
K_GRID = [1, 3, 5, 10, 20]
N_FOLDS = 3


def load_units():
    import h5py

    with h5py.File(H5, "r") as h:
        W = np.concatenate([h["W_dev"][:], h["W_test"][:]])[:, :3].astype(np.float64)
        Xs = np.concatenate([h["X_s_dev"][:], h["X_s_test"][:]]).astype(np.float64)
        Y = np.concatenate([h["Y_dev"][:], h["Y_test"][:]]).astype(np.float64).ravel()
        A = np.concatenate([h["A_dev"][:], h["A_test"][:]])
        unit = A[:, 0].astype(int).ravel()
        cycle = A[:, 1].astype(int).ravel()
    nan_count = int(np.isnan(Xs).sum())
    units = {}
    for u in np.unique(unit):
        idx = np.flatnonzero(unit == u)
        idx = idx[np.argsort(cycle[idx])]
        x = Xs[idx]
        for c in range(x.shape[1]):
            col = x[:, c]
            if np.isnan(col).any():
                good = ~np.isnan(col)
                col[:] = np.interp(np.arange(len(col)), np.flatnonzero(good), col[good]) if good.any() else 0.0
                x[:, c] = col
        units[int(u)] = {"x": x, "w": W[idx], "rul": Y[idx]}
    return units, nan_count


def windows(unit_data, unit_id, stride=STRIDE):
    x, w, rul = unit_data["x"], unit_data["w"], unit_data["rul"]
    out = []
    for t in range(CTX, len(x) - FUT + 1, stride):
        end = t + FUT - 1
        out.append({"ctx": x[t - CTX:t], "w": w[end], "rul": rul[end], "engine": unit_id})
    return out


def knn_scores(bank, query, k):
    nn = NearestNeighbors(n_neighbors=min(k, len(bank))).fit(bank)
    d, _ = nn.kneighbors(query)
    return d.mean(1)


def grid_select(bank_pool, val_q, val_y):
    best = (-1.0, None)
    for b in BANK_GRID:
        bb = bank_pool[: min(b, len(bank_pool))]
        if len(bb) < 5:
            continue
        for k in K_GRID:
            a = roc_auc_score(val_y, knn_scores(bb, val_q, k))
            if a > best[0]:
                best = (a, (min(b, len(bank_pool)), k))
    return best[1]


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    units, nan_count = load_units()
    uids = sorted(units)
    print(f"units={len(uids)} nan_filled={nan_count}",
          {u: len(units[u]['x']) for u in uids})

    torch.manual_seed(0)
    rnd = build_model(cfg["model"], in_features=units[uids[0]]["x"].shape[1],
                      ema_momentum=cfg["train"]["ema_momentum"])
    rnd.eval()

    from aeon.transformations.collection.convolution_based import MiniRocket
    mr = MiniRocket(random_state=0)

    folds = []
    for f in range(N_FOLDS):
        test_u = uids[3 * f:3 * f + 3]
        rest = [u for u in uids if u not in test_u]
        folds.append((rest[1:], [rest[0]], test_u))

    state = []
    for fold, (train_u, val_u, test_u) in enumerate(folds):
        win_tr = [w for u in train_u for w in windows(units[u], u)]
        win_va = [w for u in val_u for w in windows(units[u], u)]
        win_te = [w for u in test_u for w in windows(units[u], u)]
        max_rul_tr = max(w["rul"] for w in win_tr)
        healthy_rul = min(125.0, 0.5 * max_rul_tr)
        anomaly_rul = min(60.0, 0.25 * max_rul_tr)
        w_tr = np.stack([w["w"] for w in win_tr])
        km = KMeans(6, n_init=3, random_state=0).fit(w_tr)
        reg_tr = km.predict(w_tr)
        x_tr = np.stack([w["ctx"] for w in win_tr]).mean(1)
        rul_tr = np.array([w["rul"] for w in win_tr])
        healthy = rul_tr > healthy_rul
        reg_mean = np.stack([x_tr[healthy & (reg_tr == r)].mean(0) if (healthy & (reg_tr == r)).any()
                             else x_tr[healthy].mean(0) for r in range(6)])
        mu, sd = x_tr[healthy].mean(0), x_tr[healthy].std(0) + 1e-8
        w_mu, w_sd = w_tr.mean(0), w_tr.std(0) + 1e-8

        pack = {"fold": fold, "km": km, "mu": mu, "sd": sd, "reg_mean": reg_mean,
                "w_mu": w_mu, "w_sd": w_sd, "healthy_rul": healthy_rul,
                "anomaly_rul": anomaly_rul}
        xn_tr = (x_tr - mu) / sd
        pack["train"] = {"x": xn_tr, "raw": xn_tr, "res": xn_tr - reg_mean[reg_tr],
                         "reg": reg_tr, "healthy": healthy,
                         "y": (rul_tr < anomaly_rul).astype(int)}
        ctx_tr = np.stack([w["ctx"] for w in win_tr])
        with torch.no_grad():
            pack["train"]["rnd"] = embeddings(
                rnd, torch.as_tensor(ctx_tr, dtype=torch.float32), "ema").mean(1).numpy()
        pack["train"]["mr"] = mr.fit_transform(ctx_tr.transpose(0, 2, 1)).astype(np.float64)
        for name in ("val", "test"):
            win = win_va if name == "val" else win_te
            x = np.stack([w["ctx"] for w in win]).mean(1)
            ctx = np.stack([w["ctx"] for w in win])
            ww = np.stack([w["w"] for w in win])
            rg = km.predict(ww)
            xn = (x - mu) / sd
            pack[name] = {"x": xn, "raw": xn, "res": xn - reg_mean[rg], "w": ww, "reg": rg,
                          "y": (np.array([w["rul"] for w in win]) < anomaly_rul).astype(int),
                          "engine": np.array([w["engine"] for w in win]),
                          "healthy": np.array([w["rul"] for w in win]) > healthy_rul,
                          "ctx": ctx}
            with torch.no_grad():
                pack[name]["rnd"] = embeddings(
                    rnd, torch.as_tensor(ctx, dtype=torch.float32), "ema").mean(1).numpy()
            pack[name]["mr"] = mr.fit_transform(ctx.transpose(0, 2, 1)).astype(np.float64)
            del pack[name]["ctx"]
        bank_src = os.environ.get("BANK_SRC", "train")
        src = pack[bank_src]
        for key in ("raw", "res", "rnd", "mr"):
            pack["val"]["bank_" + key] = src[key][src["healthy"]]
        state.append(pack)

    out = {}
    for key, bank_key in (("raw", "bank_raw"), ("res", "bank_res"),
                          ("rnd", "bank_rnd"), ("mr", "bank_mr")):
        scores, ys, engs, cfgs = [], [], [], []
        for p in state:
            b, k = grid_select(p["val"][bank_key], p["val"][key], p["val"]["y"])
            cfgs.append({"fold": p["fold"], "bank": b, "k": k})
            s = knn_scores(p["val"][bank_key][:b], p["test"][key], k)
            scores.append(s)
            ys.append(p["test"]["y"])
            engs.append(p["test"]["engine"])
            p[f"cfg_{key}"] = (b, k)
        scores, ys, engs = map(np.concatenate, (scores, ys, engs))
        out[key] = {"auroc": float(roc_auc_score(ys, scores)), "scores": scores,
                    "y": ys, "engine": engs, "cfg": cfgs}

    rng = np.random.default_rng(0)
    engs = np.unique(out["res"]["engine"])
    idx_by = {e: np.flatnonzero(out["res"]["engine"] == e) for e in engs}
    diffs = {"res_minus_raw": [], "res_minus_rnd": []}
    for _ in range(2000):
        draw = rng.choice(engs, size=len(engs), replace=True)
        idx = np.concatenate([idx_by[e] for e in draw])
        if len(np.unique(out["res"]["y"][idx])) < 2:
            continue
        a = {m: roc_auc_score(out[m]["y"][idx], out[m]["scores"][idx])
             for m in ("res", "raw", "rnd")}
        diffs["res_minus_raw"].append(a["res"] - a["raw"])
        diffs["res_minus_rnd"].append(a["res"] - a["rnd"])

    summary = {m: {"auroc": v["auroc"], "cfg": v["cfg"]} for m, v in out.items()}
    for name, d in diffs.items():
        d = np.asarray(d)
        summary[name] = {"point": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
                         "hi": float(np.percentile(d, 97.5))}

    probe = {}
    for tag in ("clean", "noise1pct", "drop_mach", "holdout_regime"):
        scores, ys = [], []
        for p in state:
            b, k = p["cfg_res"]
            ww = p["test"]["w"].copy()
            if tag == "noise1pct":
                ww += 0.01 * p["w_sd"] * rng.standard_normal(ww.shape)
            if tag == "drop_mach":
                ww[:, 1] = p["w_mu"][1]
            rg = p["km"].predict(ww)
            res = p["test"]["x"] - p["reg_mean"][rg]
            src_name = os.environ.get("BANK_SRC", "train")
            bank = p[src_name]["res"][p[src_name]["healthy"]][:b]
            if tag == "holdout_regime":
                keep = np.ones(len(bank), bool)
                bank_reg = p[src_name]["reg"][p[src_name]["healthy"]][:b]
                dom = np.bincount(p["test"]["reg"]).argmax()
                keep = bank_reg != dom
                sel = rg == dom
                if len(bank[keep]) >= 5 and sel.any():
                    scores.append(knn_scores(bank[keep], res[sel], k))
                    ys.append(p["test"]["y"][sel])
                continue
            scores.append(knn_scores(bank, res, k))
            ys.append(p["test"]["y"])
        if scores:
            s, yv = np.concatenate(scores), np.concatenate(ys)
            probe[tag] = float(roc_auc_score(yv, s)) if len(np.unique(yv)) > 1 else None

    dst = ROOT / "data" / "audit2" / "ncmapss_ds02_006.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    res_out = {"summary": summary, "probe": probe, "units": len(uids),
               "nan_filled": nan_count, "folds": N_FOLDS,
               "healthy_rul_per_fold": [p["healthy_rul"] for p in state]}
    dst.write_text(json.dumps(res_out, indent=1))
    print(json.dumps({"summary": {k: v for k, v in summary.items()}, "probe": probe}, indent=1))


if __name__ == "__main__":
    main()
