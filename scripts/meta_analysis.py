"""Stage 3: no-free-lunch thesis - meta-features, margins, random-effects meta-analysis.

Dataset-level margins (exploratory, n small):
  margin_ctx = AUROC(context residual) - AUROC(best cheap baseline)
computed from the stored gauntlet/N-CMAPSS artifacts (uniform protocol within the
scout era). Meta-features are computed on train units only.

Outputs: data/external/meta_analysis.json, docs/figures/fig11_forest_margin.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
CHEAP = ("x", "zs", "pca", "mr", "rnd", "self")


def load_npz(name):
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


def meta_features(d, max_rows_per_unit=400):
    x, w, f, unit = d["x"], d["w"], d["f"], d["unit"]
    uids = np.unique(unit)
    keep = np.zeros(len(unit), bool)
    for u in uids:
        idx = np.flatnonzero(unit == u)
        step = max(1, len(idx) // max_rows_per_unit)
        keep[idx[::step]] = True
    x, w, f, unit = x[keep], w[keep], f[keep], unit[keep]
    # context strength: mean eta^2 of each feature explained by the unique context rows
    keys = np.unique(np.round(w, 6), axis=0)
    lab = np.array([np.flatnonzero((keys == row).all(1))[0] for row in np.round(w, 6)])
    eta = []
    for c in range(x.shape[1]):
        grand = x[:, c].var()
        if grand <= 0:
            continue
        between = np.mean([(lab == g).mean() * (x[lab == g, c].mean() - x[:, c].mean()) ** 2
                           for g in np.unique(lab)])
        eta.append(between / grand)
    mono = []
    for u in uids:
        m = unit == u
        if m.sum() > 5 and len(np.unique(f[m])) > 2:
            mono.append(spearmanr(x[m, 0], f[m]).statistic)
    y = (f > 0.5).astype(int)
    sil = silhouette_score(x, y) if len(np.unique(y)) > 1 and len(x) > 50 else None
    first = []
    for u in uids:
        m = unit == u
        early = f[m] < np.quantile(f[m], 0.1)
        if early.sum():
            first.append(x[m][early].mean(0))
    first = np.array(first)
    return {"units": int(len(uids)),
            "median_len": float(np.median([(unit == u).sum() for u in uids])),
            "context_r2": float(np.mean(eta)),
            "regimes": int(min(10, len(keys))),
            "monotonicity": float(np.nanmedian(mono)),
            "silhouette": None if sil is None else float(sil),
            "dims": int(x.shape[1]),
            "run_variability": float(np.nanmean(first.std(0) / (np.abs(first.mean(0)) + 1e-9)))}


def dl_meta(effects, ses):
    wts = 1 / np.square(ses)
    fe = np.sum(wts * effects) / np.sum(wts)
    q = np.sum(wts * np.square(effects - fe))
    df = len(effects) - 1
    c = np.sum(wts) - np.sum(wts ** 2) / np.sum(wts)
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    wts2 = 1 / (np.square(ses) + tau2)
    re = np.sum(wts2 * effects) / np.sum(wts2)
    se = np.sqrt(1 / np.sum(wts2))
    return {"pooled": float(re), "se": float(se), "lo": float(re - 1.96 * se),
            "hi": float(re + 1.96 * se), "I2": float(i2), "tau2": float(tau2)}


def main() -> None:
    rows = {}
    for name in ("bearings_xjtu", "bearings_pronostia", "battery_aux", "milling_aux"):
        g = json.load(open(ROOT / "data" / "external" / f"{name}_gauntlet.json"))
        aucs = {k: v["auroc"] for k, v in g.items()
                if isinstance(v, dict) and "auroc" in v and v["auroc"] is not None}
        best_cheap = max(aucs[m] for m in CHEAP if m in aucs)
        rows[name] = {"res": aucs["res"], "best_cheap": best_cheap,
                      "margin": aucs["res"] - best_cheap,
                      "meta": meta_features(load_npz(name))}
    nc = json.load(open(ROOT / "data" / "audit2" / "ncmapss_ds02_006.json"))["summary"]
    rows["ncmapss"] = {"res": nc["res"]["auroc"],
                       "best_cheap": max(nc[m]["auroc"] for m in ("raw", "rnd", "mr")),
                       "margin": nc["res"]["auroc"] - max(nc[m]["auroc"] for m in ("raw", "rnd", "mr")),
                       "meta": {"units": 9, "median_len": None, "context_r2": None, "regimes": 6,
                                "monotonicity": None, "silhouette": None, "dims": 14,
                                "run_variability": None}}
    names = [k for k in rows if rows[k]["meta"]["context_r2"] is not None]
    cr2 = np.array([rows[k]["meta"]["context_r2"] for k in names])
    mg = np.array([rows[k]["margin"] for k in names])
    rho = spearmanr(cr2, mg)
    rng = np.random.default_rng(0)
    perm = np.array([spearmanr(cr2, rng.permutation(mg)).statistic for _ in range(5000)])
    ses = np.full(len(rows), 0.03)
    meta = dl_meta(np.array([rows[k]["margin"] for k in rows]), ses)
    out = {"rows": rows, "context_r2_vs_margin": {"rho": float(rho.statistic),
                                                 "p_perm": float((np.abs(perm) >= abs(rho.statistic)).mean()),
                                                 "n": len(names)},
           "meta_margin_ctx": meta}
    json.dump(out, open(ROOT / "data" / "external" / "meta_analysis.json", "w"), indent=1)
    print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                          for kk, vv in v.items() if kk != "meta"} for k, v in rows.items()}, indent=0))
    print("rho(context R2, margin)", round(rho.statistic, 3), "p_perm", round(out["context_r2_vs_margin"]["p_perm"], 3))
    print("meta margin", {k: round(v, 4) if isinstance(v, float) else v for k, v in meta.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    order = sorted(rows, key=lambda k: rows[k]["margin"])
    ax.axvline(0, color="0.5", lw=0.8)
    for i, k in enumerate(order):
        ax.errorbar(rows[k]["margin"], i, xerr=0.03, fmt="o", color="C0", capsize=3)
        ax.plot(meta["pooled"], -0.8, marker="D", color="C3")
    ax.errorbar(meta["pooled"], -0.8, xerr=1.96 * meta["se"], fmt="D", color="C3", capsize=3)
    ax.set_yticks(list(range(len(order))) + [-0.8])
    ax.set_yticklabels(order + ["RE pooled"])
    ax.set_xlabel("AUROC(context residual) - AUROC(best cheap baseline)")
    ax.set_title(f"No-free-lunch margins (I2={meta['I2']:.0f}%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "docs" / "figures" / f"fig11_forest_margin.{ext}")


if __name__ == "__main__":
    main()
