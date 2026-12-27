"""V8 Stage-1 bias fixes (docs/V8_PREREG.md) from stored artifacts.

1a val-selected vs oracle-on-test best cheap baseline (per fold, reconstructed
   from the deterministic fold dealing in scripts/gauntlet.py)
1b meta-analysis redo incl. C-MAPSS margins (with/without, leave-one-out,
   prediction interval)
1c per-unit AUROC, rank-within-unit pooled AUROC, per-unit Spearman
1d deployable self-baseline (selfN) vs unit-centered raw/random controls
1e label sensitivity (last 10/20/30/40% vs the main 50%)
1f context applicability per dataset
1g minimal detectable effect (2.8 x SE) per pair
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
METHODS = ("x", "res", "zs", "pca", "rnd", "mr", "self", "if", "ae", "ae0", "cx", "cr", "selfN")
CHEAP = ("x", "pca", "rnd", "mr", "self")
N_FOLDS = 5


def fold_map(units, unit_ctx=None, stratify=False):
    uids = sorted(units)
    if stratify and unit_ctx is not None:
        order = sorted(uids, key=lambda u: (unit_ctx[u], u))
        fold_of = {u: i % N_FOLDS for i, u in enumerate(order)}
    else:
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(uids))
        chunk = int(np.ceil(len(uids) / N_FOLDS))
        fold_of = {}
        for f in range(N_FOLDS):
            for i in perm[f * chunk:(f + 1) * chunk]:
                fold_of[uids[i]] = f
    return fold_of


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None


def margins(g, z, stratify=False, unit_ctx=None):
    unit, y = z["unit"], z["y"]
    fm = fold_map(unit, unit_ctx, stratify)
    fold = np.array([fm[u] for u in unit])
    cheap = [m for m in CHEAP if m in z and g.get(m, {}).get("auroc") is not None]
    vm, om, picks = [], [], []
    for f in range(N_FOLDS):
        m = fold == f
        if len(np.unique(y[m])) < 2:
            continue
        ta = {c: auc(y[m], z[c][m]) for c in cheap}
        ta = {c: v for c, v in ta.items() if v is not None}
        va = {}
        for c in cheap:
            vals = [v for v in g[c]["val_auc"] if v is not None]
            va[c] = float(np.mean(vals)) if vals else -1
        sel = max(ta, key=lambda c: va[c])
        picks.append(sel)
        vm.append(auc(y[m], z["res"][m]) - ta[sel])
        om.append(auc(y[m], z["res"][m]) - ta[max(ta, key=ta.get)])
    return {"val_selected": picks,
            "n_folds_scored": len(vm),
            "margin_val_selected": float(np.mean(vm)) if vm else None,
            "margin_oracle_test": float(np.mean(om)) if om else None,
            "diff_oracle_minus_val": float(np.mean(om) - np.mean(vm)) if vm else None}


def per_unit(z):
    unit, y = z["unit"], z["y"]
    out = {}
    for m in METHODS:
        if m not in z:
            continue
        s = z[m]
        per, spr = [], []
        for u in np.unique(unit):
            k = unit == u
            if len(np.unique(y[k])) > 1:
                per.append(auc(y[k], s[k]))
                rr = spearmanr(s[k], z["f"][k]).correlation
                if np.isfinite(rr):
                    spr.append(float(rr))
        ranks = np.zeros_like(s)
        for u in np.unique(unit):
            k = unit == u
            ranks[k] = np.argsort(np.argsort(s[k])) / max(k.sum() - 1, 1)
        out[m] = {"per_unit_auroc": float(np.mean(per)) if per else None,
                  "n_units_evaluable": len(per),
                  "rank_within_unit_auroc": auc(y, ranks),
                  "mean_spearman": float(np.mean(spr)) if spr else None}
    return out


def label_sensitivity(z):
    out = {}
    base = ("x", "res", "rnd", "mr", "self")
    for pct in (10, 20, 30, 40, 50):
        yy = (z["f"] > 1 - pct / 100).astype(int)
        row = {}
        for m in base:
            if m in z:
                row[m] = auc(yy, z[m])
        vals = {m: v for m, v in row.items() if v is not None}
        row["winner"] = max(vals, key=vals.get) if vals else None
        out[f"last{pct}pct"] = row
    return out


def applicability(d):
    uids = np.unique(d["unit"])
    w = d["w"] if "w" in d else d["cond"][:, None]
    wu = {u: float(np.round(np.median(w[d["unit"] == u]), 6)) for u in uids}
    regimes = sorted(set(wu.values()))
    cooc = {r: sum(1 for u in uids if wu[u] == r) for r in regimes}
    unseen = [r for r in regimes if cooc[r] < 2]
    return {"context_per_unit": {str(u): wu[u] for u in uids},
            "n_regimes": len(regimes),
            "regimes_with_fewer_than_2_units": unseen,
            "context_methods": "not applicable (constant context)" if len(regimes) == 1 else
                               ("applicable but regime may be missing from train folds" if unseen else "applicable")}


def mde_table(g):
    out = {}
    for pair, v in g.items():
        if isinstance(v, dict) and "lo" in v:
            se = (v["hi"] - v["lo"]) / (2 * 1.96)
            out[pair] = {"se": se, "mde80": 2.8 * se, "underpowered": 2.8 * se > 0.1}
    return out


def dersimonian_laird(effects, ses):
    y = np.asarray(effects, float)
    s = np.asarray(ses, float)
    w = 1 / s**2
    mu = (w * y).sum() / w.sum()
    q = (w * (y - mu) ** 2).sum()
    k = len(y)
    c = w.sum() - (w**2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (s**2 + tau2)
    mu = (ws * y).sum() / ws.sum()
    se = math.sqrt(1 / ws.sum())
    i2 = max(0.0, (q - (k - 1)) / q) * 100 if q > 0 else 0.0
    return {"pooled": mu, "se": se, "ci": [mu - 1.96 * se, mu + 1.96 * se],
            "pred_interval": [mu - 1.96 * math.sqrt(tau2 + se**2), mu + 1.96 * math.sqrt(tau2 + se**2)],
            "tau2": tau2, "I2": i2, "Q": q, "k": k}


def meta(rows):
    names = list(rows)
    out = {}
    for label, sel in (("all", names),
                       ("no_cmapss", [n for n in names if not n.startswith("CMAPSS")]),
                       ("cmapss_only", [n for n in names if n.startswith("CMAPSS")])):
        if len(sel) >= 2:
            out[label] = dersimonian_laird([rows[n][0] for n in sel], [rows[n][1] for n in sel])
    loo = {}
    for drop in names:
        sel = [n for n in names if n != drop]
        loo[f"drop_{drop}"] = dersimonian_laird([rows[n][0] for n in sel], [rows[n][1] for n in sel])
    out["leave_one_out"] = loo
    return out


NON_CMAPSS_ROWS = {
    # residual - best cheap on N-CMAPSS (random encoder 0.9580); SE from the
    # stored res-rnd CI [-0.0250, -0.0108] in the corrected run.
    "N_CMAPSS": (-0.0169, (0.0250 - 0.0108) / (2 * 1.96)),
}

CMAPSS = {
    # margin = physics 1b_regmean AUROC - best cheap baseline (random encoder);
    # CI from physics_pooled.json 1b_regmean vs_rndenc (paired engine bootstrap).
    "CMAPSS_FD002": (0.1643, (0.2098 - 0.1190) / (2 * 1.96)),
    "CMAPSS_FD004": (0.1281, (0.1549 - 0.1053) / (2 * 1.96)),
}


def main():
    out = {"datasets": {}, "meta": {}, "mde": {}}
    names = [p.stem.replace("_gauntlet", "") for p in EXT.glob("*_gauntlet.json")]
    rows = dict(CMAPSS)
    rows.update(NON_CMAPSS_ROWS)
    for name in sorted(names):
        g = json.load(open(EXT / f"{name}_gauntlet.json"))
        z = np.load(EXT / f"{name}_scores.npz", allow_pickle=True)
        npz = EXT / f"{name}.npz"
        unit_ctx = None
        if npz.exists():
            d = dict(np.load(npz, allow_pickle=True))
            ww = d["w"] if "w" in d else d["cond"][:, None]
            unit_ctx = {u: float(np.round(np.median(ww[d["unit"] == u]), 6)) for u in np.unique(d["unit"])}
        has_f = "f" in z
        r = {"margins": margins(g, z, stratify=name == "bearings_pronostia_full", unit_ctx=unit_ctx),
             "per_unit": per_unit(z) if has_f else None,
             "labels": label_sensitivity(z) if has_f else None,
             "mde": mde_table(g)}
        if npz.exists():
            r["applicability"] = applicability(d)
        # meta row: residual vs best cheap (pooled, oracle) + SE from the pair CI
        cheap = [m for m in CHEAP if m in z and g.get(m, {}).get("auroc") is not None]
        best = max(cheap, key=lambda m: g[m]["auroc"])
        margin = g["res"]["auroc"] - g[best]["auroc"]
        pair = g.get(f"res-{best}") or g.get(f"{best}-res")
        se = (pair["hi"] - pair["lo"]) / (2 * 1.96) if pair else None
        r["meta_row"] = {"best_cheap": best, "margin": margin, "se": se}
        if se:
            rows[name] = (margin, se)
        out["datasets"][name] = r
        print(f"{name}: best cheap {best} margin {margin:+.4f} +/- {1.96 * se if se else 0:.4f}; "
              f"val-sel {r['margins']['val_selected']} margin_val {r['margins']['margin_val_selected']} "
              f"oracle {r['margins']['margin_oracle_test']}")
    out["meta"] = meta(rows)
    out["meta_rows"] = rows
    for k, v in out["meta"].items():
        if k != "leave_one_out":
            print(k, f"pooled {v['pooled']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                     f"PI [{v['pred_interval'][0]:+.4f},{v['pred_interval'][1]:+.4f}] I2 {v['I2']:.1f} k={v['k']}")
    json.dump(out, open(EXT / "v8_bias_fixes.json", "w"), indent=1, default=float)
    print("saved", EXT / "v8_bias_fixes.json")


if __name__ == "__main__":
    main()
