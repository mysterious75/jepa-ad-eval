"""Independent re-verification of headline numbers (numpy/sklearn only).

No project computation code is imported: only raw/derived data files and split
JSONs are loaded. AUROCs, paired unit bootstraps, and DerSimonian-Laird
random-effects meta-analysis are reimplemented here from first principles.

Usage: python scripts/release_independent_check.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
B = 2000
TOL = 0.005


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def paired_unit_bootstrap(a: np.ndarray, b: np.ndarray, units: np.ndarray,
                          y: np.ndarray, seed: int = 0) -> dict:
    """Resample units with replacement, recompute AUROC difference on the pooled
    resampled windows (same resampled units for both methods), B=2000."""
    rng = np.random.default_rng(seed)
    u = np.unique(units)
    diffs = []
    for _ in range(B):
        pick = rng.choice(u, len(u), replace=True)
        m = np.isin(units, pick)
        yy = y[m]
        if len(np.unique(yy)) < 2:
            continue
        diffs.append(auc(yy, a[m]) - auc(yy, b[m]))
    d = np.asarray(diffs)
    return {"mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "frac_positive": float((d > 0).mean()), "n_valid": int(len(d))}


def dl_meta(rows: dict[str, list[float]]) -> dict:
    """DerSimonian-Laird random-effects pooled estimate, CI and I^2."""
    y = np.array([v[0] for v in rows.values()], float)
    se_i = np.array([v[1] for v in rows.values()], float)
    v = se_i ** 2
    k = len(y)
    w = 1.0 / v
    mu_fe = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu_fe) ** 2).sum())
    C = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (Q - (k - 1)) / C)
    wr = 1.0 / (v + tau2)
    pooled = float((wr * y).sum() / wr.sum())
    se = float(np.sqrt(1.0 / wr.sum()))
    return {"pooled": pooled, "se": se,
            "ci": [pooled - 1.96 * se, pooled + 1.96 * se],
            "tau2": tau2, "I2": max(0.0, (Q - (k - 1)) / Q * 100) if Q > 0 else 0.0,
            "Q": Q, "k": k}


def check_external_gauntlets() -> dict:
    out = {}
    for jf in sorted((ROOT / "data" / "external").glob("*_gauntlet.json")):
        sf = jf.with_name(jf.name.replace("_gauntlet.json", "_scores.npz"))
        if not sf.exists():
            continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        sc = np.load(sf)
        y = sc["y"]
        diffs = {}
        for k in ("x", "res", "zs", "pca", "rnd", "mr", "self", "if", "selfN"):
            if k not in sc.files or k not in d or not isinstance(d[k], dict):
                continue
            if d[k].get("auroc") is None:
                continue
            a = auc(y, sc[k])
            diffs[k] = round(a - float(d[k]["auroc"]), 6)
        out[jf.name] = diffs
    return out


def check_external_bootstraps() -> dict:
    cases = [
        ("bearings_xjtu", "self-x", "self", "x"),
        ("battery_aux", "rnd-zs", "rnd", "zs"),
        ("milling_aux", "res-self", "res", "self"),
    ]
    out = {}
    for name, key, a_k, b_k in cases:
        sc = np.load(ROOT / "data" / "external" / f"{name}_scores.npz")
        d = json.loads((ROOT / "data" / "external" / f"{name}_gauntlet.json").read_text())
        boot = paired_unit_bootstrap(sc[a_k], sc[b_k], sc["unit"], sc["y"])
        stored = d[key]
        ci = boot["ci95"]
        stored_ci = [stored["lo"], stored["hi"]]
        out[f"{name}:{a_k}-{b_k}"] = {
            "indep": boot, "stored_point": stored["point"],
            "full_sample_diff": round(auc(sc["y"], sc[a_k]) - auc(sc["y"], sc[b_k]), 5),
            "stored_ci": stored_ci,
            "ci_max_abs_diff": round(max(abs(ci[0] - stored_ci[0]), abs(ci[1] - stored_ci[1])), 6),
        }
    return out


def check_cmapss_fd002_fold0() -> dict:
    ph = json.loads((ROOT / "data" / "processed_fd002_rep0" / "physics" / "physics_fold0.json").read_text())
    rp = json.loads((ROOT / "data" / "processed_fd002_rep0" / "replication" / "replication_fold0.json").read_text())
    p, r = ph["test_val_scores"]["1b_regmean"], rp["test_val_scores"]
    y = np.array(p["test_y"])
    eng = np.array(p["test_engine"])
    res_s, rnd_s, raw_s = np.array(p["test"]), np.array(r["rndenc"]["test"]), np.array(r["raw_fut"]["test"])
    return {"residual": round(auc(y, res_s), 5), "stored_residual": round(float(ph["test"]["1b_regmean"]), 5),
            "random": round(auc(y, rnd_s), 5), "raw": round(auc(y, raw_s), 5),
            "res_vs_rnd": paired_unit_bootstrap(res_s, rnd_s, eng, y),
            "res_vs_raw": paired_unit_bootstrap(res_s, raw_s, eng, y),
            "units": int(len(np.unique(eng))), "windows": int(len(y))}


def check_meta() -> dict:
    b = json.loads((ROOT / "data" / "external" / "v8_bias_fixes.json").read_text())
    rows = b["meta_rows"]
    out = {}
    for label, filt in (("all", lambda k: True),
                        ("no_cmapss", lambda k: not k.startswith("CMAPSS")),
                        ("cmapss_only", lambda k: k.startswith("CMAPSS"))):
        sub = {k: v for k, v in rows.items() if filt(k)}
        ind = dl_meta(sub)
        stored = b["meta"][label]
        out[label] = {"indep": ind, "stored_pooled": stored["pooled"],
                      "stored_ci": stored["ci"], "stored_I2": stored["I2"],
                      "pooled_delta": round(ind["pooled"] - stored["pooled"], 6)}
    return out


def check_leakage() -> dict:
    ba = json.loads((ROOT / "data" / "external" / "bank_audit.json").read_text())
    folds = [(ds, f["fold"], f["disjoint"], f["bank_units_subset_train"])
             for ds, v in ba["datasets"].items() for f in v["folds"]]
    out = {"external_folds": len(folds),
           "all_disjoint": all(x[2] and x[3] for x in folds)}
    cm = []
    for f in range(5):
        sp = json.loads((ROOT / "data" / f"processed_fd002_rep{f}" /
                         f"fixed_split_fd002_rep{f}.json").read_text())
        for key in ("train", "val", "test"):
            if key in sp and isinstance(sp[key], (list, tuple)):
                cm.append((f, key, sorted(int(e) for e in sp[key])))
    if cm:
        sets = {}
        for f, key, eng in cm:
            sets[(f, key)] = set(eng)
        out["cmapss_folds"] = 5
        out["cmapss_all_disjoint"] = all(
            not (sets[(f, a)] & sets[(f, b)])
            for f in range(5) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
            if (f, a) in sets and (f, b) in sets)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    res = {
        "external_gauntlet_auroc_max_abs_diff": check_external_gauntlets(),
        "external_unit_bootstraps": check_external_bootstraps(),
        "cmapss_fd002_fold0": check_cmapss_fd002_fold0(),
        "meta_dl": check_meta(),
        "leakage": check_leakage(),
    }
    worst = max((abs(v) for d in res["external_gauntlet_auroc_max_abs_diff"].values()
                 for v in d.values()), default=0.0)
    meta_worst = max(abs(v["pooled_delta"]) for v in res["meta_dl"].values())
    boot_worst = max(v["ci_max_abs_diff"] for v in res["external_unit_bootstraps"].values())
    summary = {"worst_auroc_diff": worst, "worst_meta_delta": meta_worst,
               "worst_bootstrap_ci_diff": boot_worst,
               "leakage_pass": res["leakage"]["all_disjoint"] and
               res["leakage"].get("cmapss_all_disjoint", True)}
    res["summary"] = summary
    text = json.dumps(res, indent=1)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print(json.dumps(summary, indent=1))
    assert worst < 1e-5 and meta_worst < 1e-4 and boot_worst < 1e-4 and summary["leakage_pass"]


if __name__ == "__main__":
    main()
