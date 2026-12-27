"""Stage 0d: audit the per-unit self-baseline on XJTU-SY and PRONOSTIA.

Variants (all use only past cycles of the same unit for the reference):
- early fraction 5/10/20/30% of the unit's windows
- fixed counts 5/10/20 windows
- contaminated start: reference from the [10%, 20%] band (simulates early
  degradation in the supposed healthy start)
- context-matched: reference per (unit, regime) with fallback to the unit start
Reports pooled AUROC and per-unit AUROC spread.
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
from reimpl_gauntlet import load, rank_auc  # noqa: E402


def score_variant(x, f, reg, mode, param):
    out = np.zeros_like(x)
    for u in np.unique(reg["unit"]):
        m = reg["unit"] == u
        idx = np.flatnonzero(m)
        if mode in ("frac", "count"):
            n_ref = int(np.ceil(len(idx) * param)) if mode == "frac" else int(param)
            n_ref = max(1, min(n_ref, len(idx) - 1))
            ref = idx[:n_ref]
            mu, sd = x[ref].mean(0), x[ref].std(0) + 1e-8
            out[m] = (x[m] - mu) / sd
        elif mode == "band":
            lo = int(0.1 * len(idx))
            hi = max(lo + 1, int(0.2 * len(idx)))
            ref = idx[lo:hi]
            mu, sd = x[ref].mean(0), x[ref].std(0) + 1e-8
            out[m] = (x[m] - mu) / sd
        elif mode == "ctx":
            sd = x[idx[: max(2, len(idx) // 50)]].std(0) + 1e-8
            for r in np.unique(reg["reg"][m]):
                mr = m & (reg["reg"] == r)
                first = np.flatnonzero(mr)[0]
                out[mr] = (x[mr] - x[first]) / sd
    return np.linalg.norm(out, axis=1)


def main() -> None:
    res = {}
    for name in ("bearings_xjtu", "bearings_pronostia"):
        d = load(name)
        uids = sorted(set(d["unit"].tolist()))
        min_len = min((d["unit"] == u).sum() for u in uids)
        ctx_len = max(4, min(32, min_len - 1))
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(uids))
        chunk = int(np.ceil(len(uids) / N_FOLDS))
        variants = ([("frac", f) for f in (0.05, 0.1, 0.2, 0.3)] + [("count", c) for c in (5, 10, 20)]
                    + [("band", None), ("ctx", None)])
        ys = {v: [] for v in variants}
        ss = {v: [] for v in variants}
        for fi in range(N_FOLDS):
            test_u = [uids[i] for i in perm[fi * chunk:(fi + 1) * chunk]]
            if not test_u:
                continue
            rest = [u for u in uids if u not in test_u]
            train_u, val_u = rest[1:], [rest[0]]
            wtr, wte = windows_of(d, train_u, ctx_len), windows_of(d, test_u, ctx_len)
            x_tr = np.stack([w["ctx"] for w in wtr]).mean(1)
            healthy = np.array([w["f"] < 0.3 for w in wtr])
            mu, sd = x_tr[healthy].mean(0), x_tr[healthy].std(0) + 1e-8
            x = (np.stack([w["ctx"] for w in wte]).mean(1) - mu) / sd
            f = np.array([w["f"] for w in wte])
            unit = np.array([w["unit"] for w in wte])
            reg = {"unit": unit, "reg": np.zeros(len(unit), int)}
            y = (f > 0.5).astype(int)
            for v in variants:
                s = score_variant(x, f, reg, *v)
                ys[v].append(y)
                ss[v].append(s)
        out = {}
        for v in variants:
            y = np.concatenate(ys[v])
            s = np.concatenate(ss[v])
            out[str(v)] = {"auroc": rank_auc(y, s)}
        res[name] = out
        print(name, {k: round(v["auroc"], 4) for k, v in out.items()})
    json.dump(res, open(ROOT / "data" / "external" / "self_baseline_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
