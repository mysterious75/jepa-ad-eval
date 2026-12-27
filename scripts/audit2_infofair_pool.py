"""B1/B3: pool the information-matched variants and compare with the physics
conditional residual per dataset (paired engine-level bootstrap).

    python scripts/audit2_infofair_pool.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import auroc_rank, engine_bootstrap  # noqa: E402

OUT = ROOT / "data" / "processed_fd002" / "audit2"


def load(ds):
    methods = {}
    for f in range(5):
        base = ROOT / "data" / f"processed_{ds}_rep{f}"
        inf = base / "audit2" / f"infofair_fold{f}.json"
        if inf.exists():
            d = json.loads(inf.read_text(encoding="utf-8"))
            for m, sc in d["test_val_scores"].items():
                methods.setdefault(m, {})[f] = sc
        ph = base / "physics" / f"physics_fold{f}.json"
        if ph.exists():
            d = json.loads(ph.read_text(encoding="utf-8"))
            sc = d["test_val_scores"]["1b_regmean"]
            methods.setdefault("physics__1b_regmean", {})[f] = sc
    return methods


def cat(per, folds):
    y = np.concatenate([per[f]["test_y"] for f in folds])
    s = np.concatenate([per[f]["test"] for f in folds])
    eng = np.concatenate([[f * 10000 + e for e in per[f]["test_engine"]] for f in folds])
    return y, s, eng


def main():
    res = {}
    for ds in ("fd002", "fd004"):
        methods = load(ds)
        folds = sorted(methods["physics__1b_regmean"])
        out = {}
        for m, per in methods.items():
            if not set(folds) <= set(per):
                continue
            y, s, _ = cat(per, folds)
            out[m] = {"auroc": auroc_rank(y, s)}
            if m != "physics__1b_regmean":
                yp, sp, eng = cat(methods["physics__1b_regmean"], folds)
                _, sa, _ = cat(per, folds)
                diffs = [engine_bootstrap(eng, yp, sp, sa, B=400, seed=s) for s in range(5)]
                out[m]["vs_physics"] = {
                    "mean_diff": float(np.mean([d[0] for d in diffs])),
                    "ci95": [float(np.mean([d[1] for d in diffs])),
                             float(np.mean([d[2] for d in diffs]))]}
        res[ds] = {"folds": folds, "methods": out}
        print(f"== {ds} ({len(folds)} folds)", flush=True)
        for m, r in sorted(out.items(), key=lambda kv: -kv[1]["auroc"]):
            v = r.get("vs_physics")
            extra = (f"  vs physics {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]"
                     if v else "")
            print(f"  {m:26s} {r['auroc']:.4f}{extra}", flush=True)

    verdict = {}
    for fam in ("jepa", "rndenc", "raw_fut"):
        ok = True
        detail = {}
        for ds in ("fd002", "fd004"):
            cands = [m for m in res[ds]["methods"] if m.startswith(f"{fam}__")]
            best = max(cands, key=lambda m: res[ds]["methods"][m]["auroc"])
            ci = res[ds]["methods"][best]["vs_physics"]["ci95"]
            detail[ds] = {"best": best, "ci95": ci, "physics_wins": ci[0] > 0}
            ok &= ci[0] > 0
        verdict[fam] = {"pass": bool(ok), **detail}
    res["b3_verdict"] = verdict
    print(json.dumps(verdict, indent=1), flush=True)
    (OUT / "infofair_pooled.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
