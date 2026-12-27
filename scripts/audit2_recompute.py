"""A1: recompute every quoted physics number from the raw score artifacts.

Uses only stored per-window scores/labels/engine ids in the fold JSONs plus
src/audit2_stats.py (rank AUROC, engine-level paired bootstrap written from
scratch). Compares against stored values and the numbers quoted in README,
PHYSICS_REPORT, CLAIMS_REGISTER and PAPER_DRAFT.

    python scripts/audit2_recompute.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import auroc_rank, engine_bootstrap, pooled_mean  # noqa: E402

OUT = ROOT / "data" / "processed_fd002" / "audit2"


def fold_json(ds, fold):
    return ROOT / "data" / f"processed_{ds}_rep{fold}" / "physics" / f"physics_fold{fold}.json"


def rep_json(ds, fold):
    return ROOT / "data" / f"processed_{ds}_rep{fold}" / "replication" / f"replication_fold{fold}.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"per_fold_mismatches": [], "pool_mismatches": [], "doc_checks": [],
              "bootstrap_checks": []}

    for ds in ("fd002", "fd004"):
        phys = {}
        reps = {}
        for f in range(5):
            p = fold_json(ds, f)
            r = rep_json(ds, f)
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                for m, sc in d["test_val_scores"].items():
                    own = auroc_rank(sc["test_y"], sc["test"])
                    stored = d["test"][m]
                    if abs(own - stored) > 1e-9:
                        report["per_fold_mismatches"].append(
                            {"ds": ds, "fold": f, "method": m, "stored": stored, "own": own})
                    phys.setdefault(m, {})[f] = sc
            if r.exists():
                d = json.loads(r.read_text(encoding="utf-8"))
                for m, sc in d["test_val_scores"].items():
                    own = auroc_rank(sc["test_y"], sc["test"])
                    stored = d["test"][m]
                    if abs(own - stored) > 1e-9:
                        report["per_fold_mismatches"].append(
                            {"ds": ds, "fold": f, "method": m, "stored": stored, "own": own})
                    reps.setdefault(m, {})[f] = sc

        pooled_path = ROOT / "data" / f"processed_{ds}" / "physics" / "physics_pooled.json"
        if pooled_path.exists() and phys:
            pooled = json.loads(pooled_path.read_text(encoding="utf-8"))
            for m, per in phys.items():
                folds_sorted = sorted(per)
                own = auroc_rank(
                    np.concatenate([per[f]["test_y"] for f in folds_sorted]),
                    np.concatenate([per[f]["test"] for f in folds_sorted]))
                stored = pooled["methods"][m]["auroc"]
                if abs(own - stored) > 1e-9:
                    report["pool_mismatches"].append(
                        {"ds": ds, "method": m, "stored": stored, "own": own})

            # independent engine-level paired bootstrap, 5 x 400 = 2000 resamples
            def scat(per, fold_ids):
                y = np.concatenate([per[f]["test_y"] for f in fold_ids])
                eng = np.concatenate([[f * 10000 + e for e in per[f]["test_engine"]] for f in fold_ids])
                s = np.concatenate([per[f]["test"] for f in fold_ids])
                return eng, y, s

            if "1b_regmean" in phys:
                folds = sorted(phys["1b_regmean"])
                for other in ("jepa", "rndenc", "raw_fut"):
                    if other not in reps or not set(folds) <= set(reps[other]):
                        continue
                    eng, y, sa = scat(phys["1b_regmean"], folds)
                    _, _, sb = scat(reps[other], folds)
                    diffs = []
                    for seed in range(5):
                        diffs.append(engine_bootstrap(eng, y, sa, sb, B=400, seed=seed))
                    mean_diff = float(np.mean([d[0] for d in diffs]))
                    lo = float(np.mean([d[1] for d in diffs]))
                    hi = float(np.mean([d[2] for d in diffs]))
                    key = f"vs_{other}"
                    stored = pooled["methods"]["1b_regmean"].get(key, {})
                    report["bootstrap_checks"].append({
                        "ds": ds, "folds": folds, "pair": key,
                        "own": [mean_diff, lo, hi],
                        "stored": [stored.get("mean_diff"), stored.get("ci95")],
                        "mean_agree": abs(mean_diff - stored.get("mean_diff", 9)) < 0.005,
                        "ci_agree": (stored.get("ci95") is not None and
                                     abs(lo - stored["ci95"][0]) < 0.01 and
                                     abs(hi - stored["ci95"][1]) < 0.01)})

    # documented numbers
    def doc(name):
        return (ROOT / "docs" / name).read_text(encoding="utf-8")

    def readme():
        return (ROOT / "README.md").read_text(encoding="utf-8")

    p2 = json.loads((ROOT / "data" / "processed_fd002" / "physics" / "physics_pooled.json")
                    .read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "data" / "processed_fd004" / "physics" / "physics_pooled.json")
                    .read_text(encoding="utf-8"))
    reg2 = p2["methods"]["1b_regmean"]
    reg4 = p4["methods"]["1b_regmean"]

    def check(name, quoted, value, tol=5.1e-4):
        ok = abs(quoted - value) <= tol
        report["doc_checks"].append({"check": name, "quoted": quoted, "value": value, "ok": ok})

    m = re.search(r"C-MAPSS FD002[^\n]*?(0\.\d{3,4})", readme())
    if m:
        check("README fd002 physics", float(m.group(1)), reg2["auroc"])
    m = re.search(r"C-MAPSS FD004[^\n]*?(0\.\d{3,4})", readme())
    if m:
        check("README fd004 physics", float(m.group(1)), reg4["auroc"])
    for nm, txt in (("PHYSICS_REPORT", doc("PHYSICS_REPORT.md")),
                    ("CLAIMS_REGISTER", doc("CLAIMS_REGISTER.md")),
                    ("PAPER_DRAFT", doc("internal/PAPER_DRAFT.md"))):
        for pat, val in ((r"0\.9235", reg2["auroc"]),):
            if re.search(pat, txt):
                check(f"{nm} fd002 best", 0.9235, val)
        if len(p4["folds"]) == 2 and re.search(r"0\.9695", txt):
            check(f"{nm} fd004 best", 0.9695, reg4["auroc"])
    for docname, txt in (("PHYSICS_REPORT", doc("PHYSICS_REPORT.md")),
                         ("CLAIMS_REGISTER", doc("CLAIMS_REGISTER.md"))):
        for quoted, val in ((0.078, reg2["vs_jepa"]["mean_diff"]),
                            (0.164, reg2["vs_rndenc"]["mean_diff"]),
                            (0.177, reg2["vs_raw_fut"]["mean_diff"])):
            if re.search(rf"\+{quoted:.3f}", txt):
                check(f"{docname} fd002 diff {quoted}", quoted, val, tol=5.1e-4)
        if len(p4["folds"]) == 2:
            for quoted, val in ((0.109, reg4["vs_jepa"]["mean_diff"]),
                                (0.104, reg4["vs_rndenc"]["mean_diff"]),
                                (0.184, reg4["vs_raw_fut"]["mean_diff"])):
                if re.search(rf"\+{quoted:.3f}", txt):
                    check(f"{docname} fd004 diff {quoted}", quoted, val, tol=5.1e-4)

    (OUT / "recompute.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    bad = (len(report["per_fold_mismatches"]) + len(report["pool_mismatches"]) +
           sum(1 for d in report["doc_checks"] if not d["ok"]) +
           sum(1 for b in report["bootstrap_checks"] if not (b["mean_agree"] and b["ci_agree"])))
    print(f"per-fold mismatches: {len(report['per_fold_mismatches'])}")
    print(f"pool mismatches:     {len(report['pool_mismatches'])}")
    print(f"doc checks:          {sum(1 for d in report['doc_checks'] if d['ok'])}/"
          f"{len(report['doc_checks'])} ok")
    for b in report["bootstrap_checks"]:
        print(f"bootstrap {b['ds']} {b['pair']} folds {b['folds']}: own "
              f"{b['own'][0]:.4f} [{b['own'][1]:.4f},{b['own'][2]:.4f}] stored "
              f"{b['stored'][0]:.4f} {b['stored'][1]} agree={b['mean_agree']}/{b['ci_agree']}")
    print(f"FAILURES: {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
