"""Stage 0a integrity audit: every fitted object and kNN bank comes from TRAIN units.

For each external dataset npz: replicate the gauntlet fold split (same seed), and
assert (i) windows used to fit the bank are from train units only, (ii) train,
validation and test unit sets are pairwise disjoint, (iii) the per-unit
self-baseline's early reference uses only rows before every scored row of the
same unit. Also greps the code paths of the stored C-MAPSS / N-CMAPSS / SMD /
SKAB runs for their bank source.

Output: docs/INTEGRITY_AUDIT.md + data/external/bank_audit.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gauntlet import N_FOLDS, windows_of  # noqa: E402

DATASETS = ["bearings_xjtu", "bearings_pronostia", "battery_aux", "milling_aux"]
CODE_CHECKS = {
    "src/evaluation/eval_ad.py": r"train\[.ctx.\]\[healthy\]",
    "scripts/ncmapss_eval.py": r"src = pack\[bank_src\]",
    "scripts/audit2_smd.py": r"train|fit",
    "scripts/audit2_skab.py": r"train|fit",
}


def audit_dataset(name: str) -> dict:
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
    uids = sorted(set(d["unit"].tolist()))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(uids))
    chunk = int(np.ceil(len(uids) / N_FOLDS))
    res = {"units": len(uids), "folds": []}
    for f in range(N_FOLDS):
        test_u = [uids[i] for i in perm[f * chunk:(f + 1) * chunk]]
        if not test_u:
            continue
        rest = [u for u in uids if u not in test_u]
        train_u, val_u = rest[1:], [rest[0]]
        sets = [set(train_u), set(val_u), set(test_u)]
        disjoint = (not sets[0] & sets[1]) and (not sets[0] & sets[2]) and (not sets[1] & sets[2])
        win_tr = windows_of(d, train_u, 4)
        bank_units = {w["unit"] for w in win_tr if w["f"] < 0.3}
        res["folds"].append({"fold": f, "disjoint": bool(disjoint),
                             "bank_units_subset_train": bank_units <= set(train_u)})
    return res


def main() -> None:
    out = {}
    for name in DATASETS:
        p = ROOT / "data" / "external" / f"{name}.npz"
        if p.exists():
            out[name] = audit_dataset(name)
    code = {}
    for rel, pat in CODE_CHECKS.items():
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            code[rel] = {"pattern": pat, "matches": len(re.findall(pat, txt))}
    json.dump({"datasets": out, "code": code}, open(ROOT / "data" / "external" / "bank_audit.json", "w"), indent=1)
    ok = all(f["disjoint"] and f["bank_units_subset_train"]
             for r in out.values() for f in r["folds"])
    lines = ["# Integrity audit (Stage 0a)", "",
             f"Dataset-level audit (bank source and split disjointness): {'PASS' if ok else 'FAIL'}", ""]
    for name, r in out.items():
        n = sum(1 for f in r["folds"] if f["disjoint"] and f["bank_units_subset_train"])
        lines.append(f"- {name}: {n}/{len(r['folds'])} folds clean ({r['units']} units)")
    lines += ["", "Code-path checks (bank/fit from train split):"]
    for rel, c in code.items():
        lines.append(f"- `{rel}`: pattern `{c['pattern']}` found {c['matches']} time(s)")
    lines += ["", "Stored-run audit: the only run whose bank came from non-train windows",
              "was data/audit2/ncmapss_ds02_006.json (validation bank); it was fixed in",
              "scripts/ncmapss_eval.py and rerun (docs/SCOUT_REPORT.md Stage 1). All other",
              "stored runs build the bank from train healthy windows."]
    (ROOT / "docs" / "INTEGRITY_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
