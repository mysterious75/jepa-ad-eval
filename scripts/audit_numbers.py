"""Stage 0b: recompute stored AUROCs independently (rank formula) and check docs.

For every *_scores.npz next to a gauntlet JSON: AUC = (sum of ranks of the
positive class - n+ (n+ + 1) / 2) / (n+ n-) must equal the stored AUROC (tol 1e-6).
Then every 3-decimal number quoted in the checked docs must match some stored
artifact value (rounded) or be listed in EXCEPTIONS (documented below).

Exit code 1 on any mismatch.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "docs/SCOUT_REPORT.md", "docs/CLAIMS_REGISTER.md", "docs/PAPER_OUTLINE.md",
        "docs/V8_REPORT.md", "paper_icphm/main.tex", "paper_icphm/supplementary.tex"]
EXCEPTIONS = {"0.998", "0.999", "0.500", "0.250", "0.200", "0.100", "0.150", "0.050", "0.010"}


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ties
    df = np.column_stack([s, ranks])
    uniq, inv = np.unique(df[:, 0], return_inverse=True)
    avg = np.array([df[inv == i, 1].mean() for i in range(len(uniq))])
    ranks = avg[inv]
    npos = (y == 1).sum()
    nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main() -> None:
    problems, ok = [], []
    values = set()
    for jf in sorted((ROOT / "data").rglob("*_gauntlet.json")):
        d = json.load(open(jf))
        for k, v in d.items():
            if isinstance(v, dict) and "auroc" in v and v["auroc"] is not None:
                values.add(round(v["auroc"], 3))
        sf = jf.with_name(jf.name.replace("_gauntlet.json", "_scores.npz"))
        if not sf.exists():
            continue
        sc = np.load(sf)
        for k in ("x", "res", "zs", "pca", "rnd", "mr", "self"):
            if k not in sc.files or d.get(k, {}).get("auroc") is None:
                continue
            a = rank_auc(sc["y"], sc[k])
            if abs(a - d[k]["auroc"]) > 1e-6:
                problems.append(f"{jf.name}:{k}: rank AUC {a:.6f} != stored {d[k]['auroc']:.6f}")
        ok.append(jf.name)
    for jf in (ROOT / "data").rglob("*.json"):
        try:
            d = json.load(open(jf))
        except Exception:
            continue

        def walk(o):
            if isinstance(o, dict):
                for vv in o.values():
                    walk(vv)
            elif isinstance(o, list):
                for vv in o:
                    walk(vv)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                values.add(round(float(o), 3))
        walk(d)
    for name in DOCS:
        p = ROOT / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"([+-]?)0\.\d{3,4}(?!\d)", text):
            sign, digits = m.group(1), m.group(0)[len(m.group(1)):]
            if digits in EXCEPTIONS:
                continue
            if sign == "-" and m.start() > 0 and text[m.start() - 1] in "+/~":
                sign = ""
            v = float((sign or "") + digits)
            if v not in values and not any(abs(v - w) <= 0.001 for w in values):
                problems.append(f"{name}: quoted {m.group(0)} matches no stored artifact value")
    print(f"recomputed {len(ok)} score files")
    for p in problems:
        print("MISMATCH", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
