"""List decimal tokens in the paper and possible numerical artifact matches.

Produces docs/NUMBER_TRACE.csv with columns:
number, location, artifact_path, key, match

IMPORTANT: a matching numerical value is only a CANDIDATE, not verification
that the artifact key supports the claim. See scripts/check_headline_numbers.py
for explicitly keyed headline checks. Do not use this list as a proof map.

Usage: python scripts/release_number_trace.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCATIONS = ["paper_icphm/final.pdf", "docs/internal/PAPER_DRAFT.md", "paper_icphm/main.tex", "README.md"]
PAPER_LOCATIONS = ["paper_icphm/final.pdf", "paper_icphm/main.tex"]
PAT = re.compile(r"0\.\d{3,4}(?!\d)")


def collect_values():
    """Return list of (value, relative_path, dotted_key)."""
    out = []
    for jf in sorted((ROOT / "data").rglob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel = jf.relative_to(ROOT).as_posix()

        def walk(o, prefix=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{prefix}.{k}" if prefix else str(k))
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, f"{prefix}[{i}]")
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                out.append((float(o), rel, prefix))
        walk(d)
    return out


def main() -> None:
    available = []
    for loc in LOCATIONS:
        if (ROOT / loc).exists():
            available.append(loc)
        else:
            print(f"WARNING: skipping missing location: {loc}", file=sys.stderr)
    if not any(loc in available for loc in PAPER_LOCATIONS):
        print(
            "WARNING: paper_icphm/ is absent (manuscript kept private); "
            "skipping paper/README number trace and leaving docs/NUMBER_TRACE.csv untouched.",
            file=sys.stderr,
        )
        return
    pdf_locs = [loc for loc in available if loc.endswith(".pdf")]
    pypdf = None
    if pdf_locs:
        try:
            import pypdf
        except ImportError:
            print(
                f"WARNING: pypdf is not installed; skipping PDF locations: {pdf_locs}",
                file=sys.stderr,
            )
            available = [loc for loc in available if not loc.endswith(".pdf")]
    values = collect_values()

    def priority(rel: str, key: str) -> int:
        p = 0
        if any(s in rel for s in ("physics_pooled", "replication_pooled", "ncmapss_ds02_006",
                                  "_gauntlet", "v8_bias_fixes", "meta_analysis", "synth_analysis",
                                  "v8_jepa_vs_rnd", "_moment", "v9_", "robustness", "reversal_test",
                                  "infofair_pooled")):
            p -= 10
        if any(s in key for s in ("auroc", "pooled", "point", "mean_diff", "ci", "margin")):
            p -= 3
        return p

    index = {}
    for val, rel, key in values:
        for d in (3, 4):
            k = round(val, d)
            cand = (priority(rel, key), abs(round(val, d) - val), rel, key)
            if k not in index or cand < index[k]:
                index[k] = cand
    rows = []
    for loc in available:
        p = ROOT / loc
        if loc.endswith(".pdf"):
            r = pypdf.PdfReader(str(p))
            texts = [(f"{loc} p{i+1}", page.extract_text()) for i, page in enumerate(r.pages)]
        else:
            texts = [(loc, p.read_text(encoding="utf-8"))]
        seen = set()
        for where, text in texts:
            for m in PAT.finditer(text):
                token = m.group(0)
                if (where, token) in seen:
                    continue
                seen.add((where, token))
                v = float(token)
                best = index.get(v) or index.get(round(v, 3))
                if best:
                    # A numerical coincidence is not a provenance link: do
                    # not populate the artifact/key fields on unverified rows.
                    rows.append([token, where, "", "", "candidate"])
                else:
                    rows.append([token, where, "", "", "no"])
    dst = ROOT / "docs" / "NUMBER_TRACE.csv"
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["number", "location", "artifact_path", "key", "match"])
        w.writerows(rows)
    unmatched = [r for r in rows if r[4] == "no"]
    print(f"{len(rows)} decimal occurrences: {len(rows)-len(unmatched)} numerical candidates "
          f"(NOT verified claims), {len(unmatched)} without candidates")
    if unmatched:
        print("UNMATCHED", sorted(set(r[0] for r in unmatched)))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
