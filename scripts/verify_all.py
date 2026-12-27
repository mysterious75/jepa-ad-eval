"""Fail if README numbers or artifact audits drift.

The README results table and meta summary are regenerated from stored artifacts
by scripts/generate_readme_table.py; --check verifies the checked-in blocks and
data/external/readme_results.json without hand-typed numbers.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    problems: list[str] = []

    gen = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_readme_table.py"), "--check"],
        capture_output=True, text=True,
    )
    if gen.returncode != 0:
        problems.append("README generator check failed: " + (gen.stdout + gen.stderr).strip())

    nc = ROOT / "data" / "audit2" / "ncmapss_ds02_006.json"
    if nc.exists():
        d = json.loads(nc.read_text(encoding="utf-8"))["summary"]
        if not (d["res"]["auroc"] < d["raw"]["auroc"] < d["rnd"]["auroc"]):
            problems.append("N-CMAPSS artifact no longer shows residual < raw < random")
        rep = (ROOT / "docs" / "DOMAIN_TRANSFER_REPORT.md").read_text(encoding="utf-8")
        for m in ("res", "raw", "rnd"):
            if f"{d[m]['auroc']:.4f}" not in rep:
                problems.append(f"N-CMAPSS {m} AUROC not quoted in DOMAIN_TRANSFER_REPORT.md")

    rep = ROOT / "docs" / "SCOUT_REPORT.md"
    for name in ("bearings_xjtu", "bearings_pronostia", "battery_aux", "milling_aux"):
        g = ROOT / "data" / "external" / f"{name}_gauntlet.json"
        if g.exists():
            gd = json.loads(g.read_text(encoding="utf-8"))
            aucs = {k: v["auroc"] for k, v in gd.items()
                    if isinstance(v, dict) and "auroc" in v and v["auroc"] is not None}
            best = max(aucs.values())
            if rep.exists() and f"{best:.3f}" not in rep.read_text(encoding="utf-8"):
                problems.append(f"best AUROC of {name} ({best:.3f}) not quoted in SCOUT_REPORT.md")

    a2 = ROOT / "data" / "processed_fd002" / "audit2"
    rec_path = a2 / "recompute.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec["per_fold_mismatches"] or rec["pool_mismatches"] or \
                any(not d["ok"] for d in rec["doc_checks"]):
            problems.append("audit2 recompute found mismatches")
    else:
        print("WARNING: local-only audit2 recompute.json absent; skipping full-worktree recompute check.", file=sys.stderr)

    audit = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_numbers.py")],
        capture_output=True, text=True,
    )
    if audit.returncode != 0:
        problems.append("docs number audit failed: " + (audit.stdout + audit.stderr).strip())

    inf = json.loads((a2 / "infofair_pooled.json").read_text(encoding="utf-8"))
    for fam, v in inf["b3_verdict"].items():
        if not v["pass"]:
            problems.append(f"B3 verdict fails for {fam}")
    for pth in sorted(a2.glob("independent_*.json")):
        d = json.loads(pth.read_text(encoding="utf-8"))
        if abs(d["physics_own"] - d["physics_project"]) > 0.01 or \
                abs(d["raw_own"] - d["raw_project"]) > 0.01:
            problems.append(f"independent reimplementation differs on {pth.name}")

    if problems:
        print("README/artifact drift detected:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("README generated table/meta and artifact audits match.")


if __name__ == "__main__":
    main()
