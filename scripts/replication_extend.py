"""Run remaining replication folds and re-pool all available fold JSONs.

Usage: python scripts/replication_extend.py fd004 3 4
Skips folds whose replication_fold{f}.json already exists; pools every fold 0..4 on disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replication import pool, run_fold  # noqa: E402

if __name__ == "__main__":
    dataset = sys.argv[1]
    wanted = {int(x) for x in sys.argv[2:]}
    folds = []
    for f in range(5):
        p = ROOT / "data" / f"processed_{dataset}_rep{f}" / "replication" / f"replication_fold{f}.json"
        if p.exists():
            folds.append(json.loads(p.read_text(encoding="utf-8")))
            print(f"[{dataset} f{f}] loaded existing", flush=True)
        elif f in wanted:
            folds.append(run_fold(dataset, f))
            print(f"[{dataset} f{f}] done", flush=True)
        else:
            print(f"[{dataset} f{f}] skipped (not requested, no JSON)", flush=True)
    p = pool(dataset, folds)
    for key, r in p["pooled"].items():
        if key.startswith("jepa_vs"):
            print(f"POOLED {dataset} {key}: {r['mean_diff']:+.4f} "
                  f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]", flush=True)
