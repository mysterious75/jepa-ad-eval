"""Evaluate run-local commissioning on the local SKAB valve runs.

The base TemporalGuard is fitted only on the anomaly-free reference
(70% fit / 30% calibration). For each test run, the first
``commission_points`` available points are assumed normal, reported as
unknown, and used to commission the threshold; labels are read only for
evaluation. Writes local aggregates and refuses to overwrite prior output.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_guarded_skab import (  # noqa: E402
    SENSORS,
    _load_data,
    _verify_checkout,
    evaluate_statuses,
    summarize_runs,
    valid_score_mask,
)
from src.detectors.commissioned_guard import CommissionedGuard  # noqa: E402
from src.detectors.temporal_guard import TemporalGuard  # noqa: E402

SKAB_REVISION = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
COMMISSION_POINTS = 200
QUANTILE = 0.995


def run_comparison(skab: Path) -> dict:
    started = time.monotonic()
    reference, runs = _load_data(skab)
    split = int(len(reference) * 0.7)
    base = TemporalGuard().fit(
        reference.iloc[:split][list(SENSORS)].to_numpy(dtype=float),
        reference.iloc[split:][list(SENSORS)].to_numpy(dtype=float),
    )
    guard = CommissionedGuard(base, commission_points=COMMISSION_POINTS, quantile=QUANTILE)
    groups = {}
    for group, group_runs in runs.items():
        per_run = {}
        for name, frame in group_runs.items():
            observations = frame[list(SENSORS)].to_numpy(dtype=float)
            scored = guard.score(observations)
            available = valid_score_mask(frame["datetime"], scored.available, scored.fusion)
            statuses = np.where(available, scored.status, "unknown")
            per_run[name] = evaluate_statuses(frame["anomaly"].to_numpy(), statuses)
            print(f"{group}/{name}: evaluated {len(frame)} recorded observations", flush=True)
        groups[group] = {"summary": summarize_runs(list(per_run.values())), "per_run": per_run}
    return {
        "protocol": {
            "skab_revision": SKAB_REVISION,
            "fit_rows": split,
            "calibration_rows": len(reference) - split,
            "commission_points": COMMISSION_POINTS,
            "commission_quantile": QUANTILE,
            "commission_assumption": "first commission_points available points of each run are normal",
            "gap_rule": "first observation after a gap over two seconds is unknown",
            "metrics_unit": "recorded observations, not guaranteed seconds",
            "test_labels_used_for_selection": False,
            "caveat": "One lab testbed; four valve2 events; unknown is not a correct detection.",
        },
        "groups": groups,
        "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skab", type=Path, default=ROOT / "data/raw/skab")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/skab_commissioned/results.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    _verify_checkout(args.skab, SKAB_REVISION)
    with threadpool_limits(limits=2):
        report = run_comparison(args.skab)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved local aggregate and per-run metrics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
