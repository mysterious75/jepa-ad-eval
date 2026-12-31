"""Exploratory TemporalGuard evaluation on local SMAP/MSL telemetry channels.

The Telemanom source describes its released data as test-min/max scaled, so
these results do not validate a fully causal data-preprocessing pipeline.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from collections import Counter
from numbers import Integral
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.temporal_guard_smd import _coverage_summary, _paired_summary, _summary, evaluate_sequence  # noqa: E402
from src.detectors.temporal_guard import TemporalGuard  # noqa: E402


def intervals_to_labels(length: int, intervals: list) -> np.ndarray:
    """Convert inclusive anomaly intervals to one label per observation."""
    if not isinstance(length, Integral) or length < 0 or not isinstance(intervals, list):
        raise ValueError("length must be nonnegative and intervals must be a list")
    labels = np.zeros(length, dtype=int)
    for interval in intervals:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError("each interval must have two endpoints")
        start, end = interval
        if (not isinstance(start, Integral) or isinstance(start, bool)
                or not isinstance(end, Integral) or isinstance(end, bool)
                or start < 0 or end < start or end >= length):
            raise ValueError("interval endpoints must be integers within the test series")
        labels[start:end + 1] = 1
    return labels


def select_unambiguous_records(records: list[dict]) -> tuple[list[dict], list[str]]:
    """Exclude duplicate channel IDs instead of choosing or merging labels."""
    if not records or any(not row.get("chan_id") for row in records):
        raise ValueError("metadata must contain non-empty channel IDs")
    counts = Counter(row["chan_id"] for row in records)
    excluded = sorted(channel for channel, count in counts.items() if count > 1)
    return sorted((row for row in records if counts[row["chan_id"]] == 1),
                  key=lambda row: row["chan_id"]), excluded


def run_benchmark(data: Path, metadata: Path, horizon: int = 50, seed: int = 0) -> dict:
    started = time.monotonic()
    with metadata.open(newline="", encoding="utf-8") as handle:
        all_records = list(csv.DictReader(handle))
    records, duplicates = select_unambiguous_records(all_records)
    if not records:
        raise ValueError("no unambiguous telemetry channels found")
    known = {row["chan_id"] for row in all_records}
    unlabeled = sorted(path.stem for path in (data / "test").glob("*.npy") if path.stem not in known)
    per_channel = {}
    for i, row in enumerate(records):
        channel = row["chan_id"]
        spacecraft = row["spacecraft"]
        if spacecraft not in ("SMAP", "MSL") or not channel.replace("-", "").isalnum():
            raise ValueError(f"unexpected telemetry metadata for {channel!r}")
        train = np.load(data / "train" / f"{channel}.npy", allow_pickle=False)
        test = np.load(data / "test" / f"{channel}.npy", allow_pickle=False)
        if train.ndim != 2 or test.ndim != 2 or train.shape[1] < 1 or test.shape[1] < 1:
            raise ValueError(f"{channel}: expected two-dimensional telemetry arrays")
        if int(row["num_values"]) != len(test):
            raise ValueError(f"{channel}: metadata length differs from test array")
        labels = intervals_to_labels(len(test), ast.literal_eval(row["anomaly_sequences"]))
        train, test = train[:, :1], test[:, :1]
        split = int(len(train) * 0.7)
        guard = TemporalGuard().fit(train[:split], train[split:])
        clean = evaluate_sequence(guard, test, labels, horizon)
        missing = test.copy()
        rng = np.random.default_rng(seed + i)
        count = max(1, int(round(len(test) * 0.01)))
        missing[rng.choice(len(test), size=min(count, len(test)), replace=False), 0] = np.nan
        stressed = evaluate_sequence(guard, missing, labels, horizon)
        per_channel[channel] = {
            "spacecraft": spacecraft, "train_rows": int(split),
            "calibration_rows": int(len(train) - split),
            "clean": clean, "missing_1pct_rows": stressed,
        }
        print(f"{i + 1}/{len(records)} {spacecraft} {channel}: evaluated {len(test)} points", flush=True)
    groups = {}
    for spacecraft in ("SMAP", "MSL"):
        subset = {channel: entry for channel, entry in per_channel.items() if entry["spacecraft"] == spacecraft}
        groups[spacecraft] = {
            "channels": len(subset),
            "clean_summary": _summary(subset, "clean"),
            "clean_coverage_and_prevalence": _coverage_summary(subset, "clean"),
            "missing_coverage_and_prevalence": _coverage_summary(subset, "missing_1pct_rows"),
            "paired_fusion_minus_forecast": _paired_summary(subset, "clean"),
        }
    return {
        "protocol": {
            "dataset": "local Telemanom SMAP/MSL, first telemetry feature per channel",
            "status": "exploratory cross-domain check added after SMD evaluation",
            "source_preprocessing_caveat": "Telemanom documents min/max scaling using test-set extrema; end-to-end preprocessing can use future information.",
            "fit_fraction_of_official_train": 0.7, "calibration_fraction_of_official_train": 0.3,
            "ridge": 0.1, "top_sensor_fraction": 0.2,
            "normalization_quantile": 0.95, "threshold_quantile": 0.995,
            "horizon_observations": horizon, "missing_row_fraction": 0.01, "seed": seed,
            "label_intervals": "inclusive start and end; validated against test length",
            "test_labels_used_for_selection": False, "point_adjustment": False,
            "unit_caveat": "channels can share a spacecraft; they are not independent spacecraft",
        },
        "channel_count": len(per_channel),
        "excluded_duplicate_metadata_channels": duplicates,
        "test_channels_without_metadata": unlabeled,
        "groups": groups, "per_channel": per_channel,
        "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/msl_smap/data/data")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/raw/msl_smap/labeled_anomalies.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/temporal_guard_telemetry/results.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    with threadpool_limits(limits=2):
        report = run_benchmark(args.data, args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved aggregate and per-channel results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
