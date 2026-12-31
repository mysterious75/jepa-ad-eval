"""Post-hoc comparison of single-hit and three-hit alert notifications.

Reuses the existing alert verifier. It changes only the notification layer, not
the fitted TemporalGuard scores or calibration threshold.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.temporal_guard_smd import event_summary, paired_machine_bootstrap  # noqa: E402
from scripts.temporal_guard_telemetry import intervals_to_labels, select_unambiguous_records  # noqa: E402
from src.alerting.verify import VerifyConfig, run_engine  # noqa: E402
from src.detectors.temporal_guard import TemporalGuard  # noqa: E402


def notification_flags(scores: np.ndarray, threshold: float, consecutive_hits: int) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if (values.ndim != 1 or not np.isfinite(threshold)
            or not isinstance(consecutive_hits, int) or consecutive_hits < 1):
        raise ValueError("scores must be one-dimensional; threshold and hits must be valid")
    # run_engine uses >=, while TemporalGuard alerts use >. Advancing to the
    # next representable float preserves the strict comparison for both paths.
    cfg = VerifyConfig(
        alert_threshold=float(np.nextafter(threshold, np.inf)), clear_threshold=float(threshold),
        consecutive_hits=consecutive_hits, consecutive_clears=1, use_trend=False,
    )
    flags = np.zeros(len(values), dtype=bool)
    flags[run_engine(values, cfg)] = True
    return flags


def alert_timeline(
    scores: np.ndarray, threshold: float, consecutive_hits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return notifications, observable active status, and availability.

    The alert state remains latched over an unknown score, matching the
    existing verifier; that timestamp is unavailable, not active or normal.
    A finite value at or below the threshold clears the state.
    """
    values = np.asarray(scores, dtype=float)
    available = np.isfinite(values)
    safe = np.where(available, values, np.nan)
    fired = notification_flags(safe, threshold, consecutive_hits)
    active = np.zeros(len(values), dtype=bool)
    latched = False
    for i, value in enumerate(safe):
        if fired[i]:
            latched = True
        elif available[i] and value <= threshold:
            latched = False
        active[i] = latched and available[i]
    return fired, active, available


def event_active_coverage(labels: np.ndarray, active: np.ndarray, available: np.ndarray) -> dict:
    """Count events covered by an active alert, including pre-existing alerts."""
    labels = np.asarray(labels)
    active = np.asarray(active, dtype=bool)
    available = np.asarray(available, dtype=bool)
    if (labels.ndim != 1 or active.shape != labels.shape or available.shape != labels.shape
            or not np.isin(labels, [0, 1]).all() or np.any(active & ~available)):
        raise ValueError("labels, active status, and availability must align")
    anomaly = labels.astype(bool)
    starts = np.flatnonzero(anomaly & ~np.concatenate(([False], anomaly[:-1])))
    ends = np.flatnonzero(anomaly & ~np.concatenate((anomaly[1:], [False]))) + 1
    at_onset = 0
    entirely_unknown = 0
    delays = []
    for start, end in zip(starts, ends):
        at_onset += int(active[start] and available[start])
        entirely_unknown += int(not available[start:end].any())
        hit = np.flatnonzero(active[start:end] & available[start:end])
        if len(hit):
            delays.append(int(hit[0]))
    return {
        "events": int(len(starts)), "active_at_onset": at_onset,
        "covered_during": len(delays), "events_entirely_unknown": entirely_unknown,
        "delays": delays,
    }


def evaluate_unit(train: np.ndarray, test: np.ndarray, labels: np.ndarray, horizon: int = 50) -> dict:
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(test) or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary and match the test length")
    split = int(len(train) * 0.7)
    guard = TemporalGuard().fit(train[:split], train[split:])
    scores = guard.score(test)
    normal = scores.available & (labels == 0)
    result = {}
    for hits in (1, 3):
        flags, active, available = alert_timeline(scores.fusion, guard.thresholds_["fusion"], hits)
        if not np.array_equal(available, scores.available):
            raise ValueError("non-finite score at an available timestamp")
        events = event_summary(labels, flags, scores.available, horizon)
        result[f"hits{hits}"] = {
            "normal_notifications": int((flags & normal).sum()),
            "normal_notifications_per_1000": float(1000 * (flags & normal).sum() / normal.sum()) if normal.any() else None,
            "events": events,
            "normal_active_per_1000": float(1000 * (active & normal).sum() / normal.sum()) if normal.any() else None,
            "active_coverage": event_active_coverage(labels, active, available),
        }
    return result


def summarize_units(units: dict) -> dict:
    summary = {}
    for hits in ("hits1", "hits3"):
        rows = [unit[hits] for unit in units.values()]
        rates = [row["normal_notifications_per_1000"] for row in rows
                 if row["normal_notifications_per_1000"] is not None]
        events = sum(row["events"]["events"] for row in rows)
        detected = sum(row["events"]["detected_events"] for row in rows)
        warned = sum(row["events"]["early_warned_events"] for row in rows)
        delays = [delay for row in rows for delay in row["events"]["detection_delays"]]
        active_rates = [row["normal_active_per_1000"] for row in rows
                        if row["normal_active_per_1000"] is not None]
        active_at_onset = sum(row["active_coverage"]["active_at_onset"] for row in rows)
        active_during = sum(row["active_coverage"]["covered_during"] for row in rows)
        active_unknown = sum(row["active_coverage"]["events_entirely_unknown"] for row in rows)
        active_delays = [delay for row in rows for delay in row["active_coverage"]["delays"]]
        summary[hits] = {
            "units": len(rows),
            "mean_normal_notifications_per_1000": float(np.mean(rates)) if rates else None,
            "median_normal_notifications_per_1000": float(np.median(rates)) if rates else None,
            "events": events, "events_notified_during": detected, "events_notified_before": warned,
            "during_event_recall": detected / events if events else None,
            "before_event_recall": warned / events if events else None,
            "median_delay_on_notified_events": float(np.median(delays)) if delays else None,
            "mean_normal_active_per_1000": float(np.mean(active_rates)) if active_rates else None,
            "median_normal_active_per_1000": float(np.median(active_rates)) if active_rates else None,
            "events_active_at_onset": active_at_onset,
            "events_active_during": active_during,
            "events_entirely_unknown": active_unknown,
            "active_at_onset_fraction": active_at_onset / events if events else None,
            "active_during_fraction": active_during / events if events else None,
            "median_delay_on_active_events": float(np.median(active_delays)) if active_delays else None,
        }
    first, second = [], []
    for unit in units.values():
        three = unit["hits3"]["normal_notifications_per_1000"]
        one = unit["hits1"]["normal_notifications_per_1000"]
        if three is not None and one is not None:
            first.append(three)
            second.append(one)
    summary["paired_hits3_minus_hits1_normal_notifications_per_1000"] = (
        paired_machine_bootstrap(first, second) if first else None
    )
    first, second = [], []
    for unit in units.values():
        three = unit["hits3"]["normal_active_per_1000"]
        one = unit["hits1"]["normal_active_per_1000"]
        if three is not None and one is not None:
            first.append(three)
            second.append(one)
    summary["paired_hits3_minus_hits1_normal_active_per_1000"] = (
        paired_machine_bootstrap(first, second) if first else None
    )
    return summary


def run_comparison(smd: Path, telemetry: Path, metadata: Path) -> dict:
    started = time.monotonic()
    groups: dict[str, dict] = {"SMD": {}, "SMAP": {}, "MSL": {}}
    machines = sorted(path.stem for path in (smd / "train").glob("*.txt"))
    if not machines:
        raise ValueError("no SMD machines found")
    for i, machine in enumerate(machines):
        train = np.loadtxt(smd / "train" / f"{machine}.txt", delimiter=",")
        test = np.loadtxt(smd / "test" / f"{machine}.txt", delimiter=",")
        labels = np.loadtxt(smd / "test_label" / f"{machine}.txt", delimiter=",")
        groups["SMD"][machine] = evaluate_unit(train, test, labels)
        print(f"SMD {i + 1}/{len(machines)} {machine}", flush=True)
    with metadata.open(newline="", encoding="utf-8") as handle:
        records, duplicates = select_unambiguous_records(list(csv.DictReader(handle)))
    for i, row in enumerate(records):
        channel, spacecraft = row["chan_id"], row["spacecraft"]
        if spacecraft not in ("SMAP", "MSL") or not channel.replace("-", "").isalnum():
            raise ValueError(f"unexpected telemetry metadata for {channel!r}")
        train = np.load(telemetry / "train" / f"{channel}.npy", allow_pickle=False)
        test = np.load(telemetry / "test" / f"{channel}.npy", allow_pickle=False)
        if train.ndim != 2 or test.ndim != 2 or int(row["num_values"]) != len(test):
            raise ValueError(f"{channel}: invalid input shape or metadata length")
        labels = intervals_to_labels(len(test), ast.literal_eval(row["anomaly_sequences"]))
        groups[spacecraft][channel] = evaluate_unit(train[:, :1], test[:, :1], labels)
        print(f"telemetry {i + 1}/{len(records)} {spacecraft} {channel}", flush=True)
    return {
        "protocol": {
            "status": "post-hoc sensitivity comparison after initial results",
            "threshold": "strictly above the same fusion calibration threshold for one and three hits",
            "clear": "one observation at or below threshold; trend check disabled",
            "metric": "new notification episodes and observable active-alert coverage",
            "caveat": "new-notification counts exclude alerts already active at onset; active coverage may include a prior false alert",
            "active_state": "latched until a finite score is at or below threshold; unknown points are not counted as active or normal",
            "telemetry_preprocessing": "source documents scaling by test extrema",
            "test_labels_used_for_selection": False,
        },
        "excluded_duplicate_metadata_channels": duplicates,
        "groups": {name: summarize_units(units) for name, units in groups.items()},
        "per_unit": groups, "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smd", type=Path, default=ROOT / "data/raw/omni/ServerMachineDataset")
    parser.add_argument("--telemetry", type=Path, default=ROOT / "data/raw/msl_smap/data/data")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/raw/msl_smap/labeled_anomalies.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/temporal_guard_alerts/results.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    with threadpool_limits(limits=2):
        report = run_comparison(args.smd, args.telemetry, args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved alert-persistence comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
