"""Evaluate TemporalGuard and component baselines on the local SMD dataset.

Each machine uses its own chronological train/calibration split and official
test stream. Test labels are read only for evaluation, never model fitting or
threshold selection. Results are exploratory and use no point adjustment.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.temporal_guard import TemporalGuard  # noqa: E402

METHODS = ("level", "persistence", "forecast", "fusion")


def _binary_labels(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError("labels must be a one-dimensional binary array")
    return values.astype(bool)


def upcoming_event_labels(labels: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Label currently normal points using only a complete subsequent horizon."""
    labels = _binary_labels(labels)
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    future = np.zeros(len(labels), dtype=bool)
    eligible = np.zeros(len(labels), dtype=bool)
    count = max(0, len(labels) - horizon)
    if count:
        cumulative = np.concatenate(([0], np.cumsum(labels, dtype=np.int64)))
        future[:count] = cumulative[horizon + 1:] - cumulative[1:count + 1] > 0
        eligible[:count] = ~labels[:count]
    return future, eligible


def event_summary(
    labels: np.ndarray, alerts: np.ndarray, available: np.ndarray, horizon: int,
) -> dict:
    """Count events detected during the event or warned before its onset."""
    labels = _binary_labels(labels)
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    alerts = np.asarray(alerts, dtype=bool)
    available = np.asarray(available, dtype=bool)
    if alerts.shape != labels.shape or available.shape != labels.shape:
        raise ValueError("labels, alerts, and availability must have the same shape")
    starts = np.flatnonzero(labels & ~np.concatenate(([False], labels[:-1])))
    ends = np.flatnonzero(labels & ~np.concatenate((labels[1:], [False]))) + 1
    detection_delays: list[int] = []
    lead_observations: list[int] = []
    for start, end in zip(starts, ends):
        during = np.flatnonzero(alerts[start:end] & available[start:end])
        if len(during):
            detection_delays.append(int(during[0]))
        before = max(0, int(start) - horizon)
        early = np.flatnonzero(
            alerts[before:start] & available[before:start] & ~labels[before:start]
        )
        if len(early):
            lead_observations.append(int(start - (before + early[0])))
    return {
        "events": int(len(starts)),
        "detected_events": len(detection_delays),
        "early_warned_events": len(lead_observations),
        "detection_delays": detection_delays,
        "lead_observations": lead_observations,
    }


def _ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return {"auroc": None, "average_precision": None}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def paired_machine_bootstrap(
    first: np.ndarray, second: np.ndarray, iterations: int = 2000, seed: int = 0,
) -> dict:
    """Resample paired machine-level differences, not correlated time points."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if (first.ndim != 1 or first.shape != second.shape or len(first) == 0
            or not np.isfinite(first).all() or not np.isfinite(second).all()
            or not isinstance(iterations, int) or iterations < 1):
        raise ValueError("paired machine values must be finite, non-empty, and equally sized")
    differences = first - second
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(differences), size=(iterations, len(differences)))
    means = differences[samples].mean(axis=1)
    return {
        "machines": len(differences),
        "mean_difference": float(differences.mean()),
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "positive": int((differences > 0).sum()),
        "negative": int((differences < 0).sum()),
        "zero": int((differences == 0).sum()),
        "iterations": iterations,
        "seed": seed,
    }


def evaluate_score(
    values: np.ndarray, available: np.ndarray, threshold: float, labels: np.ndarray, horizon: int,
) -> dict:
    """Evaluate an already-scored, frozen detector without changing its threshold."""
    labels = _binary_labels(labels)
    values = np.asarray(values, dtype=float)
    available = np.asarray(available, dtype=bool)
    if values.shape != labels.shape or available.shape != labels.shape:
        raise ValueError("scores, availability, and labels must have the same length")
    if not np.isfinite(threshold) or not np.isfinite(values[available]).all():
        raise ValueError("threshold and available scores must be finite")
    future, eligible = upcoming_event_labels(labels, horizon)
    alerts = available & (values > threshold)
    normal = available & ~labels
    anomalous = available & labels
    early = available & eligible
    return {
        "threshold": float(threshold),
        "point": _ranking_metrics(labels[available], values[available]),
        "future_normal_only": _ranking_metrics(future[early], values[early]),
        "normal_alerts_per_1000": (
            float(1000 * (alerts & normal).sum() / normal.sum()) if normal.any() else None
        ),
        "anomaly_point_recall": (
            float((alerts & anomalous).sum() / anomalous.sum()) if anomalous.any() else None
        ),
        "events": event_summary(labels, alerts, available, horizon),
    }


def evaluate_sequence(guard: TemporalGuard, observations: np.ndarray, labels: np.ndarray, horizon: int) -> dict:
    labels = _binary_labels(labels)
    if len(labels) != len(observations):
        raise ValueError("test observations and labels must have the same length")
    scores = guard.score(observations)
    future, eligible = upcoming_event_labels(labels, horizon)
    metrics = {}
    for name in METHODS:
        values = getattr(scores, name)
        metrics[name] = evaluate_score(values, scores.available, guard.thresholds_[name], labels, horizon)
    available = scores.available
    early = available & eligible
    return {
        "available": int(available.sum()), "points": int(len(labels)),
        "point_positive_fraction": float(labels[available].mean()) if available.any() else None,
        "future_eligible_points": int(early.sum()),
        "future_positive_fraction": float(future[early].mean()) if early.any() else None,
        "methods": metrics,
    }


def _paired_summary(per_machine: dict, section: str) -> dict:
    output = {}
    for label, group, field in (
        ("point_auroc", "point", "auroc"),
        ("point_average_precision", "point", "average_precision"),
        ("future_auroc", "future_normal_only", "auroc"),
        ("normal_alerts_per_1000", None, "normal_alerts_per_1000"),
    ):
        first, second = [], []
        for entry in per_machine.values():
            methods = entry[section]["methods"]
            a, b = methods["fusion"], methods["forecast"]
            if group is not None:
                a, b = a[group], b[group]
            if a[field] is not None and b[field] is not None:
                first.append(a[field])
                second.append(b[field])
        output[label] = paired_machine_bootstrap(first, second) if first else None
    return output


def _coverage_summary(per_machine: dict, section: str) -> dict:
    entries = [entry[section] for entry in per_machine.values()]
    points = sum(entry["points"] for entry in entries)
    available = sum(entry["available"] for entry in entries)
    point_rates = [entry["point_positive_fraction"] for entry in entries
                   if entry["point_positive_fraction"] is not None]
    future_rates = [entry["future_positive_fraction"] for entry in entries
                    if entry["future_positive_fraction"] is not None]
    return {
        "points": points, "available": available,
        "available_fraction": available / points if points else None,
        "mean_machine_point_positive_fraction": float(np.mean(point_rates)) if point_rates else None,
        "mean_machine_future_positive_fraction": float(np.mean(future_rates)) if future_rates else None,
    }


def _summary(per_machine: dict, key: str) -> dict:
    output = {}
    for method in METHODS:
        rows = [entry[key]["methods"][method] for entry in per_machine.values()]
        result: dict = {}
        for metric, section, field in (
            ("point_auroc", "point", "auroc"),
            ("point_average_precision", "point", "average_precision"),
            ("future_auroc", "future_normal_only", "auroc"),
            ("future_average_precision", "future_normal_only", "average_precision"),
        ):
            values = [row[section][field] for row in rows if row[section][field] is not None]
            result[metric] = {
                "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
                "machines": len(values),
            }
        for metric in ("normal_alerts_per_1000", "anomaly_point_recall"):
            values = [row[metric] for row in rows if row[metric] is not None]
            result[metric] = {
                "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
                "machines": len(values),
            }
        events = sum(row["events"]["events"] for row in rows)
        detected = sum(row["events"]["detected_events"] for row in rows)
        warned = sum(row["events"]["early_warned_events"] for row in rows)
        delays = [delay for row in rows for delay in row["events"]["detection_delays"]]
        leads = [lead for row in rows for lead in row["events"]["lead_observations"]]
        result["events"] = {
            "total": events, "detected": detected, "early_warned": warned,
            "detection_recall": detected / events if events else None,
            "early_warning_recall": warned / events if events else None,
            "median_detection_delay_observations": float(np.median(delays)) if delays else None,
            "median_lead_observations": float(np.median(leads)) if leads else None,
        }
        output[method] = result
    return output


def run_benchmark(data: Path, machines: list[str], horizon: int = 50, seed: int = 0) -> dict:
    started = time.monotonic()
    per_machine = {}
    for i, machine in enumerate(machines):
        train = np.loadtxt(data / "train" / f"{machine}.txt", delimiter=",")
        test = np.loadtxt(data / "test" / f"{machine}.txt", delimiter=",")
        labels = np.loadtxt(data / "test_label" / f"{machine}.txt", delimiter=",")
        split = int(len(train) * 0.7)
        guard = TemporalGuard().fit(train[:split], train[split:])
        clean = evaluate_sequence(guard, test, labels, horizon)
        rng = np.random.default_rng(seed + i)
        missing = test.copy()
        count = max(1, int(round(len(test) * 0.01)))
        rows = rng.choice(len(test), size=min(count, len(test)), replace=False)
        cols = rng.integers(0, test.shape[1], size=len(rows))
        missing[rows, cols] = np.nan
        stressed = evaluate_sequence(guard, missing, labels, horizon)
        per_machine[machine] = {
            "train_rows": int(split), "calibration_rows": int(len(train) - split),
            "clean": clean, "missing_1pct_rows": stressed,
        }
        print(f"{i + 1}/{len(machines)} {machine}: evaluated {len(test)} test points", flush=True)
    return {
        "protocol": {
            "dataset": "SMD official per-machine train/test; local copy",
            "fit_fraction_of_official_train": 0.7,
            "calibration_fraction_of_official_train": 0.3,
            "ridge": 0.1, "top_sensor_fraction": 0.2,
            "normalization_quantile": 0.95, "threshold_quantile": 0.995,
            "horizon_observations": horizon, "missing_row_fraction": 0.01,
            "seed": seed, "test_labels_used_for_selection": False,
            "point_adjustment": False,
            "caution": "Detection at current timestamp; future labels are retrospective evaluation only.",
        },
        "machine_count": len(per_machine),
        "clean_summary": _summary(per_machine, "clean"),
        "missing_summary": _summary(per_machine, "missing_1pct_rows"),
        "clean_coverage_and_prevalence": _coverage_summary(per_machine, "clean"),
        "missing_coverage_and_prevalence": _coverage_summary(per_machine, "missing_1pct_rows"),
        "clean_paired_fusion_minus_forecast": _paired_summary(per_machine, "clean"),
        "per_machine": per_machine,
        "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/omni/ServerMachineDataset")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/temporal_guard_smd/results.json")
    parser.add_argument("--machines", nargs="+", help="Explicit machine names; omit to evaluate all")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    available = sorted(path.stem for path in (args.data / "train").glob("*.txt"))
    machines = sorted(args.machines) if args.machines else available
    if not machines or any(name not in available for name in machines) or len(set(machines)) != len(machines):
        parser.error("no machines found, unknown machine specified, or duplicate machine names")
    with threadpool_limits(limits=2):
        report = run_benchmark(args.data, machines, args.horizon, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved aggregate and per-machine results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
