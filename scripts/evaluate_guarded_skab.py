"""Compare frozen score policies on the local, chronologically split SKAB runs.

The IBM comparator is the pinned upstream scalar-score wrapper, not its full
forecasting pipeline. No test labels are passed to scoring or adaptation.
The script writes local aggregates only and refuses to overwrite prior output.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.guarded_recalibration import ContextSupportGate, GuardedQuantile  # noqa: E402
from src.detectors.temporal_guard import TemporalGuard  # noqa: E402

SKAB_REVISION = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
IBM_REVISION = "4033eaee2c5548016bdb7b19f4ab60e4e0971532"
SENSORS = (
    "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
    "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS",
)
CONTEXT = ("Current", "Voltage")
POLICIES = ("fixed", "w1", "guarded")
CALIBRATION_SIZE = 1000
QUANTILE = 0.995
FALSE_ALARM = 0.005


def valid_score_mask(timestamps, available, scores) -> np.ndarray:
    """Omit the first point, missing scores and the first point after a gap."""
    dates = pd.to_datetime(timestamps, errors="coerce")
    available = np.asarray(available, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or len(scores) == 0 or available.shape != scores.shape
            or len(dates) != len(scores) or np.asarray(pd.isna(dates)).any()):
        raise ValueError("timestamps, availability and scores must be valid and aligned")
    differences = np.diff(np.asarray(dates, dtype="datetime64[ns]")) / np.timedelta64(1, "s")
    if np.any(differences <= 0):
        raise ValueError("timestamps must be strictly increasing")
    time_ok = np.r_[False, differences <= 2.0]
    return available & np.isfinite(scores) & time_ok


def _p_values(wrapper, scores: np.ndarray) -> np.ndarray:
    result = np.asarray(wrapper.predict(np.asarray(scores, dtype=float)), dtype=float)
    if (result.shape != scores.shape or not np.isfinite(result).all()
            or np.any((result < 0) | (result > 1))):
        raise ValueError("W1 wrapper returned invalid p-values")
    return result


def check_w1_causality(factory, calibration: np.ndarray) -> None:
    """Check future-prefix invariance and batch/pointwise agreement."""
    calibration = np.asarray(calibration, dtype=float)
    if calibration.ndim != 1 or len(calibration) < 24 or not np.isfinite(calibration).all():
        raise ValueError("causality check requires at least 24 finite calibration scores")
    prefix = calibration[-24:].copy()

    def fitted():
        wrapper = factory()
        wrapper.fit(calibration.copy())
        return wrapper

    positive = _p_values(fitted(), np.r_[prefix, 1e12, 1e12])[:len(prefix)]
    negative = _p_values(fitted(), np.r_[prefix, -1e12, -1e12])[:len(prefix)]
    if not np.allclose(positive, negative, rtol=0, atol=1e-12):
        raise ValueError("W1 predictions depend on future scores")
    wrapper = fitted()
    streamed = np.array([_p_values(wrapper, np.array([value]))[0] for value in prefix])
    if not np.allclose(positive, streamed, rtol=0, atol=1e-12):
        raise ValueError("W1 batch and sequential predictions do not agree")


def score_policies(scores, available, context_supported, calibration, wrapper):
    """Apply already-fitted policies without receiving evaluation labels."""
    scores = np.asarray(scores, dtype=float)
    available = np.asarray(available, dtype=bool)
    context_supported = np.asarray(context_supported, dtype=bool)
    calibration = np.asarray(calibration, dtype=float)
    if (scores.ndim != 1 or available.shape != scores.shape
            or context_supported.shape != scores.shape or calibration.ndim != 1
            or len(calibration) < 2 or not np.isfinite(calibration).all()
            or not np.isfinite(scores[available]).all()):
        raise ValueError("scores, availability, support and calibration must be valid")
    statuses = {name: np.full(len(scores), "unknown", dtype="<U7") for name in POLICIES}
    threshold = float(np.quantile(calibration, QUANTILE, method="higher"))
    statuses["fixed"][available] = np.where(scores[available] > threshold, "alert", "normal")
    if available.any():
        p_values = _p_values(wrapper, scores[available])
        statuses["w1"][available] = np.where(p_values < FALSE_ALARM, "alert", "normal")
    calibrator = GuardedQuantile(calibration, quantile=QUANTILE, window_size=len(calibration))
    updated = np.zeros(len(scores), dtype=bool)
    for index in np.flatnonzero(available):
        decision = calibrator.step(scores[index], context_supported=context_supported[index])
        statuses["guarded"][index] = decision.status
        updated[index] = decision.updated
    return statuses, updated


def evaluate_statuses(labels, statuses) -> dict:
    """Score alert, normal and unknown separately, including unknowns in denominators."""
    labels = np.asarray(labels)
    statuses = np.asarray(statuses)
    if (labels.ndim != 1 or len(labels) == 0 or statuses.shape != labels.shape
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError("labels and statuses must be aligned, nonempty and binary-labelled")
    if not np.isin(statuses, ["normal", "alert", "unknown"]).all():
        raise ValueError("status must be normal, alert or unknown")
    anomaly = labels.astype(bool)
    alert = statuses == "alert"
    unknown = statuses == "unknown"
    starts = np.flatnonzero(anomaly & ~np.r_[False, anomaly[:-1]])
    ends = np.flatnonzero(anomaly & ~np.r_[anomaly[1:], False]) + 1
    delays = []
    events_with_unknown = events_entirely_unknown = events_triaged = 0
    for start, end in zip(starts, ends):
        alert_indices = np.flatnonzero(alert[start:end])
        if len(alert_indices):
            delays.append(int(alert_indices[0]))
        events_with_unknown += int(unknown[start:end].any())
        events_entirely_unknown += int(unknown[start:end].all())
        events_triaged += int((alert[start:end] | unknown[start:end]).any())
    result = {
        "points": int(len(labels)),
        "normal_points": int((~anomaly).sum()),
        "anomaly_points": int(anomaly.sum()),
        "normal_alert_points": int((alert & ~anomaly).sum()),
        "anomaly_alert_points": int((alert & anomaly).sum()),
        "unknown_points": int(unknown.sum()),
        "unknown_normal_points": int((unknown & ~anomaly).sum()),
        "unknown_anomaly_points": int((unknown & anomaly).sum()),
        "events": int(len(starts)),
        "events_alerted": len(delays),
        "events_with_unknown": events_with_unknown,
        "events_entirely_unknown": events_entirely_unknown,
        "events_alert_or_unknown": events_triaged,
        "detection_delays_observations": delays,
    }
    return _derive_metrics(result)


def _derive_metrics(result: dict) -> dict:
    result["normal_alerts_per_1000"] = (
        1000 * result["normal_alert_points"] / result["normal_points"] if result["normal_points"] else None
    )
    result["anomaly_point_recall"] = (
        result["anomaly_alert_points"] / result["anomaly_points"] if result["anomaly_points"] else None
    )
    result["event_alert_recall"] = result["events_alerted"] / result["events"] if result["events"] else None
    result["scored_fraction"] = 1 - result["unknown_points"] / result["points"] if result["points"] else None
    delays = result["detection_delays_observations"]
    result["median_detection_delay_observations"] = float(np.median(delays)) if delays else None
    return result


def summarize_runs(runs: list[dict]) -> dict:
    """Pool counts without merging event boundaries across separate runs."""
    if not runs:
        raise ValueError("at least one run is required")
    count_keys = (
        "points", "normal_points", "anomaly_points", "normal_alert_points",
        "anomaly_alert_points", "unknown_points", "unknown_normal_points",
        "unknown_anomaly_points", "events", "events_alerted", "events_with_unknown",
        "events_entirely_unknown", "events_alert_or_unknown",
    )
    result = {key: sum(run[key] for run in runs) for key in count_keys}
    result["runs"] = len(runs)
    result["detection_delays_observations"] = [
        delay for run in runs for delay in run["detection_delays_observations"]
    ]
    return _derive_metrics(result)


def _verify_checkout(path: Path, expected_revision: str) -> str:
    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(path), *arguments], capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()

    revision = git("rev-parse", "HEAD")
    if revision != expected_revision or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{path} must be a clean tracked checkout at {expected_revision}")
    return revision


def _w1_factory(checkout: Path):
    _verify_checkout(checkout, IBM_REVISION)
    sys.path.insert(0, str(checkout.resolve()))
    module = importlib.import_module("tsfm_public.toolkit.conformal")
    if not Path(module.__file__).resolve().is_relative_to(checkout.resolve()):
        raise ValueError("imported W1 module is not from the pinned checkout")

    def make():
        return module.AdaptiveWeightedConformalScoreWrapper(
            false_alarm=FALSE_ALARM, window_size=CALIBRATION_SIZE, weighting="uniform",
            weighting_params={
                "n_batch_update": 10, "conformal_weights_update": False, "stride": 1,
                "lr": 0.001, "epochs": 1, "prior_past_weights_value": "proximity",
            },
        )

    return make


def _read_frame(path: Path, labelled: bool) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    expected = {"datetime", *SENSORS} | ({"anomaly", "changepoint"} if labelled else set())
    if frame.empty or not frame.columns.is_unique or set(frame.columns) != expected:
        raise ValueError(f"unexpected SKAB columns or empty file: {path}")
    values = frame[list(SENSORS)].to_numpy(dtype=float)
    if not labelled and not np.isfinite(values).all():
        raise ValueError(f"non-finite reference sensor values: {path}")
    valid_score_mask(frame["datetime"], np.ones(len(frame), dtype=bool), np.zeros(len(frame)))
    if labelled and not np.isin(frame["anomaly"].to_numpy(), [0, 1]).all():
        raise ValueError(f"invalid anomaly labels: {path}")
    return frame


def _load_data(checkout: Path):
    _verify_checkout(checkout, SKAB_REVISION)
    data = checkout / "data"
    reference = _read_frame(data / "anomaly-free" / "anomaly-free.csv", labelled=False)
    reference_dates = pd.to_datetime(reference["datetime"])
    if np.any(reference_dates.diff().dt.total_seconds().dropna() > 2):
        raise ValueError("reference contains an unexpected gap over two seconds")
    runs = {}
    for group, expected in (("valve1", 16), ("valve2", 4)):
        paths = sorted((data / group).glob("*.csv"))
        if len(paths) != expected:
            raise ValueError(f"expected {expected} {group} runs")
        runs[group] = {path.name: _read_frame(path, labelled=True) for path in paths}
        for name, frame in runs[group].items():
            if pd.Timestamp(frame["datetime"].iloc[0]) <= reference_dates.iloc[-1]:
                raise ValueError(f"reference overlaps or follows {group}/{name}")
    last_first_group = max(pd.Timestamp(frame["datetime"].iloc[-1]) for frame in runs["valve1"].values())
    first_second_group = min(pd.Timestamp(frame["datetime"].iloc[0]) for frame in runs["valve2"].values())
    if last_first_group >= first_second_group:
        raise ValueError("valve1 must end before valve2 starts")
    return reference, runs


def run_comparison(skab: Path, w1_factory) -> dict:
    started = time.monotonic()
    reference, runs = _load_data(skab)
    split = int(len(reference) * 0.7)
    fit_frame, calibration_frame = reference.iloc[:split], reference.iloc[split:]
    model = TemporalGuard().fit(
        fit_frame[list(SENSORS)].to_numpy(dtype=float),
        calibration_frame[list(SENSORS)].to_numpy(dtype=float),
    )
    calibration_results = model.score(calibration_frame[list(SENSORS)].to_numpy(dtype=float))
    mask = valid_score_mask(calibration_frame["datetime"], calibration_results.available, calibration_results.forecast)
    indices = np.flatnonzero(mask)[-CALIBRATION_SIZE:]
    if len(indices) != CALIBRATION_SIZE:
        raise ValueError("insufficient available calibration scores")
    calibration = calibration_results.forecast[indices]
    gate = ContextSupportGate().fit(
        fit_frame[list(CONTEXT)].to_numpy(dtype=float),
        calibration_frame.iloc[indices][list(CONTEXT)].to_numpy(dtype=float),
    )
    check_w1_causality(w1_factory, calibration)
    groups = {}
    for group, group_runs in runs.items():
        per_run = {}
        for name, frame in group_runs.items():
            observations = frame[list(SENSORS)].to_numpy(dtype=float)
            scores = model.score(observations)
            available = valid_score_mask(frame["datetime"], scores.available, scores.forecast)
            supported, _, _ = gate.evaluate(frame[list(CONTEXT)].to_numpy(dtype=float))
            wrapper = w1_factory()
            wrapper.fit(calibration.copy())
            statuses, updates = score_policies(scores.forecast, available, supported, calibration, wrapper)
            labels = frame["anomaly"].to_numpy()
            per_run[name] = {policy: evaluate_statuses(labels, statuses[policy]) for policy in POLICIES}
            per_run[name]["guarded"]["updates"] = int(updates.sum())
            per_run[name]["guarded"]["labelled_anomaly_updates"] = int((updates & (labels == 1)).sum())
            print(f"{group}/{name}: evaluated {len(frame)} recorded observations", flush=True)
        summary = {policy: summarize_runs([entry[policy] for entry in per_run.values()]) for policy in POLICIES}
        summary["guarded"]["updates"] = sum(entry["guarded"]["updates"] for entry in per_run.values())
        summary["guarded"]["labelled_anomaly_updates"] = sum(
            entry["guarded"]["labelled_anomaly_updates"] for entry in per_run.values()
        )
        groups[group] = {"summary": summary, "per_run": per_run}
    return {
        "protocol": {
            "skab_revision": SKAB_REVISION, "ibm_revision": IBM_REVISION,
            "fit_rows": len(fit_frame), "calibration_rows": len(calibration_frame),
            "calibration_scores": len(calibration), "threshold_quantile": QUANTILE,
            "fixed_threshold": float(np.quantile(calibration, QUANTILE, method="higher")),
            "context_columns": list(CONTEXT), "context_cutoff_mean_5nn_distance": gate.threshold_,
            "w1_false_alarm": FALSE_ALARM, "w1_batch": 10, "w1_stride": 1,
            "w1_epochs": 1, "w1_learning_rate": 0.001,
            "w1_prefix_and_streaming_check": "passed",
            "gap_rule": "first observation after a gap over two seconds is unknown; no update",
            "metrics_unit": "recorded observations, not guaranteed seconds",
            "test_labels_used_for_selection": False,
            "caveat": "One lab testbed, four held-out valve2 events; unknown is not a correct detection.",
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "torch")},
        },
        "groups": groups,
        "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skab", type=Path, default=ROOT / "data/raw/skab")
    parser.add_argument("--ibm-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/skab_guarded/results.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    factory = _w1_factory(args.ibm_checkout)
    import torch
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        report = run_comparison(args.skab, factory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved local aggregate and per-run metrics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
