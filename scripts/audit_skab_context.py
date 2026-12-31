"""Audit local SKAB labels and schema without inferring operating regimes.

The anomaly-free file is reported as unlabelled when its label columns are
absent. A measured sensor such as Current is not treated as a ground-truth
operating-condition label. No raw rows or per-window results are exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("anomaly", "changepoint")
CONDITION_LABEL_NAMES = {
    "mode", "regime", "operating_mode", "operating_condition", "load_setting", "speed_setting"
}


def _label_summary(frame: pd.DataFrame, name: str) -> dict | None:
    if name not in frame.columns:
        return None
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, [0.0, 1.0]).all():
        raise ValueError(f"{name} must contain only finite binary labels")
    positive = values.astype(bool)
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    return {
        "positive_rows": int(positive.sum()),
        "events": int(len(starts)),
        "first_positive_index": int(starts[0]) if len(starts) else None,
        "normal_prefix_rows": int(starts[0]) if len(starts) else int(len(values)),
    }


def summarize_frame(frame: pd.DataFrame) -> dict:
    """Describe one frame without treating observed sensor values as labels."""
    if frame.empty or "datetime" not in frame.columns or not frame.columns.is_unique:
        raise ValueError("nonempty data with one datetime column is required")
    condition_labels = [name for name in frame.columns if name.strip().lower() in CONDITION_LABEL_NAMES]
    sensors = [name for name in frame.columns
               if name != "datetime" and name not in LABELS and name not in condition_labels]
    if not sensors:
        raise ValueError("at least one sensor column is required")
    numeric = frame[sensors].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    timestamps = pd.to_datetime(frame["datetime"], errors="coerce")
    differences = timestamps.diff().dt.total_seconds()
    finite_differences = differences.dropna()
    earliest = timestamps.min()
    latest = timestamps.max()
    return {
        "rows": int(len(frame)),
        "sensor_columns": sensors,
        "condition_label_columns": condition_labels,
        "nonfinite_sensor_values": int((~np.isfinite(numeric)).sum()),
        "missing_or_invalid_timestamps": int(timestamps.isna().sum()),
        "first_timestamp": earliest.isoformat() if not pd.isna(earliest) else None,
        "last_timestamp": latest.isoformat() if not pd.isna(latest) else None,
        "duplicate_timestamps": int((differences == 0).sum()),
        "backward_timestamps": int((differences < 0).sum()),
        "gaps_over_two_seconds": int((differences > 2).sum()),
        "max_gap_seconds": float(finite_differences.max()) if len(finite_differences) else None,
        "anomaly": _label_summary(frame, "anomaly"),
        "changepoint": _label_summary(frame, "changepoint"),
    }


def reference_overlap(reference: pd.DataFrame, run: pd.DataFrame) -> dict:
    """Count shared timestamps and identical sensor rows without exporting them."""
    sensors = [name for name in reference.columns if name != "datetime" and name not in LABELS
               and name.strip().lower() not in CONDITION_LABEL_NAMES]
    if not sensors or any(name not in run.columns for name in sensors):
        raise ValueError("reference and run must share sensor columns")
    left = reference[["datetime", *sensors]].copy()
    right_columns = ["datetime", *sensors] + (["anomaly"] if "anomaly" in run.columns else [])
    right = run[right_columns].copy()
    left["datetime"] = pd.to_datetime(left["datetime"], errors="coerce")
    right["datetime"] = pd.to_datetime(right["datetime"], errors="coerce")
    left = left.dropna(subset=["datetime"])
    right = right.dropna(subset=["datetime"])
    joined = left.merge(right, on="datetime", how="inner", suffixes=("_reference", "_run"), validate="one_to_one")
    if len(joined):
        ref_values = joined[[f"{name}_reference" for name in sensors]].apply(pd.to_numeric, errors="coerce").to_numpy()
        run_values = joined[[f"{name}_run" for name in sensors]].apply(pd.to_numeric, errors="coerce").to_numpy()
        matches = np.isfinite(ref_values).all(axis=1) & np.isfinite(run_values).all(axis=1) & (ref_values == run_values).all(axis=1)
    else:
        matches = np.zeros(0, dtype=bool)
    anomalous = joined["anomaly"].to_numpy() == 1 if "anomaly" in joined else None
    return {
        "overlapping_timestamps": int(len(joined)),
        "matching_sensor_rows": int(matches.sum()),
        "overlapping_anomaly_rows": int(anomalous.sum()) if anomalous is not None else None,
        "matching_anomaly_rows": int((matches & anomalous).sum()) if anomalous is not None else None,
    }


def audit_dataset(data_root: Path) -> dict:
    """Summarize the local reference and the three documented run categories."""
    data_root = Path(data_root)
    reference_path = data_root / "anomaly-free" / "anomaly-free.csv"
    reference_frame = pd.read_csv(reference_path, sep=";")
    reference = summarize_frame(reference_frame)
    categories = {}
    runs_not_after_reference = []
    found_condition_labels = bool(reference["condition_label_columns"])
    for category in ("valve1", "valve2", "other"):
        paths = sorted((data_root / category).glob("*.csv"))
        if not paths:
            raise ValueError(f"no CSV runs found in {category}")
        records = {}
        for path in paths:
            frame = pd.read_csv(path, sep=";")
            result = summarize_frame(frame)
            found_condition_labels |= bool(result["condition_label_columns"])
            if (reference["last_timestamp"] is None or result["first_timestamp"] is None
                    or pd.Timestamp(result["first_timestamp"]) <= pd.Timestamp(reference["last_timestamp"])):
                runs_not_after_reference.append(f"{category}/{path.name}")
                result["reference_overlap"] = reference_overlap(reference_frame, frame)
            records[path.name] = result
        entries = list(records.values())
        anomaly_entries = [entry["anomaly"] for entry in entries if entry["anomaly"] is not None]
        first_times = [entry["first_timestamp"] for entry in entries if entry["first_timestamp"] is not None]
        last_times = [entry["last_timestamp"] for entry in entries if entry["last_timestamp"] is not None]
        categories[category] = {
            "runs": len(records),
            "first_timestamp": min(first_times) if first_times else None,
            "last_timestamp": max(last_times) if last_times else None,
            "anomaly_events": sum(entry["events"] for entry in anomaly_entries),
            "missing_anomaly_labels": len(records) - len(anomaly_entries),
            "runs_without_labelled_anomalies": sum(entry["positive_rows"] == 0 for entry in anomaly_entries),
            "nonfinite_sensor_values": sum(entry["nonfinite_sensor_values"] for entry in entries),
            "invalid_timestamps": sum(entry["missing_or_invalid_timestamps"] for entry in entries),
            "backward_timestamps": sum(entry["backward_timestamps"] for entry in entries),
            "gaps_over_two_seconds": sum(entry["gaps_over_two_seconds"] for entry in entries),
            "files": records,
        }
    return {
        "dataset": "local SKAB",
        "reference": reference,
        "categories": categories,
        "fault_run_count": sum(group["runs"] for group in categories.values()),
        "explicit_condition_labels_found": found_condition_labels,
        "runs_not_after_reference": runs_not_after_reference,
        "condition_label_search_names": sorted(CONDITION_LABEL_NAMES),
        "caveat": "No listed field is not proof that normal operating changes are absent; sensor readings are not ground-truth mode labels.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/skab/data")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/skab_context_audit/results.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior audit: {args.output}")
    report = audit_dataset(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Audited {report['fault_run_count']} runs; summary saved to {args.output}")


if __name__ == "__main__":
    main()
