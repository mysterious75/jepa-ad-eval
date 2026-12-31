"""Fit TemporalGuard from reference/calibration CSVs and score a sensor CSV.

Each file must contain numeric sensor columns in the same order. With --header,
the column names must match exactly. Blank or non-finite input readings are
reported as unknown; reference and calibration readings must be finite.

With --commission-points N, the first N available input points are assumed
normal and used to set the alert threshold for that run (reported unknown);
this helps when the run starts in a different operating regime than the
reference. Only use it when the start of the input really is normal.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.commissioned_guard import CommissionedGuard  # noqa: E402
from src.detectors.temporal_guard import TemporalGuard  # noqa: E402


def read_sensor_csv(path: Path, has_header: bool) -> tuple[np.ndarray, list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None) if has_header else None
        if has_header:
            if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
                raise ValueError(f"{path}: header must contain unique, non-empty sensor names")
        width = len(header) if header else None
        rows: list[list[float]] = []
        for line, row in enumerate(reader, start=2 if has_header else 1):
            if width is None:
                width = len(row)
            if not row or len(row) != width:
                raise ValueError(f"{path}: inconsistent sensor column count at line {line}")
            try:
                rows.append([float(value) if value.strip() else np.nan for value in row])
            except ValueError as exc:
                raise ValueError(f"{path}: sensor values must be numeric at line {line}") from exc
        if not rows or not width:
            raise ValueError(f"{path}: no sensor rows found")
    names = header if header else [f"sensor_{i}" for i in range(width)]
    return np.asarray(rows, dtype=float), names


def _spreadsheet_safe(text: str) -> str:
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def run(
    reference: Path, calibration: Path, input_path: Path, output: Path, header: bool,
    commission_points: int = 0,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not isinstance(commission_points, int) or commission_points < 0:
        raise ValueError("commission_points must be a non-negative integer")
    train, train_names = read_sensor_csv(reference, header)
    cal, cal_names = read_sensor_csv(calibration, header)
    observations, input_names = read_sensor_csv(input_path, header)
    if train_names != cal_names or train_names != input_names:
        raise ValueError("sensor column headers/order must match across all three CSVs")
    guard = TemporalGuard().fit(train, cal)
    if commission_points > 0:
        commissioned = CommissionedGuard(guard, commission_points=commission_points)
        result = commissioned.score(observations)
        threshold_value = commissioned.last_threshold_
        threshold_source = "input_commission"
    else:
        result = guard.score(observations)
        threshold_value = float(guard.thresholds_["fusion"])
        threshold_source = "calibration"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "status", "score", "largest_residual_sensor"])
        for i in range(len(observations)):
            writer.writerow([
                i, result.status[i],
                f"{result.fusion[i]:.10g}" if result.available[i] else "",
                _spreadsheet_safe(input_names[result.top_sensor[i]]) if result.available[i] else "",
            ])
    return {
        "rows": len(observations),
        "normal": int((result.status == "normal").sum()),
        "alert": int((result.status == "alert").sum()),
        "unknown": int((result.status == "unknown").sum()),
        "threshold": threshold_value,
        "threshold_source": threshold_source,
        "commission_points": commission_points,
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Earlier normal-reference CSV")
    parser.add_argument("--calibration", type=Path, required=True, help="Later reference CSV for threshold calibration")
    parser.add_argument("--input", type=Path, required=True, help="New sensor CSV to score")
    parser.add_argument("--output", type=Path, required=True, help="New output CSV (must not already exist)")
    parser.add_argument("--header", action="store_true", help="All three files have matching sensor-name headers")
    parser.add_argument("--commission-points", type=int, default=0,
                        help="Assume the first N available input points are normal and commission the threshold from them (0 = use calibration threshold)")
    args = parser.parse_args()
    try:
        summary = run(args.reference, args.calibration, args.input, args.output, args.header,
                      commission_points=args.commission_points)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
