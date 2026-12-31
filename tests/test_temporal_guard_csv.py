"""Exercise the documented CSV workflow with real local files."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "temporal_guard_csv.py"


def _write_csv(path: Path, values: np.ndarray, header: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(values)


def test_csv_workflow_produces_alert_unknown_and_never_overwrites(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    reference = rng.normal(size=(400, 2))
    calibration = rng.normal(size=(200, 2))
    current = rng.normal(size=(30, 2))
    current[10, 1] = np.nan
    current[20, 0] = 50
    ref_path, cal_path = tmp_path / "ref.csv", tmp_path / "cal.csv"
    input_path, output_path = tmp_path / "sensor.csv", tmp_path / "output.csv"
    for path, array in ((ref_path, reference), (cal_path, calibration), (input_path, current)):
        _write_csv(path, array, ("temperature", "vibration"))
    command = [sys.executable, str(SCRIPT), "--reference", str(ref_path), "--calibration",
               str(cal_path), "--input", str(input_path), "--output", str(output_path), "--header"]

    first = subprocess.run(command, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 30
    assert rows[0]["status"] == rows[10]["status"] == rows[11]["status"] == "unknown"
    assert rows[12]["status"] != "unknown"
    assert rows[20]["status"] == "alert"
    assert rows[20]["largest_residual_sensor"] == "temperature"
    before = output_path.read_bytes()
    second = subprocess.run(command, capture_output=True, text=True, check=False)
    assert second.returncode != 0
    assert output_path.read_bytes() == before


def test_csv_commissioning_reports_warmup_unknown_and_detects_spike(tmp_path: Path) -> None:
    import json

    rng = np.random.default_rng(7)
    reference = rng.normal(size=(400, 2))
    calibration = rng.normal(size=(200, 2))
    current = rng.normal(size=(300, 2))
    current[250, 0] = 50
    ref_path, cal_path = tmp_path / "ref.csv", tmp_path / "cal.csv"
    input_path, output_path = tmp_path / "sensor.csv", tmp_path / "output.csv"
    for path, array in ((ref_path, reference), (cal_path, calibration), (input_path, current)):
        _write_csv(path, array, ("temperature", "vibration"))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--reference", str(ref_path), "--calibration",
         str(cal_path), "--input", str(input_path), "--output", str(output_path), "--header",
         "--commission-points", "50"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["threshold_source"] == "input_commission"
    assert summary["commission_points"] == 50
    assert summary["threshold"] is not None
    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["status"] == rows[50]["status"] == "unknown"
    assert rows[51]["status"] != "unknown"
    assert rows[250]["status"] == "alert"


def test_csv_workflow_rejects_reordered_sensor_headers(tmp_path: Path) -> None:
    data = np.arange(40, dtype=float).reshape(20, 2)
    ref_path, cal_path = tmp_path / "ref.csv", tmp_path / "cal.csv"
    input_path, output_path = tmp_path / "sensor.csv", tmp_path / "output.csv"
    _write_csv(ref_path, data, ("temperature", "vibration"))
    _write_csv(cal_path, data, ("temperature", "vibration"))
    _write_csv(input_path, data, ("vibration", "temperature"))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--reference", str(ref_path), "--calibration",
         str(cal_path), "--input", str(input_path), "--output", str(output_path), "--header"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "header" in result.stderr.lower()
    assert not output_path.exists()


def test_csv_output_neutralizes_formula_like_sensor_names(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    reference = rng.normal(size=(200, 2))
    calibration = rng.normal(size=(100, 2))
    current = rng.normal(size=(5, 2))
    current[3, 0] = 100
    ref_path, cal_path = tmp_path / "ref.csv", tmp_path / "cal.csv"
    input_path, output_path = tmp_path / "sensor.csv", tmp_path / "output.csv"
    for path, array in ((ref_path, reference), (cal_path, calibration), (input_path, current)):
        _write_csv(path, array, ("=1+1", "vibration"))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--reference", str(ref_path), "--calibration",
         str(cal_path), "--input", str(input_path), "--output", str(output_path), "--header"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[3]["largest_residual_sensor"] == "'=1+1"
