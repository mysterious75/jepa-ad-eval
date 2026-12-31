"""Post-hoc past-pair kNN comparator for the TemporalGuard SMD evaluation.

The baseline was added after the initial four-method experiment. It receives
the same current and preceding points, uses the same chronological split, and
selects no parameters or thresholds using test labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.temporal_guard_smd import evaluate_score, paired_machine_bootstrap  # noqa: E402
from src.detectors.temporal_guard import _array_2d, _center_scale  # noqa: E402


class PastPairKNN:
    """Frozen kNN reference on [previous, current] normalized observations."""

    def __init__(self, bank_size: int = 512, neighbors: int = 5, seed: int = 0) -> None:
        if bank_size < 1 or neighbors < 1:
            raise ValueError("bank_size and neighbors must be positive")
        self.bank_size = bank_size
        self.neighbors = neighbors
        self.seed = seed
        self._fitted = False

    def fit(self, reference: np.ndarray, calibration: np.ndarray) -> "PastPairKNN":
        reference = _array_2d(reference, "reference", min_rows=3)
        calibration = _array_2d(calibration, "calibration", min_rows=2)
        if reference.shape[1] != calibration.shape[1]:
            raise ValueError("reference and calibration feature counts must match")
        if not np.isfinite(reference).all() or not np.isfinite(calibration).all():
            raise ValueError("reference and calibration must contain only finite values")
        self.n_features_ = reference.shape[1]
        self.center_, self.scale_ = _center_scale(reference)
        values = (reference - self.center_) / self.scale_
        pairs = np.concatenate((values[:-1], values[1:]), axis=1)
        rng = np.random.default_rng(self.seed)
        self.bank_count_ = min(self.bank_size, len(pairs))
        indices = rng.choice(len(pairs), self.bank_count_, replace=False)
        self.model_ = NearestNeighbors(n_neighbors=min(self.neighbors, self.bank_count_), algorithm="brute")
        self.model_.fit(pairs[indices])
        self._fitted = True
        scores, available = self.score(calibration)
        self.threshold_ = float(np.quantile(scores[available], 0.995, method="higher"))
        return self

    def score(self, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("fit must be called before scoring")
        observations = _array_2d(observations, "observations")
        if observations.shape[1] != self.n_features_:
            raise ValueError("observation feature count differs from fitted model")
        available = np.zeros(len(observations), dtype=bool)
        if len(observations) > 1:
            finite = np.isfinite(observations).all(axis=1)
            available[1:] = finite[1:] & finite[:-1]
        indices = np.flatnonzero(available)
        scores = np.full(len(observations), np.nan)
        for start in range(0, len(indices), 2048):
            part = indices[start:start + 2048]
            previous = (observations[part - 1] - self.center_) / self.scale_
            current = (observations[part] - self.center_) / self.scale_
            pairs = np.concatenate((previous, current), axis=1)
            distances, _ = self.model_.kneighbors(pairs)
            scores[part] = distances.mean(axis=1)
        return scores, available


def _summarize(rows: dict) -> dict:
    result = {}
    for name, group, field in (
        ("point_auroc", "point", "auroc"),
        ("point_average_precision", "point", "average_precision"),
        ("future_auroc", "future_normal_only", "auroc"),
        ("future_average_precision", "future_normal_only", "average_precision"),
        ("normal_alerts_per_1000", None, "normal_alerts_per_1000"),
        ("anomaly_point_recall", None, "anomaly_point_recall"),
    ):
        values = []
        for row in rows.values():
            item = row[group] if group else row
            if item[field] is not None:
                values.append(item[field])
        result[name] = {"mean": float(np.mean(values)) if values else None,
                        "median": float(np.median(values)) if values else None,
                        "machines": len(values)}
    events = sum(row["events"]["events"] for row in rows.values())
    detected = sum(row["events"]["detected_events"] for row in rows.values())
    early = sum(row["events"]["early_warned_events"] for row in rows.values())
    result["events"] = {"total": events, "detected": detected, "early_warned": early,
                        "detection_recall": detected / events if events else None,
                        "early_warning_recall": early / events if events else None}
    return result


def run_comparison(data: Path, prior: dict, horizon: int = 50, seed: int = 0) -> dict:
    if (prior["protocol"]["fit_fraction_of_official_train"] != 0.7
            or prior["protocol"]["horizon_observations"] != horizon
            or prior["protocol"]["seed"] != seed):
        raise ValueError("prior TemporalGuard result does not match the comparison protocol")
    started = time.monotonic()
    rows = {}
    for i, machine in enumerate(sorted(prior["per_machine"])):
        train = np.loadtxt(data / "train" / f"{machine}.txt", delimiter=",")
        test = np.loadtxt(data / "test" / f"{machine}.txt", delimiter=",")
        labels = np.loadtxt(data / "test_label" / f"{machine}.txt", delimiter=",")
        split = int(len(train) * 0.7)
        knn = PastPairKNN(seed=seed + i).fit(train[:split], train[split:])
        scores, available = knn.score(test)
        if int(available.sum()) != prior["per_machine"][machine]["clean"]["available"]:
            raise ValueError(f"{machine}: kNN and stored TemporalGuard scored different timestamps")
        rows[machine] = evaluate_score(scores, available, knn.threshold_, labels, horizon)
        print(f"{i + 1}/{len(prior['per_machine'])} {machine}: kNN evaluated", flush=True)
    paired = {}
    for metric, group, field in (
        ("point_auroc", "point", "auroc"),
        ("point_average_precision", "point", "average_precision"),
        ("future_auroc", "future_normal_only", "auroc"),
        ("normal_alerts_per_1000", None, "normal_alerts_per_1000"),
    ):
        fusion, baseline = [], []
        for machine, row in rows.items():
            f = prior["per_machine"][machine]["clean"]["methods"]["fusion"]
            k = row
            if group:
                f, k = f[group], k[group]
            if f[field] is not None and k[field] is not None:
                fusion.append(f[field])
                baseline.append(k[field])
        paired[metric] = paired_machine_bootstrap(fusion, baseline) if fusion else None
    return {
        "protocol": {
            "status": "post-hoc comparator added after initial TemporalGuard results",
            "features": "[previous, current] points, robust reference-only scaling",
            "bank_size": 512, "neighbors": 5, "bank_seed": seed,
            "threshold_quantile": 0.995, "test_labels_used_for_selection": False,
            "horizon_observations": horizon,
        },
        "machine_count": len(rows), "knn_summary": _summarize(rows),
        "paired_fusion_minus_knn": paired, "per_machine": rows,
        "seconds": float(time.monotonic() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/omni/ServerMachineDataset")
    parser.add_argument("--prior", type=Path, default=ROOT / "reports/local/temporal_guard_smd/results_with_uncertainty.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local/temporal_guard_smd/knn_comparison.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite prior results: {args.output}")
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    with threadpool_limits(limits=2):
        report = run_comparison(args.data, prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved kNN comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
