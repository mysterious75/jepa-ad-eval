"""Run a small, deterministic TemporalGuard demonstration without data files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.temporal_guard import TemporalGuard  # noqa: E402


def _series(rng: np.random.Generator, n: int) -> np.ndarray:
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    y[1:] = x[:-1] + 0.08 * rng.normal(size=n - 1)
    return np.column_stack((x, y))


def main() -> None:
    rng = np.random.default_rng(42)
    guard = TemporalGuard().fit(_series(rng, 1200), _series(rng, 500))
    observations = _series(rng, 100)
    observations[40:46, 1] += 12
    observations[70, 0] = np.nan
    result = guard.score(observations)
    rows = {}
    for i in (39, 40, 41, 45, 46, 70, 71, 72):
        rows[str(i)] = {
            "status": str(result.status[i]),
            "score": float(result.fusion[i]) if result.available[i] else None,
            "largest_residual_sensor": int(result.top_sensor[i]) if result.available[i] else None,
        }
    print(json.dumps({
        "note": "Synthetic demonstration only; sensor index is not a proven root cause.",
        "fusion_threshold": guard.thresholds_["fusion"],
        "rows": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
