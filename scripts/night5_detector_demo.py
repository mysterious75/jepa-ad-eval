"""W4c: end-to-end demo of the packaged distance detector on FD002 (< 10 min CPU).

Fits on healthy train windows, picks the alert threshold on VAL only, scores the
test engines, and prints window-level AUROC plus engine-level alert metrics
(false alarms per engine, detection delay) for the raw and verified alerters.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerting.verify import VerifyConfig, evaluate  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.detectors.distance import DistanceDetector  # noqa: E402


def main() -> None:
    d = ROOT / "data" / "processed_fd002"
    train, val, test = load_split("train", d), load_split("val", d), load_split("test", d)
    healthy = train["rul"] > 125
    det = DistanceDetector(bank_size=500, k=5).fit(
        train["fut"][healthy].reshape(healthy.sum(), -1))

    t0 = time.perf_counter()
    val_s = det.score(val["fut"].reshape(len(val["fut"]), -1))
    fit_score_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    test_s = det.score(test["fut"].reshape(len(test["fut"]), -1))
    score_s = time.perf_counter() - t0
    m = test["clear"].astype(bool)
    auroc = float(roc_auc_score(test["y"][m], test_s[m]))

    q = float(np.quantile(val_s[val["clear"].astype(bool)], 0.995))
    q_clear = float(np.quantile(val_s[val["clear"].astype(bool)], 0.95))
    raw_cfg = VerifyConfig(q, q_clear, consecutive_hits=1, use_trend=False)
    ver_cfg = VerifyConfig(q, q_clear, consecutive_hits=3, trend_window=5, trend_min_frac=0.6)
    raw = evaluate(test_s, test["end_cycle"], test["rul"], test["engine"], raw_cfg)
    ver = evaluate(test_s, test["end_cycle"], test["rul"], test["engine"], ver_cfg)

    out = {"auroc_test": auroc, "threshold_val_q995": q,
           "latency_ms_per_1k_windows": 1000 * score_s / len(test_s) * 1000,
           "val_scoring_s": fit_score_s,
           "memory_bank_kb": det.bank.nbytes / 1024,
           "alerts_raw": raw, "alerts_verified": ver}
    print(json.dumps(out, indent=1))
    path = ROOT / "data" / "exports" / "distance_detector_demo.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    det.save(ROOT / "data" / "exports" / "distance_detector_fd002.npz")


if __name__ == "__main__":
    main()
