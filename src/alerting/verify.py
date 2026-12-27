"""Engine-level alert verification and evaluation.

Wraps a raw window score with persistence (consecutive hits), hysteresis (clear
threshold) and an optional monotone-trend check, then measures per-engine false
alarms and detection delay against the RUL-derived onset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def trend_ok(recent: np.ndarray, min_frac: float = 0.6) -> bool:
    """True when at least min_frac of consecutive steps are non-decreasing."""
    if len(recent) < 2:
        return True
    steps = np.diff(recent)
    return float((steps >= 0).mean()) >= min_frac


@dataclass
class VerifyConfig:
    alert_threshold: float
    clear_threshold: float
    consecutive_hits: int = 3
    consecutive_clears: int = 2
    trend_window: int = 5
    trend_min_frac: float = 0.6
    use_trend: bool = True


def run_engine(score: np.ndarray, cfg: VerifyConfig) -> list[int]:
    """Return the cycle indices (into the ordered stream) where an alert fired."""
    hits = clears = 0
    active = False
    fired = []
    for i, s in enumerate(score):
        recent = score[max(0, i - cfg.trend_window + 1):i + 1]
        trend = trend_ok(recent, cfg.trend_min_frac) if cfg.use_trend else True
        if s >= cfg.alert_threshold and trend:
            hits += 1
            clears = 0
        elif s <= cfg.clear_threshold:
            clears += 1
            hits = 0
        else:
            hits = 0
        if not active and hits >= cfg.consecutive_hits:
            active = True
            fired.append(i)
        if active and clears >= cfg.consecutive_clears:
            active = False
    return fired


def evaluate(score: np.ndarray, cycle: np.ndarray, rul: np.ndarray, engine: np.ndarray,
             cfg: VerifyConfig, onset_rul: float = 60.0, healthy_rul: float = 125.0) -> dict:
    """Per-engine detection delay and false alarms, aggregated."""
    delays, false_alarms, detected = [], [], 0
    for e in np.unique(engine):
        idx = np.where(engine == e)[0]
        idx = idx[np.argsort(cycle[idx])]
        s, r = score[idx], rul[idx]
        fired = run_engine(s, cfg)
        onset = np.where(r < onset_rul)[0]
        onset_i = int(onset[0]) if len(onset) else len(r)
        pre = [i for i in fired if r[i] > healthy_rul]
        post = [i for i in fired if i >= onset_i]
        false_alarms.append(len(pre))
        if post:
            detected += 1
            delays.append(int(post[0] - onset_i))
        else:
            delays.append(np.nan)
    delays_arr = np.array(delays, dtype=float)
    return {
        "engines": int(len(np.unique(engine))),
        "detected": detected,
        "false_alarms_per_engine": float(np.mean(false_alarms)),
        "detection_delay_median": float(np.nanmedian(delays_arr)) if detected else None,
        "detection_delay_mean": float(np.nanmean(delays_arr)) if detected else None,
    }
