"""Evaluation metrics for anomaly detection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def f1_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def detection_delay(
    engine: np.ndarray,
    end_cycle: np.ndarray,
    rul: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    anomaly_rul: int = 60,
) -> dict:
    delays = []
    rul_at_alarm = []
    detected = 0
    alarms_before_onset = 0
    engines = np.unique(engine)
    for e in engines:
        mask = engine == e
        order = np.argsort(end_cycle[mask])
        s = scores[mask][order]
        r = rul[mask][order]
        cyc = end_cycle[mask][order]
        hits = np.flatnonzero(s >= threshold)
        if hits.size:
            detected += 1
            rul_at_alarm.append(int(r[hits[0]]))
            onset = np.flatnonzero(r < anomaly_rul)
            if onset.size:
                delays.append(max(0, int(cyc[hits[0]] - cyc[onset[0]])))
            else:
                alarms_before_onset += 1
    return {
        "engines": int(engines.size),
        "engines_detected": int(detected),
        "mean_detection_delay": float(np.mean(delays)) if delays else float("nan"),
        "median_detection_delay": float(np.median(delays)) if delays else float("nan"),
        "mean_rul_at_first_alarm": float(np.mean(rul_at_alarm)) if rul_at_alarm else float("nan"),
        "median_rul_at_first_alarm": float(np.median(rul_at_alarm)) if rul_at_alarm else float("nan"),
        "alarms_before_onset": int(alarms_before_onset),
    }


def false_alerts(
    rul: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    healthy_rul: float,
    n_engines: int,
    end_cycle: np.ndarray | None = None,
    cycles_per_day: float | None = None,
) -> dict:
    normal = rul > healthy_rul
    hits = int(((scores >= threshold) & normal).sum())
    per_day = float("nan")
    if end_cycle is not None and cycles_per_day:
        span_cycles = int(end_cycle.max() - end_cycle.min() + 1)
        days = span_cycles / float(cycles_per_day)
        if days > 0:
            per_day = hits / days
    return {
        "hits_on_normal": hits,
        "per_engine": float(hits / max(n_engines, 1)),
        "per_day": per_day,
    }


def point_adjusted_f1(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    adjusted = pred.copy()
    edges = np.diff(np.r_[0, y, 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if pred[start:end].any():
            adjusted[start:end] = 1
    return f1_at_threshold(y, adjusted.astype(float), 1.0)


def summarize(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    rul: np.ndarray,
    engine: np.ndarray,
    end_cycle: np.ndarray,
    healthy_rul: float = 125.0,
    anomaly_rul: int = 60,
    cycles_per_day: float | None = None,
) -> dict:
    out = {
        "auroc": auroc(y_true, scores),
        "auprc": auprc(y_true, scores),
        "f1": f1_at_threshold(y_true, scores, threshold),
        "point_adjusted_f1": point_adjusted_f1(y_true, scores, threshold),
        "threshold": float(threshold),
        "n_windows": int(len(y_true)),
        "n_anomalous": int(y_true.sum()),
    }
    out.update(
        detection_delay(engine, end_cycle, rul, scores, threshold, anomaly_rul=anomaly_rul)
    )
    out.update(
        false_alerts(
            rul, scores, threshold, healthy_rul,
            int(np.unique(engine).size),
            end_cycle=end_cycle,
            cycles_per_day=cycles_per_day,
        )
    )
    return out
