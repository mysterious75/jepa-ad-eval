"""Independent statistics for the Night-9 audit (no project code reused).

Written from scratch: rank-based AUROC with tie handling, engine-level paired
bootstrap, and the pooled-metric helpers. Kept in src/ so tests import it.
"""

from __future__ import annotations

import numpy as np


def auroc_rank(y, s):
    """Mann-Whitney AUROC = P(score of a positive > score of a negative) + 0.5 ties."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y, s):
    """Step-wise AP (no interpolation), ties broken by score order."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / max(int(ys.sum()), 1))


def engine_bootstrap(engine_ids, y, score_a, score_b, B=2000, seed=0):
    """Paired engine-level bootstrap of AUROC(a) - AUROC(b).

    Resamples ENGINES with replacement (all windows of an engine move together),
    recomputes both AUROCs on the same resample (paired), returns the mean
    difference and the 2.5/97.5 percentile interval.
    """
    engine_ids = np.asarray(engine_ids)
    y = np.asarray(y)
    score_a = np.asarray(score_a, dtype=np.float64)
    score_b = np.asarray(score_b, dtype=np.float64)
    engines = np.unique(engine_ids)
    by_engine = [np.flatnonzero(engine_ids == e) for e in engines]
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(engines), len(engines))
        idx = np.concatenate([by_engine[i] for i in pick])
        diffs[b] = auroc_rank(y[idx], score_a[idx]) - auroc_rank(y[idx], score_b[idx])
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def pooled_mean(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    return float(values.mean())


def per_engine_spearman(engine_ids, ruls, scores):
    """Spearman(score, -RUL) per engine: positive means score rises as RUL falls."""
    engine_ids = np.asarray(engine_ids)
    ruls = np.asarray(ruls, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    out = {}
    for e in np.unique(engine_ids):
        m = engine_ids == e
        if m.sum() < 3:
            continue
        r = ruls[m]
        s = scores[m]
        rr = np.argsort(np.argsort(r, kind="mergesort"), kind="mergesort").astype(float)
        ss = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(float)
        if rr.std() == 0 or ss.std() == 0:
            continue
        out[int(e)] = float(np.corrcoef(rr, ss)[0, 1])
    return out


def first_alert_delay(engine_ids, ruls, scores, threshold):
    """Cycles from RUL<60 onset to first alert per engine; None if never alerted."""
    engine_ids = np.asarray(engine_ids)
    ruls = np.asarray(ruls, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    delays = {}
    for e in np.unique(engine_ids):
        m = engine_ids == e
        hit = np.flatnonzero(m & (scores > threshold))
        onset = np.flatnonzero(m & (ruls < 60))
        if len(onset) == 0:
            continue
        delays[int(e)] = (int(hit[0] - onset[0]) if len(hit) and hit[0] >= onset[0]
                          else (0 if len(hit) else None))
    return delays


def false_alarms_per_engine(engine_ids, ruls, scores, threshold, healthy_rul=125):
    """Number of alert cycles while RUL>=healthy_rul, per engine (mean)."""
    engine_ids = np.asarray(engine_ids)
    ruls = np.asarray(ruls, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    counts = []
    for e in np.unique(engine_ids):
        m = engine_ids == e
        if (ruls[m] >= healthy_rul).sum() == 0:
            continue
        counts.append(int(((scores[m] > threshold) & (ruls[m] >= healthy_rul)).sum()))
    return float(np.mean(counts)) if counts else float("nan")
