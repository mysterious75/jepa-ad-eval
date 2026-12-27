"""Extra metrics for replication reports (AUPRC, relaxed AUROC, per-engine Spearman)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def extra_metrics(score: np.ndarray, split: dict) -> dict:
    m_strict = split["clear"].astype(bool)
    y = split["y"]
    out = {
        "auroc_strict": float(roc_auc_score(y[m_strict], score[m_strict])),
        "auprc_strict": float(average_precision_score(y[m_strict], score[m_strict])),
        "auroc_relaxed": float(roc_auc_score(y, score)),
    }
    per = []
    for e in np.unique(split["engine"][m_strict]):
        sel = m_strict & (split["engine"] == e)
        if len(np.unique(split["rul"][sel])) > 1:
            r = spearmanr(score[sel], split["rul"][sel]).correlation
            if np.isfinite(r):
                per.append(r)
    out["spearman_mean"] = float(np.mean(per)) if per else float("nan")
    return out
