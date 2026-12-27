"""E1: engine-level calibration layer on the physics score (FD002, all 5 folds).

Thresholds from VALIDATION only (empirical 99.5th pct and a POT/EVT variant).
Sequences: raw threshold, CUSUM, Page-Hinkley, run on each test engine's
time-ordered windows. Reports realized false-alarm rate on healthy test windows,
detection delay after RUL<60 onset, false alarms per engine, Spearman vs RUL.

    python scripts/audit2_calibration.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import per_engine_spearman  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402


def pot_threshold(x, q=0.999):
    from scipy.stats import genpareto
    u = np.quantile(x, 0.95)
    exc = x[x > u] - u
    if len(exc) < 20:
        return float(np.quantile(x, q))
    c, loc, scale = genpareto.fit(exc, floc=0)
    n, nu = len(x), len(exc)
    p = 1 - q
    return float(u + scale / c * (((p * n / nu) ** (-c)) - 1)) if abs(c) > 1e-6 else \
        float(u - scale * np.log(p * n / nu))


def cusum(z, k=0.5, h=5.0):
    s, out = 0.0, np.zeros(len(z))
    for i, v in enumerate(z):
        s = max(0.0, s + v - k)
        out[i] = s
    return out >= h


def page_hinkley(z, delta=0.5, lam=5.0):
    m, mn, out = 0.0, 0.0, np.zeros(len(z), bool)
    for i, v in enumerate(z):
        m += v - delta
        mn = min(mn, m)
        out[i] = (m - mn) >= lam
    return out


def main():
    res = {"folds": {}}
    for f in range(5):
        d = json.loads((ROOT / "data" / f"processed_fd002_rep{f}" / "physics" /
                        f"physics_fold{f}.json").read_text(encoding="utf-8"))
        sc = d["test_val_scores"]["1b_regmean"]
        val = np.asarray(sc["val"])
        vy = np.asarray(sc["val_y"]).astype(bool)
        test = np.asarray(sc["test"])
        ty = np.asarray(sc["test_y"]).astype(bool)
        eng = np.asarray(sc["test_engine"])
        te = load_split("test", ROOT / "data" / f"processed_fd002_rep{f}")
        rul = np.asarray(te["rul"])[te["clear"].astype(bool)]
        mu, sd = val[~vy].mean(), val[~vy].std() + 1e-8
        thr = float(np.quantile(val[~vy], 0.995))
        thr_pot = pot_threshold(val[~vy])
        healthy_win = ~ty

        rows = {}
        for name, (score, th, zscore) in {
            "raw_thr": (test, thr, False),
            "raw_pot": (test, thr_pot, False),
            "cusum": (None, None, True),
            "page_hinkley": (None, None, True),
        }.items():
            delays, fas, spears = [], [], []
            fa_windows = 0
            for e in np.unique(eng):
                m = eng == e
                if zscore:
                    z = (test[m] - mu) / sd
                    alert = cusum(z) if name == "cusum" else page_hinkley(z)
                else:
                    alert = score[m] > th
                n = m.sum()
                onset = rul[m] < 60
                if onset.any():
                    hit = np.flatnonzero(alert & (np.arange(n) >= np.flatnonzero(onset)[0]))
                    delays.append(int(hit[0] - np.flatnonzero(onset)[0]) if len(hit) else None)
                fas.append(int(alert[~ty[m]].sum()) if (~ty[m]).any() else 0)
                fa_windows += int(alert[~ty[m]].sum()) if (~ty[m]).any() else 0
                sp = per_engine_spearman(eng[m], rul[m], test[m])
                if sp:
                    spears.extend(sp.values())
            delays_ok = [x for x in delays if x is not None]
            rows[name] = {
                "threshold": th if th is not None else None,
                "test_auc_alerted_engines": len(delays_ok),
                "median_delay": float(np.median(delays_ok)) if delays_ok else None,
                "false_alarm_windows": fa_windows,
                "realized_fa_rate": fa_windows / max(int(healthy_win.sum()), 1),
                "mean_fa_per_engine": float(np.mean(fas)),
                "mean_spearman_vs_rul": float(np.mean(spears)) if spears else None}
        res["folds"][f] = {"nominal_fa_rate": 0.005, "rows": rows}
        print(f"fold {f}: " + "  ".join(f"{k}: delay {v['median_delay']} fa {v['realized_fa_rate']:.3f}"
                                       for k, v in rows.items()), flush=True)
    p = ROOT / "data" / "processed_fd002" / "audit2"
    p.mkdir(exist_ok=True)
    (p / "calibration_fd002.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
