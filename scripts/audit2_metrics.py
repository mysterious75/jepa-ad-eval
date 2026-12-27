"""C5: extended metrics from the stored per-window scores (no retraining).

Per method and dataset (pooled over folds): strict AUROC (primary), AUPRC,
relaxed AUROC (healthy>=80, anomaly<40), per-engine Spearman(score, -RUL),
detection delay (cycles from RUL<60 onset, 99.5th-pct val threshold), false
alarms per engine, and point-adjusted F1 (labeled INFLATED, region-level).

    python scripts/audit2_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import average_precision, auroc_rank  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402


def pa_f1(alert, y, eng):
    """Region-level point-adjusted F1 (the inflated convention)."""
    tp = fp = fn = 0
    for e in np.unique(eng):
        m = eng == e
        ya, aa = y[m], alert[m]
        if ya.any():
            if (aa & ya).any():
                tp += 1
            else:
                fn += 1
        elif aa.any():
            fp += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return float(2 * prec * rec / max(prec + rec, 1e-12))


def main():
    res = {}
    for ds in ("fd002", "fd004"):
        methods = {}
        for f in range(5):
            base = ROOT / "data" / f"processed_{ds}_rep{f}"
            te = load_split("test", base)
            clr = te["clear"].astype(bool)
            rul = np.asarray(te["rul"])[clr]
            srcs = [(base / "physics" / f"physics_fold{f}.json", "physics"),
                    (base / "replication" / f"replication_fold{f}.json", "rep")]
            for path, kind in srcs:
                if not path.exists():
                    continue
                d = json.loads(path.read_text(encoding="utf-8"))
                for m, sc in d["test_val_scores"].items():
                    methods.setdefault(m, {})[f] = {
                        "test": sc["test"], "y": sc["test_y"], "eng": sc["test_engine"],
                        "val": sc["val"], "val_y": sc["val_y"], "rul": rul.tolist()}
        out = {}
        for m, per in methods.items():
            if len(per) < 5:
                continue
            y = np.concatenate([np.asarray(per[f]["y"]) for f in sorted(per)])
            s = np.concatenate([np.asarray(per[f]["test"]) for f in sorted(per)])
            eng = np.concatenate([[f * 10000 + e for e in per[f]["eng"]] for f in sorted(per)])
            r = np.concatenate([np.asarray(per[f]["rul"]) for f in sorted(per)])
            vy = np.concatenate([np.asarray(per[f]["val_y"]).astype(bool) for f in sorted(per)])
            vs = np.concatenate([np.asarray(per[f]["val"]) for f in sorted(per)])
            thr = float(np.quantile(vs[~vy], 0.995))
            alert = s > thr
            delays = []
            for e in np.unique(eng):
                mm = eng == e
                onset = np.flatnonzero(r[mm] < 60)
                if len(onset) == 0:
                    continue
                hit = np.flatnonzero(alert[mm] & (np.arange(mm.sum()) >= onset[0]))
                if len(hit):
                    delays.append(int(hit[0] - onset[0]))
            rel = ~((r >= 40) & (r < 80))
            out[m] = {
                "auroc_strict": auroc_rank(y, s),
                "auprc": average_precision(y, s),
                "auroc_relaxed": auroc_rank(y[rel], s[rel]),
                "spearman_mean": float(np.mean([v for f in sorted(per)
                                                for v in _sp(per[f])])),
                "median_delay": float(np.median(delays)) if delays else None,
                "engines_detected": len(delays),
                "fa_per_engine": float(np.mean([int(alert[eng == e][r[eng == e] >= 125].sum())
                                                for e in np.unique(eng)])),
                "pa_f1_inflated": pa_f1(alert, y, eng),
            }
        res[ds] = out
        print(f"== {ds}", flush=True)
        for m, v in sorted(out.items(), key=lambda kv: -kv[1]["auroc_strict"]):
            print(f"  {m:14s} AUROC {v['auroc_strict']:.4f} AUPRC {v['auprc']:.4f} "
                  f"relaxed {v['auroc_relaxed']:.4f} rho {v['spearman_mean']:.3f} "
                  f"delay {v['median_delay']} FA/eng {v['fa_per_engine']:.1f} "
                  f"PA-F1 {v['pa_f1_inflated']:.3f} (inflated)", flush=True)
    p = ROOT / "data" / "processed_fd002" / "audit2"
    p.mkdir(exist_ok=True)
    (p / "metrics_extended.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def _sp(per):
    rul = np.asarray(per["rul"])
    s = np.asarray(per["test"])
    eng = np.asarray(per["eng"])
    vals = []
    for e in np.unique(eng):
        m = eng == e
        if m.sum() < 3 or np.std(rul[m]) == 0 or np.std(s[m]) == 0:
            continue
        rr = np.argsort(np.argsort(-rul[m])).astype(float)
        ss = np.argsort(np.argsort(s[m])).astype(float)
        vals.append(float(np.corrcoef(rr, ss)[0, 1]))
    return vals


if __name__ == "__main__":
    main()
