"""Aggregate 5-seed fair runs for one dataset into a summary JSON.

Works for FD002 and FD004: pass globs for the JEPA and LSTM-AE seed files.
Reports strict/relaxed AUROC, AUPRC, F1 (mean +- std) and seed-matched paired
t-tests for the frozen mode vs LSTM-AE.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps


def mean_std(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "values": arr.tolist(),
    }


def paired(a: list[float], b: list[float]) -> dict:
    t, p = sps.ttest_rel(a, b)
    diff = np.asarray(a) - np.asarray(b)
    return {
        "t": float(t),
        "p": float(p),
        "mean_diff": float(diff.mean()),
        "cohen_d": float(diff.mean() / (diff.std(ddof=1) + 1e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jepa-glob", required=True)
    parser.add_argument("--lstm-glob", required=True)
    parser.add_argument("--mode", default="target_knn5")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    jepa_files = sorted(glob.glob(args.jepa_glob))
    lstm_files = sorted(glob.glob(args.lstm_glob))
    if len(jepa_files) != 5 or len(lstm_files) != 5:
        raise SystemExit(f"expected 5 seed files each, got {len(jepa_files)} jepa / {len(lstm_files)} lstm")
    jepa = [json.loads(Path(f).read_text(encoding="utf-8")) for f in jepa_files]
    lstm = [json.loads(Path(f).read_text(encoding="utf-8")) for f in lstm_files]
    seeds = [r["seed"] for r in jepa]
    assert seeds == [r["seed"] for r in lstm], "seed mismatch"

    modes = list(jepa[0]["eval"]["modes"])
    mode_stats = {
        mode: {
            "strict_auroc": mean_std([r["eval"]["modes"][mode]["auroc"] for r in jepa]),
            "relaxed_auroc": mean_std([r["eval"]["modes"][mode].get("auroc_relaxed", float("nan")) for r in jepa]),
            "relaxed_auprc": mean_std([r["eval"]["modes"][mode].get("auprc_relaxed", float("nan")) for r in jepa]),
            "relaxed_f1": mean_std([r["eval"]["modes"][mode].get("f1_relaxed", float("nan")) for r in jepa]),
            "val_auroc": mean_std([r["eval"]["modes"][mode]["val_auroc"] for r in jepa]),
        }
        for mode in modes
    }
    lstm_stats = {
        "strict_auroc": mean_std([r["strict"]["auroc"] for r in lstm]),
        "relaxed_auroc": mean_std([r["relaxed"]["auroc"] for r in lstm]),
        "relaxed_auprc": mean_std([r["relaxed"]["auprc"] for r in lstm]),
        "relaxed_f1": mean_std([r["relaxed"]["f1"] for r in lstm]),
        "best_val_auroc": mean_std([r["best_val_auroc"] for r in lstm]),
        "best_epoch": mean_std([r["best_epoch"] for r in lstm]),
    }
    tests = {
        f"{args.mode}_vs_lstm_strict": paired(
            [r["eval"]["modes"][args.mode]["auroc"] for r in jepa],
            [r["strict"]["auroc"] for r in lstm],
        ),
        f"{args.mode}_vs_lstm_relaxed": paired(
            [r["eval"]["modes"][args.mode].get("auroc_relaxed", float("nan")) for r in jepa],
            [r["relaxed"]["auroc"] for r in lstm],
        ),
        "pred_error_ema_vs_lstm_strict": paired(
            [r["eval"]["modes"]["pred_error_ema"]["auroc"] for r in jepa],
            [r["strict"]["auroc"] for r in lstm],
        ),
    }
    out = {
        "seeds": seeds,
        "frozen_mode": args.mode,
        "jepa": {
            "best_epoch": mean_std([r["best_epoch"] for r in jepa]),
            "best_val_auroc": mean_std([r["best_val_auroc"] for r in jepa]),
            "modes": mode_stats,
        },
        "lstm_ae": lstm_stats,
        "paired_t_tests": tests,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": args.mode,
        "jepa_strict": mode_stats[args.mode]["strict_auroc"],
        "jepa_relaxed": mode_stats[args.mode]["relaxed_auroc"],
        "lstm_strict": lstm_stats["strict_auroc"],
        "lstm_relaxed": lstm_stats["relaxed_auroc"],
        "tests": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v.items()}
                  for k, v in tests.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
