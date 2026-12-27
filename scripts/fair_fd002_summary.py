"""Aggregate the fair FD002 JEPA vs LSTM-AE runs into a summary JSON."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

DIR = Path("data/processed_fd002")
SEEDS = [42, 123, 456, 789, 1011]


def mean_std(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "values": arr.tolist()}


def paired(jepa: list[float], lstm: list[float]) -> dict:
    t, p = sps.ttest_rel(jepa, lstm)
    diff = np.asarray(jepa) - np.asarray(lstm)
    return {"t": float(t), "p": float(p), "mean_diff": float(diff.mean()),
            "cohen_d": float(diff.mean() / (diff.std(ddof=1) + 1e-12))}


def main() -> None:
    jepa_records = [json.loads((DIR / f"fair_jepa_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    lstm_records = [json.loads((DIR / f"fair_lstm_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]

    modes = list(jepa_records[0]["eval"]["modes"])
    jepa = {
        "selected_best_mode_per_seed": [r["eval"]["best_mode"] for r in jepa_records],
        "modes": {
            mode: {
                "strict_auroc": mean_std([r["eval"]["modes"][mode]["auroc"] for r in jepa_records]),
                "relaxed_auroc": mean_std([r["eval"]["modes"][mode].get("auroc_relaxed", float("nan")) for r in jepa_records]),
                "relaxed_auprc": mean_std([r["eval"]["modes"][mode].get("auprc_relaxed", float("nan")) for r in jepa_records]),
                "relaxed_f1": mean_std([r["eval"]["modes"][mode].get("f1_relaxed", float("nan")) for r in jepa_records]),
            } for mode in modes
        },
        "best_mode_strict_auroc": mean_std([r["eval"]["modes"][r["eval"]["best_mode"]]["auroc"] for r in jepa_records]),
        "best_mode_relaxed_auroc": mean_std([r["eval"]["modes"][r["eval"]["best_mode"]].get("auroc_relaxed", float("nan")) for r in jepa_records]),
        "best_epoch": mean_std([r["best_epoch"] for r in jepa_records]),
        "minutes_per_seed": mean_std([r["minutes"] for r in jepa_records]),
    }
    lstm = {
        "strict_auroc": mean_std([r["strict"]["auroc"] for r in lstm_records]),
        "relaxed_auroc": mean_std([r["relaxed"]["auroc"] for r in lstm_records]),
        "relaxed_auprc": mean_std([r["relaxed"]["auprc"] for r in lstm_records]),
        "relaxed_f1": mean_std([r["relaxed"]["f1"] for r in lstm_records]),
        "minutes_per_seed": mean_std([r["minutes"] for r in lstm_records]),
    }
    tests = {
        "best_mode_vs_lstm_strict": paired(
            [r["eval"]["modes"][r["eval"]["best_mode"]]["auroc"] for r in jepa_records],
            [r["strict"]["auroc"] for r in lstm_records]),
        "best_mode_vs_lstm_relaxed": paired(
            [r["eval"]["modes"][r["eval"]["best_mode"]].get("auroc_relaxed", float("nan")) for r in jepa_records],
            [r["relaxed"]["auroc"] for r in lstm_records]),
        "pred_error_vs_lstm_strict": paired(
            [r["eval"]["modes"]["pred_error_ema"]["auroc"] for r in jepa_records],
            [r["strict"]["auroc"] for r in lstm_records]),
    }
    out = {"seeds": SEEDS, "jepa": jepa, "lstm_ae": lstm, "paired_t_tests": tests}
    (DIR / "fair_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "jepa_best_mode_strict": jepa["best_mode_strict_auroc"],
        "jepa_best_mode_relaxed": jepa["best_mode_relaxed_auroc"],
        "lstm_strict": lstm["strict_auroc"],
        "lstm_relaxed": lstm["relaxed_auroc"],
        "tests": tests,
    }, indent=2))


if __name__ == "__main__":
    main()
