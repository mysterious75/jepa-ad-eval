"""Phase 2 (fairness-fix v2): why is the LSTM-AE at chance on FD002?

Computes, on FD002 test windows for each of the 5 v2 checkpoints:
1. Spearman correlation of reconstruction error vs RUL within each engine.
2. Mean reconstruction error per operating regime.
3. One-vs-rest AUROC of error for regime membership (macro over 6 regimes).
4. AUROC of the flipped score (-error) on the strict clear set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import assign_condition_clusters, load_metadata, load_split
from src.models.baselines import LSTMDecoder

SEEDS = [42, 123, 456, 789, 1011]


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    data_dir = cfg["data"]["processed_dir"]
    meta = load_metadata(data_dir)
    centers = np.asarray(meta["condition_stats"]["centers"])
    cond_mean = np.asarray(meta["condition_mean"])
    cond_std = np.asarray(meta["condition_std"])
    test = load_split("test", data_dir)
    regimes = assign_condition_clusters(test["conditions"] * cond_std + cond_mean, centers)
    ctx = torch.as_tensor(test["ctx"], dtype=torch.float32)
    rul = test["rul"]
    engine = test["engine"]
    clear = test["clear"].astype(bool)
    y = test["y"].astype(int)

    per_seed = {}
    for seed in SEEDS:
        state = torch.load(f"{data_dir}/fair_lstm_v2_seed{seed}-best.pt", map_location="cpu",
                           weights_only=True)
        model = LSTMDecoder(ctx.shape[-1], latent_dim=32, hidden=64)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            rec = model(ctx)
        error = ((rec - ctx) ** 2).mean(dim=(1, 2)).numpy()

        spearman = []
        for unit in np.unique(engine):
            mask = engine == unit
            if mask.sum() > 5 and len(np.unique(rul[mask])) > 1:
                spearman.append(float(sps.spearmanr(error[mask], rul[mask]).statistic))
        spearman = np.asarray(spearman)

        per_regime = {
            int(k): float(error[regimes == k].mean())
            for k in np.unique(regimes)
        }
        regime_aurocs = {
            int(k): float(roc_auc_score((regimes == k).astype(int), error))
            for k in np.unique(regimes)
            if 0 < (regimes == k).sum() < len(regimes)
        }
        per_seed[seed] = {
            "spearman_error_vs_rul": {
                "median": float(np.median(spearman)),
                "mean": float(spearman.mean()),
                "frac_negative": float((spearman < 0).mean()),
                "p25": float(np.percentile(spearman, 25)),
                "p75": float(np.percentile(spearman, 75)),
            },
            "mean_error_per_regime": per_regime,
            "regime_auroc_one_vs_rest": regime_aurocs,
            "regime_auroc_macro": float(np.mean(list(regime_aurocs.values()))),
            "flipped_auroc_strict": float(roc_auc_score(y[clear], -error[clear])),
            "normal_auroc_strict": float(roc_auc_score(y[clear], error[clear])),
        }

    keys = ["median", "mean", "frac_negative", "p25", "p75"]
    aggregate = {
        "spearman_error_vs_rul": {
            k: float(np.mean([per_seed[s]["spearman_error_vs_rul"][k] for s in SEEDS]))
            for k in keys
        },
        "regime_auroc_macro": float(np.mean([per_seed[s]["regime_auroc_macro"] for s in SEEDS])),
        "flipped_auroc_strict": float(np.mean([per_seed[s]["flipped_auroc_strict"] for s in SEEDS])),
        "normal_auroc_strict": float(np.mean([per_seed[s]["normal_auroc_strict"] for s in SEEDS])),
        "mean_error_per_regime": {
            str(k): float(np.mean([per_seed[s]["mean_error_per_regime"][k] for s in SEEDS]))
            for k in per_seed[SEEDS[0]]["mean_error_per_regime"]
        },
        "regime_counts": {str(k): int((regimes == k).sum()) for k in np.unique(regimes)},
    }
    out = {"per_seed": {str(k): v for k, v in per_seed.items()}, "aggregate": aggregate}
    Path(f"{data_dir}/lstm_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
