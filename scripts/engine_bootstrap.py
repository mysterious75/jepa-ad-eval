"""Phase 3 (fairness-fix v2): engine-level bootstrap CIs for FD002.

JEPA (frozen target_knn5) vs fair LSTM-AE v2, seed-matched at seed 42.
B=2000 resamples of the 40 test engines with replacement; windows of the
drawn engines are pooled and AUROC recomputed. The paired difference uses the
same engine resample for both models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import compute_score_family, fit_stats, load_model
from src.models.baselines import LSTMDecoder

SEED = 42
B = 2000
FROZEN_MODE = "target_knn5"


def ci(values: np.ndarray) -> dict:
    return {
        "point": float(values.mean()),
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    data_dir = cfg["data"]["processed_dir"]
    train = load_split("train", data_dir)
    test = load_split("test", data_dir)
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    mask = test["clear"].astype(bool)
    y = test["y"].astype(int)[mask]

    jepa_model, _ = load_model("data/checkpoints/fair_jepa_seed42-best.pt")
    stats = fit_stats(
        jepa_model,
        torch.as_tensor(train["ctx"][healthy]),
        torch.as_tensor(train["fut"][healthy]),
    )
    jepa_scores = compute_score_family(jepa_model, test, stats)[FROZEN_MODE]

    state = torch.load(f"{data_dir}/fair_lstm_v2_seed{SEED}-best.pt", map_location="cpu",
                       weights_only=True)
    ctx = torch.as_tensor(test["ctx"], dtype=torch.float32)
    lstm = LSTMDecoder(ctx.shape[-1], latent_dim=32, hidden=64)
    lstm.load_state_dict(state)
    lstm.eval()
    with torch.no_grad():
        lstm_scores = ((lstm(ctx) - ctx) ** 2).mean(dim=(1, 2)).numpy()

    point_j = roc_auc_score(y, jepa_scores[mask])
    point_l = roc_auc_score(y, lstm_scores[mask])

    engines = np.unique(test["engine"])
    index_by_engine = {int(e): np.flatnonzero(test["engine"] == e) for e in engines}
    rng = np.random.default_rng(0)
    boot_j, boot_l, boot_d = [], [], []
    for _ in range(B):
        draw = rng.choice(engines, size=len(engines), replace=True)
        idx = np.concatenate([index_by_engine[int(e)] for e in draw])
        idx = idx[mask[idx]]
        yy = test["y"].astype(int)[idx]
        if len(np.unique(yy)) < 2:
            continue
        a_j = roc_auc_score(yy, jepa_scores[idx])
        a_l = roc_auc_score(yy, lstm_scores[idx])
        boot_j.append(a_j)
        boot_l.append(a_l)
        boot_d.append(a_j - a_l)

    out = {
        "seed": SEED,
        "frozen_jepa_mode": FROZEN_MODE,
        "bootstrap_replicates": len(boot_j),
        "jepa_knn5": {**ci(np.asarray(boot_j)), "point_auroc": float(point_j)},
        "lstm_ae_v2": {**ci(np.asarray(boot_l)), "point_auroc": float(point_l)},
        "paired_difference": {
            **ci(np.asarray(boot_d)),
            "point_diff": float(point_j - point_l),
            "frac_replicates_positive": float((np.asarray(boot_d) > 0).mean()),
        },
        "notes": (
            "This CI reflects engine-sampling variance at fixed seeds. Seed variance is "
            "reported separately (5-seed std): JEPA knn5 0.0219, LSTM-AE v2 0.0059."
        ),
    }
    Path(f"{data_dir}/engine_bootstrap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
