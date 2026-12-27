"""Measure collapse diagnostics (rank, participation ratio, variance ratio) on H and Z."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import load_model, predicted_pooled
from src.training.train_jepa import effective_rank, participation_ratio, variance_ratio


def rank_at_energy(z: np.ndarray, energy: float) -> int:
    z = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    ev = s ** 2
    share = np.cumsum(ev) / max(ev.sum(), 1e-12)
    return int(np.searchsorted(share, energy) + 1)


def diagnostics(z: np.ndarray) -> dict:
    return {
        "effective_rank": round(effective_rank(z), 2),
        "participation_ratio": round(participation_ratio(z), 2),
        "variance_ratio": round(variance_ratio(z), 4),
        "rank_90": rank_at_energy(z, 0.90),
        "rank_95": rank_at_energy(z, 0.95),
        "rank_99": rank_at_energy(z, 0.99),
        "per_dim_std": round(float(z.std(axis=0).mean()), 4),
        "dim": int(z.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collapse diagnostics for a checkpoint")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--checkpoint", default="data/checkpoints/large-best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model, ckpt = load_model(args.checkpoint)
    val = load_split("val", cfg["data"]["processed_dir"])
    ctx = torch.as_tensor(val["ctx"])
    fut = torch.as_tensor(val["fut"])
    cond = torch.as_tensor(val["conditions"]) if "conditions" in val else None
    with torch.no_grad():
        h_tokens = model.context_encoder(ctx, model.condition_embedding(cond))
        t_tokens = model.target_encoder(fut, model.condition_embedding(cond))
        z_pred = predicted_pooled(model, ctx, conditions=cond)
    report = {
        "checkpoint": args.checkpoint,
        "epoch": int(ckpt.get("epoch", -1)),
        "H_tokens": diagnostics(h_tokens.reshape(-1, h_tokens.size(-1)).numpy()),
        "H_pooled": diagnostics(h_tokens.mean(1).numpy()),
        "T_tokens": diagnostics(t_tokens.reshape(-1, t_tokens.size(-1)).numpy()),
        "Z_pred_pooled": diagnostics(z_pred.numpy()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
