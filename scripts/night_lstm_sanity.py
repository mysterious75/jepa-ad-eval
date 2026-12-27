"""Phase C sanity: does the LSTM-AE reconstruction error carry degradation signal?

Groups per-window reconstruction error on the training split by RUL bin and by
operating regime, and reports label AUROC per split. Read-only diagnostic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sklearn  # noqa: F401  (must load before torch on Windows/Python 3.13)
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import relaxed_labels
from src.evaluation.metrics import auroc
from src.models.baselines import LSTMDecoder

RUL_BINS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 125), (125, 10_000)]


def group_stats(errors: np.ndarray, groups: np.ndarray) -> dict:
    out = {}
    for g in np.unique(groups):
        mask = groups == g
        out[str(g)] = {
            "n": int(mask.sum()),
            "mean": float(errors[mask].mean()),
            "median": float(np.median(errors[mask])),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--tag", default="fd002")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg["data"]["processed_dir"]
    splits = {name: load_split(name, data_dir) for name in ("train", "val", "test")}
    train = splits["train"]
    meta = json.loads((Path(data_dir) / "metadata.json").read_text(encoding="utf-8"))

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    lstm = LSTMDecoder(train["ctx"].shape[-1], latent_dim=32, hidden=64)
    lstm.load_state_dict(state)
    lstm.eval()

    def errors(x: np.ndarray) -> np.ndarray:
        xt = torch.as_tensor(x, dtype=torch.float32)
        with torch.no_grad():
            return ((lstm(xt) - xt) ** 2).mean(dim=(1, 2)).numpy()

    centers = np.asarray(meta["condition_stats"]["centers"], dtype=np.float64)
    cond_mean = np.asarray(meta["condition_mean"], dtype=np.float64)
    cond_std = np.asarray(meta["condition_std"], dtype=np.float64)
    z_centers = (centers - cond_mean) / cond_std
    regime = np.argmin(
        ((train["conditions"][:, None, :] - z_centers[None, :, :]) ** 2).sum(-1), axis=1
    )

    rul = train["rul"]
    bin_id = np.digitize(rul, [b[0] for b in RUL_BINS]) - 1
    bin_labels = [f"{lo}-{hi if hi < 10_000 else 'inf'}" for lo, hi in RUL_BINS]

    train_err = errors(train["ctx"])
    per_engine_rho = []
    for engine in np.unique(train["engine"]):
        mask = train["engine"] == engine
        if mask.sum() > 5 and len(np.unique(rul[mask])) > 1:
            rho, _ = spearmanr(train_err[mask], rul[mask])
            if np.isfinite(rho):
                per_engine_rho.append(float(rho))

    report = {
        "tag": args.tag,
        "checkpoint": args.checkpoint,
        "train_by_rul_bin": {
            bin_labels[i]: stats
            for i, stats in enumerate(
                group_stats(train_err, bin_id)[str(i)] for i in range(len(RUL_BINS))
                if str(i) in group_stats(train_err, bin_id)
            )
        },
        "train_by_regime": group_stats(train_err, regime),
        "train_spearman_error_vs_rul_within_engine": {
            "median": float(np.median(per_engine_rho)) if per_engine_rho else float("nan"),
            "mean": float(np.mean(per_engine_rho)) if per_engine_rho else float("nan"),
            "frac_negative": float(np.mean(np.asarray(per_engine_rho) < 0)) if per_engine_rho else float("nan"),
        },
        "splits": {},
    }
    for name, split in splits.items():
        err = errors(split["ctx"])
        clear = split["clear"].astype(bool)
        rel_mask, rel_y = relaxed_labels(split["rul"])
        report["splits"][name] = {
            "strict_auroc": auroc(split["y"][clear], err[clear]),
            "relaxed_auroc": auroc(rel_y[rel_mask], err[rel_mask]),
            "error_mean": float(err.mean()),
        }
    out = Path(args.out or f"{data_dir}/lstm_sanity_{args.tag}.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
