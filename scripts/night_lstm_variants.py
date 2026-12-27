"""Phase C: stronger LSTM-AE variants under the same locked protocol.

Variants:
- large  : latent_dim=64, hidden=128 (more capacity)
- regime : same size as the fair LSTM-AE, but each timestep input is
           [sensor window, standardized operating conditions]; the anomaly score is
           the reconstruction error over sensor dims only (score_slice).

Same split, normalization, healthy-only training and val-AUROC checkpoint selection
as the fair LSTM-AE. 5 seeds, 100 epochs, no early stopping.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn  # noqa: F401  (must load before torch on Windows/Python 3.13)
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fair_fd002_lstm import metrics_for  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.models.baselines import LSTMAEDetector  # noqa: E402

SEEDS = [42, 123, 456, 789, 1011]
EPOCHS = 100
VARIANTS = {
    "large": {"latent_dim": 64, "hidden": 128, "augment": False},
    "regime": {"latent_dim": 32, "hidden": 64, "augment": True},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--variants", nargs="*", default=["large", "regime"])
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    out_dir = Path(data["processed_dir"])
    train = load_split("train", data["processed_dir"])
    val = load_split("val", data["processed_dir"])
    test = load_split("test", data["processed_dir"])
    healthy = train["rul"] > data["healthy_rul"]
    n_sensor = train["ctx"].shape[-1]

    def augment(split: dict) -> np.ndarray:
        cond = np.repeat(split["conditions"][:, None, :], split["ctx"].shape[1], axis=1)
        return np.concatenate([split["ctx"], cond], axis=2)

    for variant in args.variants:
        spec = VARIANTS[variant]
        for seed in args.seeds:
            out = out_dir / f"night_lstm_{variant}_seed{seed}.json"
            if out.exists():
                print(f"skip {variant} seed {seed}", flush=True)
                continue
            started = time.time()
            if spec["augment"]:
                train_x, val_x, test_x = augment(train)[healthy], augment(val), augment(test)
            else:
                train_x, val_x, test_x = train["ctx"][healthy], val["ctx"], test["ctx"]
            detector = LSTMAEDetector(
                latent_dim=spec["latent_dim"], hidden=spec["hidden"],
                epochs=EPOCHS, seed=seed,
                score_slice=n_sensor if spec["augment"] else None,
            ).fit(
                train_x, val_x=val_x, val_mask=val["clear"].astype(bool),
                val_y=val["y"].astype(int),
            )
            torch.save(detector.model_.state_dict(),
                       out_dir / f"night_lstm_{variant}_seed{seed}-best.pt")
            val_scores = detector.score(val_x)
            test_scores = detector.score(test_x)
            record = {
                "variant": variant,
                "seed": seed,
                "epochs": EPOCHS,
                "latent_dim": spec["latent_dim"],
                "hidden": spec["hidden"],
                "augment": spec["augment"],
                "selection": "best val AUROC (strict clear mask), checkpoint restored",
                "best_epoch": detector.best_epoch_,
                "best_val_auroc": detector.best_val_auroc_,
                "minutes": (time.time() - started) / 60.0,
                "strict": metrics_for(val_scores, test_scores, val, test, "strict",
                                      data["healthy_rul"], data["anomaly_rul"]),
                "relaxed": metrics_for(val_scores, test_scores, val, test, "relaxed",
                                       data["healthy_rul"], data["anomaly_rul"]),
            }
            out.write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
            print(json.dumps({
                "variant": variant, "seed": seed,
                "best_epoch": record["best_epoch"],
                "val_auroc": round(record["best_val_auroc"], 4),
                "strict_auroc": round(record["strict"]["auroc"], 4),
                "relaxed_auroc": round(record["relaxed"]["auroc"], 4),
                "minutes": round(record["minutes"], 1),
            }), flush=True)


if __name__ == "__main__":
    main()
