"""Short hyperparameter sweep over batch size and EMA momentum."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.training.train_jepa import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep batch size and EMA momentum")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--ema-momenta", type=float, nargs="+", default=[0.996, 0.999])
    parser.add_argument("--out", default="logs/sweep.json")
    args = parser.parse_args()

    results = []
    for batch_size in args.batch_sizes:
        for ema in args.ema_momenta:
            cfg = load_config(args.config)
            cfg["train"]["total_epochs"] = args.epochs
            cfg["train"]["min_epochs"] = args.epochs
            cfg["train"]["patience"] = args.epochs
            cfg["train"]["batch_size"] = batch_size
            cfg["train"]["ema_momentum"] = ema
            run_name = f"sweep_bs{batch_size}_ema{str(ema).replace('.', '')}"
            summary = train(cfg, run_name=run_name)
            results.append({
                "batch_size": batch_size,
                "ema_momentum": ema,
                "best_val_auroc": summary["best_val_auroc"],
                "best_epoch": summary["best_epoch"],
                "minutes": summary["minutes"],
            })
            print(json.dumps(results[-1]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ranking = sorted(results, key=lambda item: -item["best_val_auroc"] if item["best_val_auroc"] == item["best_val_auroc"] else 1e9)
    out.write_text(json.dumps({"results": results, "ranking": ranking}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
