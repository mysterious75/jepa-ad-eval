"""Headless overnight training entry point with logging and auto-recovery."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.training.train_jepa import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight 1D-JEPA training")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--run-name", default="overnight")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--regularizer", default=None)
    parser.add_argument("--sadl-output-regularizer", default=None)
    parser.add_argument("--lambda-reg", type=float, default=None)
    parser.add_argument("--lambda-sadl", type=float, default=None)
    parser.add_argument("--lambda-cov", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ema-momentum", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    overrides = {
        "total_epochs": args.epochs,
        "max_minutes": args.max_minutes,
        "regularizer": args.regularizer,
        "sadl_output_regularizer": args.sadl_output_regularizer,
        "lambda_reg": args.lambda_reg,
        "lambda_sadl": args.lambda_sadl,
        "lambda_cov": args.lambda_cov,
        "batch_size": args.batch_size,
        "ema_momentum": args.ema_momentum,
        "patience": args.patience,
        "seed": args.seed,
        "device": args.device,
    }
    for key, value in overrides.items():
        if value is not None:
            t[key] = value
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    t["log_jsonl"] = str(log_dir / f"{args.run_name}_run.jsonl")
    (log_dir / f"{args.run_name}_config.json").write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=2),
        encoding="utf-8",
    )

    summary = train(cfg, run_name=args.run_name)
    out = log_dir / f"{args.run_name}_run.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
