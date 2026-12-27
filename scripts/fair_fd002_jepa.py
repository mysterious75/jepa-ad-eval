"""Fair comparison: PolarReg JEPA, 5 seeds, full 100-epoch budget.

Works for any C-MAPSS subset with a locked split and processed data, e.g.
FD002 or FD004:
  python scripts/fair_fd002_jepa.py --config configs/jepa_fd004.yaml --out-dir data/processed_fd004
Uses the locked protocol: fixed engine split, per-regime normalized windows,
relaxed labels for headline metrics, F1-optimal threshold from validation only.
No early stopping - every seed runs the full budget.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.evaluation.eval_ad import evaluate
from src.training.train_jepa import train

SEEDS = [42, 123, 456, 789, 1011]
EPOCHS = 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--out-dir", default="data/processed_fd002")
    parser.add_argument("--prefix", default="fair_jepa")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        out = out_dir / f"{args.prefix}_seed{seed}.json"
        if out.exists():
            print(f"skip seed {seed} (already done)")
            continue
        cfg = load_config(args.config)
        t = cfg["train"]
        t.update({
            "total_epochs": EPOCHS,
            "patience": EPOCHS,
            "seed": seed,
            "regularizer": "polarreg",
            "lambda_cov": 0.0,
            "max_minutes": None,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "log_jsonl": f"logs/{args.prefix}_seed{seed}.jsonl",
        })
        run_name = f"{args.prefix}_seed{seed}"
        started = time.time()
        summary = train(cfg, run_name=run_name)
        checkpoint = f"data/checkpoints/{run_name}-best.pt"
        result = evaluate(checkpoint, cfg)
        record = {
            "seed": seed,
            "minutes": (time.time() - started) / 60.0,
            "best_epoch": summary.get("best_epoch"),
            "best_val_auroc": summary.get("best_val_auroc"),
            "eval": result,
        }
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({
            "seed": seed,
            "best_epoch": summary.get("best_epoch"),
            "best_val_auroc": summary.get("best_val_auroc"),
        }))


if __name__ == "__main__":
    main()
