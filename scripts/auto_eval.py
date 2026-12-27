"""Evaluate the best checkpoint from a run and persist the full AD report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.evaluation.eval_ad import evaluate, markdown_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-evaluate a 1D-JEPA checkpoint")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--checkpoint", default="data/checkpoints/overnight-best.pt")
    parser.add_argument("--out", default="logs/auto_eval.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = evaluate(args.checkpoint, cfg)
    print(markdown_table(result))
    print(json.dumps(
        {"best_mode": result["best_mode"], "diagnostics": result["diagnostics"]}, indent=2
    ))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
