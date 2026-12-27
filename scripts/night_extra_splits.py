"""Phase E: robustness via two extra FD002 engine splits.

Generates new split files (seeds 7 and 2024) and matching configs with their own
processed dirs. The locked split and locked processed data are never touched.
JEPA/LSTM checkpoints from the locked split are NOT reused - their train engines
differ, which would leak or be meaningless; baselines are refit per split and one
LSTM-AE seed is retrained to keep the comparison honest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import assign_engine_splits

BASE_CONFIG = Path("configs/jepa_fd002.yaml")
SEEDS = (7, 2024)


def main() -> None:
    base = BASE_CONFIG.read_text(encoding="utf-8")
    for seed in SEEDS:
        mapping = assign_engine_splits(list(range(1, 261)), 180, 40, 40, seed=seed)
        split = {
            "locked": False,
            "created": "2026-12-20",
            "subset": "FD002",
            "protocol": "robustness-check (extra split, NOT the locked protocol)",
            "note": f"extra split for Phase E; locked split untouched; seed {seed}",
            "train": sorted(u for u, s in mapping.items() if s == "train"),
            "val": sorted(u for u, s in mapping.items() if s == "val"),
            "test": sorted(u for u, s in mapping.items() if s == "test"),
        }
        split_path = Path(f"data/processed/fixed_split_fd002_s{seed}.json")
        split_path.write_text(json.dumps(split, indent=1), encoding="utf-8")
        cfg = (
            base.replace("processed_dir: data/processed_fd002",
                         f"processed_dir: data/processed_fd002_s{seed}")
            .replace("split_file: data/processed/fixed_split_fd002.json",
                     f"split_file: data/processed/fixed_split_fd002_s{seed}.json")
            .replace("split_seed: 42", f"split_seed: {seed}")
        )
        Path(f"configs/jepa_fd002_s{seed}.yaml").write_text(cfg, encoding="utf-8")
        print(f"seed {seed}: train {len(split['train'])} val {len(split['val'])} test {len(split['test'])}")


if __name__ == "__main__":
    main()
