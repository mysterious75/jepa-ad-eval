"""Night 3: LSTM-AE reference with val selection restricted to epoch >= 5,
plus an untrained-LSTM control, under the same split/normalization/threshold.

Mirrors the fair LSTM-AE recipe (healthy-only training, val AUROC selection,
100 epochs) but with `min_epoch=5` so selection cannot land on a near-untrained
checkpoint. Scores are saved for the pre-registered paired analysis.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.models.baselines import LSTMDecoder, LSTMAEDetector  # noqa: E402


def strict(scores: np.ndarray, split: dict) -> float:
    m = split["clear"].astype(bool)
    y = split["y"][m]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores[m]))


def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else "fd002"
    seeds = [int(s) for s in (sys.argv[2:] or ["42", "123", "456", "789", "1011"])]
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    train = load_split("train", d)
    val = load_split("val", d)
    test = load_split("test", d)
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    out_dir = d / "night3"
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    summary = {}
    for seed in seeds:
        t0 = time.time()
        det = LSTMAEDetector(epochs=100, seed=seed, min_epoch=5).fit(
            train["ctx"][healthy],
            val_x=val["ctx"],
            val_mask=val["clear"].astype(bool),
            val_y=val["y"],
        )
        vs, ts = det.score(val["ctx"]), det.score(test["ctx"])
        scores[f"lstm_min5_{seed}__val"] = vs
        scores[f"lstm_min5_{seed}__test"] = ts
        summary[seed] = {
            "best_epoch": det.best_epoch_,
            "best_val_auroc": det.best_val_auroc_,
            "val_auroc": strict(vs, val),
            "test_auroc": strict(ts, test),
            "minutes": round((time.time() - t0) / 60, 2),
        }
        print(json.dumps({"seed": seed, **summary[seed]}), flush=True)
    torch.manual_seed(0)
    untrained = LSTMDecoder(train["ctx"].shape[-1], latent_dim=32, hidden=64).eval()
    with torch.no_grad():
        def score(x: np.ndarray) -> np.ndarray:
            xt = torch.as_tensor(x, dtype=torch.float32)
            return ((untrained(xt) - xt) ** 2).mean(dim=(1, 2)).numpy()
        vs, ts = score(val["ctx"]), score(test["ctx"])
    scores["lstm_untrained__val"] = vs
    scores["lstm_untrained__test"] = ts
    summary["untrained"] = {"val_auroc": strict(vs, val), "test_auroc": strict(ts, test)}
    for key in ("val__y", "val__clear", "test__y", "test__clear", "test__engine"):
        scores[key] = val[key] if key.startswith("val") else test[key]
    np.savez(out_dir / "night3_lstm_min5_scores.npz", **scores)
    (out_dir / "night3_lstm_min5.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"saved": str(out_dir / "night3_lstm_min5_scores.npz")}))


if __name__ == "__main__":
    main()
