"""Night 4 fresh-holdout check on FD001 (unused until Night 4).

V1 (bank500_k5), V2 (k20) and plain JEPA k5 vs the cheap baselines on the FD001
holdout split (data/processed_fd001/fixed_split_fd001.json), with a paired
engine bootstrap (B=2000). MiniRocket is skipped: sktime is not installed in
this environment (logged as a limitation).
One seed (42), epoch selected on val by the pre-registered rule.
Output: data/processed_fd001/night4/night4_holdout.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA  # noqa: I001
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night2_gate import paired_bootstrap, pooled_auroc  # noqa: E402
from scripts.night4_screen import SEEDS, knn_scores, load_ckpt, pooled  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import set_seed  # noqa: E402


def main() -> None:
    dataset = "fd001"
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    train = load_split("train", d)
    val = load_split("val", d)
    test = load_split("test", d)
    healthy = train["rul"] > 125
    bank_fut = train["fut"][healthy]
    bank_cond = train["conditions"][healthy]
    in_features = train["fut"].shape[-1]

    res = json.loads((d / "night3" / f"night3_sweep_{dataset}_s42.json")
                     .read_text(encoding="utf-8"))
    ep = res["selected_epoch"]
    model = load_ckpt(dataset, 42, ep, cfg["model"], cfg["train"]["ema_momentum"])
    z = {"bank": pooled(model, bank_fut, bank_cond),
         "val": pooled(model, val["fut"], val["conditions"]),
         "test": pooled(model, test["fut"], test["conditions"])}

    rnd = {}
    for s in SEEDS:
        set_seed(s)
        m = build_model(cfg["model"], in_features=in_features,
                        ema_momentum=cfg["train"]["ema_momentum"])
        m.eval()
        rnd[s] = {"bank": pooled(m, bank_fut, bank_cond),
                  "test": pooled(m, test["fut"], test["conditions"])}

    x_ref = np.ascontiguousarray(bank_fut.reshape(len(bank_fut), -1), np.float32)
    x_test = np.ascontiguousarray(test["fut"].reshape(len(test["fut"]), -1), np.float32)
    pca = PCA(n_components=32, random_state=0).fit(x_ref)

    rng = np.random.default_rng(0)
    sub = rng.choice(len(bank_fut), min(500, len(bank_fut)), replace=False)
    variants = {
        "V1_bank500_k5": knn_scores(z["bank"][sub], z["test"], 5),
        "V2_jepa_k20": knn_scores(z["bank"], z["test"], 20),
        "jepa_k5": knn_scores(z["bank"], z["test"], 5),
    }
    baselines = {
        "base_rndenc_mean_k5": np.mean([knn_scores(rnd[s]["bank"], rnd[s]["test"], 5)
                                       for s in SEEDS], axis=0),
        "base_raw_fut_k5": knn_scores(x_ref, x_test, 5),
        "base_pca32_k5": knn_scores(pca.transform(x_ref), pca.transform(x_test), 5),
    }
    rng_b = np.random.default_rng(0)
    out = {"dataset": dataset, "n_test_engines": int(len(np.unique(test["engine"]))),
           "selected_epoch": ep, "minirocket": "skipped (sktime not installed)",
           "rows": {}, "baselines": {}}
    for b, s in baselines.items():
        out["baselines"][b] = pooled_auroc(s, test)
    for v, sc in variants.items():
        row = {"test_auroc": pooled_auroc(sc, test)}
        for b, bs in baselines.items():
            row[b] = paired_bootstrap(sc, bs, test, rng_b)
        out["rows"][v] = row
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in out["baselines"].items()}, indent=1))
    for v, row in out["rows"].items():
        print(v, round(row["test_auroc"], 4),
              {b: (round(r["mean_diff"], 3), [round(x, 3) for x in r["ci95"]])
               for b, r in row.items() if isinstance(r, dict)})
    (d / "night4").mkdir(exist_ok=True)
    (d / "night4" / "night4_holdout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
