"""Night 4 confirmation: the top-3 dev survivors, evaluated ONCE on locked test.

Survivors (from the pre-registered dev screen, docs/NIGHT4_PREREG.md):
  V1 bank500_k5 (B1)  - best dev variant above the best cheap baseline on both sets
  V2 jepa_k20 (A1)    - within 0.02 of the best baseline on both sets
  V3 fusion_valfit    - top dev score, optimistic by construction (weights fit on val)

Baselines: mean of 5 random-init encoders k5, the best single random init (s789,
chosen on val), raw future-window k5, mean MiniRocket k5. Paired engine bootstrap
(B from night2_gate, 2000), strict AUROC on the locked test engines.
Output: data/processed_{dataset}/night4/night4_confirm.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA  # noqa: I001
from sklearn.linear_model import LogisticRegression
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night2_gate import paired_bootstrap, pooled_auroc  # noqa: E402
from scripts.night4_screen import SEEDS, knn_scores, load_ckpt, pooled  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.training.train_jepa import set_seed  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402


def run(dataset: str) -> dict:
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    val = load_split("val", d)
    test = load_split("test", d)
    train = load_split("train", d)
    healthy = train["rul"] > 125
    bank_idx = np.where(healthy)[0]
    bank_fut = train["fut"][bank_idx]
    bank_cond = train["conditions"][bank_idx]
    in_features = train["fut"].shape[-1]
    ref = np.load(d / "night_baselines_scores.npz")
    mr = np.load(d / "night2_minirocket_scores.npz")
    sel = {s: json.loads((d / "night3" / f"night3_sweep_{dataset}_s{s}.json")
                         .read_text(encoding="utf-8"))["selected_epoch"] for s in SEEDS}

    def embed_all(model, split):
        return pooled(model, split["fut"], split["conditions"])

    z_tr, z_rnd = {}, {}
    for s in SEEDS:
        model = load_ckpt(dataset, s, sel[s], cfg["model"], cfg["train"]["ema_momentum"])
        z_tr[s] = {"val": embed_all(model, val), "test": embed_all(model, test),
                   "bank": pooled(model, bank_fut, bank_cond)}
        set_seed(s)
        rand = build_model(cfg["model"], in_features=in_features,
                           ema_momentum=cfg["train"]["ema_momentum"])
        rand.eval()
        z_rnd[s] = {"val": embed_all(rand, val), "test": embed_all(rand, test),
                    "bank": pooled(rand, bank_fut, bank_cond)}
        print(f"  [{dataset}] seed {s} embedded", flush=True)

    # variant scores on val (for fusion fit) and test
    rng = np.random.default_rng(0)
    sub = rng.choice(len(bank_idx), 500, replace=False)
    variants = {}
    for split_name, split in (("val", val), ("test", test)):
        v = {}
        v["V1_bank500_k5"] = np.mean([knn_scores(z_tr[s]["bank"][sub], z_tr[s][split_name], 5)
                                     for s in SEEDS], axis=0)
        v["V2_jepa_k20"] = np.mean([knn_scores(z_tr[s]["bank"], z_tr[s][split_name], 20)
                                   for s in SEEDS], axis=0)
        parts = [np.mean([knn_scores(z_tr[s]["bank"], z_tr[s][split_name], 5) for s in SEEDS], axis=0),
                 np.mean([knn_scores(z_rnd[s]["bank"], z_rnd[s][split_name], 5) for s in SEEDS], axis=0),
                 ref[f"raw_knn5_fut_single__{split_name}"],
                 np.mean([mr[f"minirocket_knn5_{s}__{split_name}"] for s in SEEDS], axis=0)]
        v["_parts"] = parts
        variants[split_name] = v
    m = val["clear"].astype(bool)
    Xv = np.stack([(p - p[m].mean()) / (p[m].std() + 1e-9)
                   for p in variants["val"]["_parts"]], 1)
    Xt = np.stack([(p - q[m].mean()) / (q[m].std() + 1e-9)
                   for p, q in zip(variants["test"]["_parts"], variants["val"]["_parts"])], 1)
    lr = LogisticRegression(max_iter=2000).fit(Xv[m], val["y"][m])
    variants["test"]["V3_fusion_valfit"] = lr.decision_function(Xt)

    baselines = {
        "base_rndenc_mean_k5": np.mean([knn_scores(z_rnd[s]["bank"], z_rnd[s]["test"], 5)
                                        for s in SEEDS], axis=0),
        "base_rndenc_s789_k5": ref["rndenc_knn5_789__test"],
        "base_raw_fut_k5": ref["raw_knn5_fut_single__test"],
        "base_minirocket_mean_k5": np.mean([mr[f"minirocket_knn5_{s}__test"] for s in SEEDS], axis=0),
    }
    rng_b = np.random.default_rng(0)
    out = {"dataset": dataset, "selected_epochs": {str(s): sel[s] for s in SEEDS}, "rows": {}}
    for name in ("V1_bank500_k5", "V2_jepa_k20", "V3_fusion_valfit"):
        sc = variants["test"][name]
        row = {"test_auroc": pooled_auroc(sc, test)}
        for bname, bs in baselines.items():
            row[bname] = paired_bootstrap(sc, bs, test, rng_b)
        out["rows"][name] = row
        print(f"[{dataset}] {name}: test {row['test_auroc']:.4f} "
              + " ".join(f"vs {b} {r['mean_diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
                         for b, r in row.items() if isinstance(r, dict)), flush=True)
    out["baselines"] = {b: pooled_auroc(s, test) for b, s in baselines.items()}
    print(f"[{dataset}] baselines", {b: round(v, 4) for b, v in out["baselines"].items()})
    (d / "night4").mkdir(exist_ok=True)
    (d / "night4" / "night4_confirm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["fd002", "fd004"]:
        run(ds)
