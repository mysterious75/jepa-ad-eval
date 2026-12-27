"""Phase 4c diagnostics: why does training degrade the frozen kNN score?

At the val-selected epoch (and at random init, epoch 0) measure the embedding
geometry of the EMA target encoder on the validation split:
  - effective rank / participation ratio (pooled embeddings),
  - mean and std of embedding norms,
  - regime geometry: KMeans(6 regimes) on train conditions, then silhouette of
    val embeddings by regime and between/within centroid-distance ratio.
Output: data/processed_{dataset}/night3/night3_geometry.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans  # noqa: I001  (sklearn must load before torch)
from sklearn.metrics import silhouette_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_pipeline import load_metadata, load_split  # noqa: E402
from src.evaluation.eval_ad import embeddings  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import effective_rank, participation_ratio, set_seed  # noqa: E402


def geometry(z: np.ndarray, regimes: np.ndarray | None) -> dict:
    norms = np.linalg.norm(z, axis=1)
    out = {
        "effective_rank": effective_rank(z),
        "participation_ratio": participation_ratio(z),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "per_dim_std": float(z.std(axis=0).mean()),
    }
    if regimes is not None and len(np.unique(regimes)) > 1:
        centroids = np.stack([z[regimes == r].mean(0) for r in np.unique(regimes)])
        within = np.mean([np.linalg.norm(z[regimes == r] - centroids[i], axis=1).mean()
                          for i, r in enumerate(np.unique(regimes))])
        between = np.mean([np.linalg.norm(a - b) for i, a in enumerate(centroids)
                           for b in centroids[i + 1:]])
        out["silhouette_regime"] = float(silhouette_score(z, regimes))
        out["between_over_within"] = float(between / max(within, 1e-9))
    return out


def main() -> None:
    for dataset in ("fd002", "fd004"):
        cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
        d = ROOT / "data" / f"processed_{dataset}"
        val = load_split("val", d)
        train = load_split("train", d)
        meta = load_metadata(d)
        val_cond = torch.as_tensor(val["conditions"]) if "conditions" in val else None
        if "conditions" in train:
            km = KMeans(n_clusters=6, random_state=0, n_init=10).fit(train["conditions"])
            regimes_val = km.predict(val["conditions"]) if "conditions" in val else None
        else:
            regimes_val = None
        out = {}
        for p in sorted((d / "night3").glob("night3_sweep_*_s*.json")):
            res = json.loads(p.read_text(encoding="utf-8"))
            seed, ep = res["seed"], res["selected_epoch"]
            ckpt = torch.load(ROOT / "data" / "checkpoints" / "night3" /
                              f"night3-{dataset}-s{seed}-ep{ep}.pt", map_location="cpu",
                              weights_only=False)
            model = build_model(ckpt["config"]["model"], in_features=len(ckpt["feature_names"]),
                                ema_momentum=ckpt["config"]["train"]["ema_momentum"])
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            with torch.no_grad():
                z = embeddings(model, torch.as_tensor(val["fut"]), "ema",
                               conditions=val_cond).mean(1).numpy()
            set_seed(seed)
            rand = build_model(ckpt["config"]["model"], in_features=len(ckpt["feature_names"]),
                               ema_momentum=ckpt["config"]["train"]["ema_momentum"])
            rand.eval()
            with torch.no_grad():
                z0 = embeddings(rand, torch.as_tensor(val["fut"]), "ema",
                                conditions=val_cond).mean(1).numpy()
            out[str(seed)] = {"selected_epoch": ep,
                              "trained": geometry(z, regimes_val),
                              "random_init": geometry(z0, regimes_val),
                              "knn5_val": res["val_auroc_knn5"],
                              "knn5_test": res["test"]["auroc_strict"]}
        (d / "night3" / "night3_geometry.json").write_text(json.dumps(out, indent=1),
                                                           encoding="utf-8")
        print(dataset, json.dumps({s: {"ep": r["selected_epoch"],
                                       "trained_er": round(r["trained"]["effective_rank"], 1),
                                       "rand_er": round(r["random_init"]["effective_rank"], 1),
                                       "trained_sil": round(r["trained"].get("silhouette_regime", float("nan")), 3),
                                       "rand_sil": round(r["random_init"].get("silhouette_regime", float("nan")), 3)}
                                      for s, r in out.items()}))


if __name__ == "__main__":
    main()
