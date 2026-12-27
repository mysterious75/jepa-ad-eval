"""Phase B + pooling prep: extra baselines under the locked protocol.

Same locked engine split, same per-regime normalization, same val-only F1 threshold,
5 seeds for stochastic methods. Also stores per-window val/test scores so Phase D can
pool engines across FD002 and FD004.

Methods (all fit on healthy training windows only):
- raw_knn5_ctx / raw_knn5_fut : kNN (k=5, mean distance) on flattened normalized windows
- pca16_knn5_ctx / pca32_knn5_ctx : PCA fit on healthy train, then kNN in 16/32-dim space
- rndenc_knn5 : randomly initialized same-architecture JEPA encoder (EMA target), kNN, 5 seeds
- iforest : Isolation Forest, 5 seeds
- mahalanobis : Ledoit-Wolf Mahalanobis
Reference scores saved when checkpoints are given:
- jepa_knn5 : frozen mode target_knn5 from a JEPA checkpoint (seed 42)
- lstm_ae : LSTM-AE reconstruction error from a checkpoint (seed 42)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import (
    compute_score_family,
    embeddings,
    f1_optimal_threshold,
    fit_stats,
    load_model,
    relaxed_labels,
)
from src.evaluation.metrics import auprc, auroc, f1_at_threshold
from src.models.baselines import IsolationForestScorer, LSTMDecoder, MahalanobisScorer
from src.models.jepa_1d import build_model

SEEDS = [42, 123, 456, 789, 1011]
K = 5


def flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).astype(np.float32)


def knn5(ref: np.ndarray, query: np.ndarray) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=K).fit(ref)
    dist, _ = nn.kneighbors(query)
    return dist.mean(axis=1)


def metrics_for(scores_val: np.ndarray, scores_test: np.ndarray, val: dict,
                test: dict, definition: str) -> dict:
    if definition == "strict":
        mask_val = val["clear"].astype(bool)
        y_val = val["y"].astype(int)
        mask_test = test["clear"].astype(bool)
        y_test = test["y"].astype(int)
    else:
        mask_val, y_val = relaxed_labels(val["rul"])
        mask_test, y_test = relaxed_labels(test["rul"])
    threshold = f1_optimal_threshold(scores_val, y_val, mask_val)
    yt, st = y_test[mask_test], scores_test[mask_test]
    return {
        "auroc": auroc(yt, st),
        "auprc": auprc(yt, st),
        "f1": f1_at_threshold(yt, st, threshold),
        "threshold": float(threshold),
        "n_windows": int(len(yt)),
        "n_anomalous": int(yt.sum()),
    }


def mean_std(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "values": arr.tolist(),
    }


def aggregate(records: dict) -> dict:
    out = {}
    first = next(iter(records.values()))
    for definition in ("strict", "relaxed"):
        out[definition] = {
            key: mean_std([r[definition][key] for r in records.values()])
            for key in first[definition]
            if key not in ("n_windows", "n_anomalous")
        }
        out[definition]["n_windows"] = first[definition]["n_windows"]
        out[definition]["n_anomalous"] = first[definition]["n_anomalous"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--prefix", default="night_baselines")
    parser.add_argument("--jepa-checkpoint", default=None)
    parser.add_argument("--lstm-checkpoint", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    out_dir = Path(args.out_dir or data["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_split("train", data["processed_dir"])
    val = load_split("val", data["processed_dir"])
    test = load_split("test", data["processed_dir"])
    healthy = train["rul"] > data["healthy_rul"]

    ctx_h, fut_h = flat(train["ctx"][healthy]), flat(train["fut"][healthy])
    ctx_v, ctx_t = flat(val["ctx"]), flat(test["ctx"])
    fut_v, fut_t = flat(val["fut"]), flat(test["fut"])

    results: dict[str, dict] = {}
    scores_npz: dict[str, np.ndarray] = {}

    def record(name: str, val_s: np.ndarray, test_s: np.ndarray,
               seed: int | None = None) -> None:
        entry = results.setdefault(name, {"seeded": seed is not None, "per_seed": {}})
        key = "single" if seed is None else str(seed)
        entry["per_seed"][key] = {
            "strict": metrics_for(val_s, test_s, val, test, "strict"),
            "relaxed": metrics_for(val_s, test_s, val, test, "relaxed"),
        }
        scores_npz[f"{name}_{key}__val"] = np.asarray(val_s, dtype=np.float64)
        scores_npz[f"{name}_{key}__test"] = np.asarray(test_s, dtype=np.float64)

    t0 = time.time()
    record("raw_knn5_ctx", knn5(ctx_h, ctx_v), knn5(ctx_h, ctx_t))
    record("raw_knn5_fut", knn5(fut_h, fut_v), knn5(fut_h, fut_t))
    for k in (16, 32):
        pca = PCA(n_components=k, random_state=0).fit(ctx_h)
        record(f"pca{k}_knn5_ctx", knn5(pca.transform(ctx_h), pca.transform(ctx_v)),
               knn5(pca.transform(ctx_h), pca.transform(ctx_t)))
    print(f"[{data['subset']}] raw/pca done at {time.time() - t0:.0f}s", flush=True)

    cond_h = torch.as_tensor(train["conditions"][healthy])
    cond_v = torch.as_tensor(val["conditions"])
    cond_t = torch.as_tensor(test["conditions"])
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = build_model(cfg["model"], in_features=train["ctx"].shape[-1],
                            ema_momentum=cfg["train"]["ema_momentum"]).eval()
        with torch.no_grad():
            z_ref = embeddings(model, torch.as_tensor(train["fut"][healthy]), "ema",
                               conditions=cond_h).mean(1)
            z_val = embeddings(model, torch.as_tensor(val["fut"]), "ema",
                               conditions=cond_v).mean(1)
            z_test = embeddings(model, torch.as_tensor(test["fut"]), "ema",
                                conditions=cond_t).mean(1)
        record("rndenc_knn5", knn5(z_ref.numpy(), z_val.numpy()),
               knn5(z_ref.numpy(), z_test.numpy()), seed=seed)

        iforest = IsolationForestScorer(seed=seed).fit(train["ctx"][healthy])
        record("iforest", iforest.score(val["ctx"]), iforest.score(test["ctx"]), seed=seed)
        print(f"[{data['subset']}] seed {seed} done at {time.time() - t0:.0f}s", flush=True)

    maha = MahalanobisScorer().fit(train["ctx"][healthy])
    record("mahalanobis", maha.score(val["ctx"]), maha.score(test["ctx"]))

    if args.jepa_checkpoint and Path(args.jepa_checkpoint).exists():
        model, _ = load_model(args.jepa_checkpoint)
        stats = fit_stats(model, torch.as_tensor(train["ctx"][healthy]),
                          torch.as_tensor(train["fut"][healthy]), cond_h)
        record(
            "jepa_knn5",
            compute_score_family(model, val, stats, conditions=cond_v)["target_knn5"],
            compute_score_family(model, test, stats, conditions=cond_t)["target_knn5"],
        )
        print(f"[{data['subset']}] jepa knn5 scored", flush=True)
    else:
        print(f"[{data['subset']}] jepa checkpoint not available - skipped", flush=True)

    if args.lstm_checkpoint and Path(args.lstm_checkpoint).exists():
        state = torch.load(args.lstm_checkpoint, map_location="cpu", weights_only=True)
        lstm = LSTMDecoder(train["ctx"].shape[-1], latent_dim=32, hidden=64)
        lstm.load_state_dict(state)
        lstm.eval()

        def lstm_score(x: np.ndarray) -> np.ndarray:
            xt = torch.as_tensor(x, dtype=torch.float32)
            with torch.no_grad():
                return ((lstm(xt) - xt) ** 2).mean(dim=(1, 2)).numpy()

        record("lstm_ae", lstm_score(val["ctx"]), lstm_score(test["ctx"]))
        print(f"[{data['subset']}] lstm-ae scored", flush=True)
    else:
        print(f"[{data['subset']}] lstm checkpoint not available - skipped", flush=True)

    scores_npz.update({
        "val__y": val["y"], "val__rul": val["rul"], "val__engine": val["engine"],
        "val__end_cycle": val["end_cycle"], "val__clear": val["clear"],
        "test__y": test["y"], "test__rul": test["rul"], "test__engine": test["engine"],
        "test__end_cycle": test["end_cycle"], "test__clear": test["clear"],
    })
    np.savez_compressed(out_dir / f"{args.prefix}_scores.npz", **scores_npz)

    methods = {}
    for name, entry in results.items():
        methods[name] = {
            "seeded": entry["seeded"],
            "seeds": list(entry["per_seed"]) if entry["seeded"] else ["single"],
            "per_seed": entry["per_seed"],
            **aggregate(entry["per_seed"]),
        }
    out = {
        "config": args.config,
        "subset": data["subset"],
        "protocol": ("locked: fixed engine split, per-regime normalized windows, "
                     "val-only F1-optimal threshold, strict + relaxed labels"),
        "split_counts": {
            split: int(len(d["y"])) for split, d in (("train", train), ("val", val), ("test", test))
        },
        "methods": methods,
        "notes": [
            "kNN = mean Euclidean distance to k=5 neighbors in the stated space, fit on healthy training windows only.",
            "rndenc_knn5 uses the same JEPA architecture but random initialization; knn reference = healthy train fut embeddings.",
            "npz stores seed-42 scores for seeded methods; JSON holds the 5-seed mean/std.",
            "No PA-F1 reported per directive; AUROC/AUPRC/raw F1 only.",
        ],
    }
    out_path = out_dir / f"{args.prefix}.json"
    out_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out_path), "elapsed_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
