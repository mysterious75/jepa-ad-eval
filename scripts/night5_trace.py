"""W2: per-epoch geometry/health trace of JEPA training.

Trains with the standard recipe for N epochs and, every `every` epochs, records on the
validation split: effective rank, participation ratio, regime silhouette, embedding
norm, alignment (same-engine adjacent windows), uniformity, target-vs-online encoder
cosine drift, and val/test knn5 strict AUROC.

Usage: python scripts/night5_trace.py --dataset fd004 --epochs 20 --every 2 --tag base
Output: logs/night5_trace_{dataset}_{tag}.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans  # noqa: I001
from sklearn.metrics import silhouette_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.night3_sweep import score_knn, strict_auroc  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_metadata, load_split  # noqa: E402
from src.evaluation.eval_ad import embeddings  # noqa: E402
from src.models.jepa_1d import build_model, jepa_loss  # noqa: E402
from src.training.train_jepa import (effective_rank, participation_ratio,  # noqa: E402
                                     set_seed, split_conditions)


def alignment_uniformity(z: np.ndarray, engine: np.ndarray, order: np.ndarray,
                         rng: np.random.Generator) -> dict:
    """Alignment on same-engine adjacent windows, uniformity on a subsample."""
    by_engine = {}
    for i in np.argsort(engine, kind="stable"):
        by_engine.setdefault(engine[i], []).append(i)
    pairs = []
    for idx in by_engine.values():
        idx = np.array(idx)
        idx = idx[np.argsort(order[idx])]
        pairs.extend(zip(idx[:-1], idx[1:]))
    pairs = np.array(pairs)
    if len(pairs) > 5000:
        pairs = pairs[rng.choice(len(pairs), 5000, replace=False)]
    align = float(((z[pairs[:, 0]] - z[pairs[:, 1]]) ** 2).sum(1).mean())
    sub = z[rng.choice(len(z), min(1000, len(z)), replace=False)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    iu = np.triu_indices(len(sub), 1)
    unif = float(np.log(np.exp(-2.0 * d2[iu]).mean() + 1e-12))
    return {"alignment": align, "uniformity": unif}


def geometry(model, val: dict, regimes: np.ndarray, rng: np.random.Generator) -> dict:
    cond = split_conditions(val)
    with torch.no_grad():
        z = embeddings(model, torch.as_tensor(val["fut"]), "ema", conditions=cond).mean(1).numpy()
        z_on = embeddings(model, torch.as_tensor(val["fut"]), "ctx", conditions=cond).mean(1).numpy()
    norms = np.linalg.norm(z, axis=1)
    out = {"effective_rank": effective_rank(z), "participation_ratio": participation_ratio(z),
           "norm_mean": float(norms.mean()), "norm_std": float(norms.std())}
    if regimes is not None and len(np.unique(regimes)) > 1:
        out["silhouette_regime"] = float(silhouette_score(z, regimes))
    cos = (z * z_on).sum(1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(z_on, axis=1) + 1e-9)
    out["target_online_cosine"] = float(cos.mean())
    out.update(alignment_uniformity(z, val["engine"], val["end_cycle"], rng))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fd004")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(str(ROOT / "configs" / f"jepa_{args.dataset}.yaml"))
    t = cfg["train"]
    if args.ema is not None:
        t["ema_momentum"] = args.ema
    if args.lr is not None:
        t["lr_context"] = args.lr
    set_seed(args.seed)
    d = ROOT / "data" / f"processed_{args.dataset}"
    meta = load_metadata(d)
    train, val, test = load_split("train", d), load_split("val", d), load_split("test", d)
    healthy = train["rul"] > t.get("pretrain_min_rul", 60)
    ctx = torch.as_tensor(train["ctx"][healthy])
    fut = torch.as_tensor(train["fut"][healthy])
    train_cond = split_conditions(train)
    ctx_cond = train_cond[torch.as_tensor(healthy)] if train_cond is not None else None
    val_cond, test_cond = split_conditions(val), split_conditions(test)
    bank_mask = train["rul"] > cfg["data"]["healthy_rul"]
    bank_cond = train_cond[torch.as_tensor(bank_mask)] if train_cond is not None else None
    regimes = None
    if "conditions" in train:
        km = KMeans(n_clusters=6, random_state=0, n_init=10).fit(train["conditions"])
        regimes = km.predict(val["conditions"])

    model = build_model(cfg["model"], in_features=len(meta["features"]),
                        ema_momentum=t["ema_momentum"])
    opt = torch.optim.AdamW([
        {"params": list(model.context_encoder.parameters()), "lr": t["lr_context"]},
        {"params": list(model.predictor.parameters()), "lr": t["lr_predictor"]},
    ], weight_decay=t["weight_decay"])
    if getattr(model, "condition_encoder", None) is not None:
        opt.add_param_group({"params": list(model.condition_encoder.parameters()),
                             "lr": t["lr_context"]})
    log_path = ROOT / "logs" / f"night5_trace_{args.dataset}_{args.tag}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    start = time.time()

    def record(epoch: int) -> None:
        with torch.no_grad():
            bank = embeddings(model, torch.as_tensor(train["fut"][bank_mask]), "ema",
                              conditions=bank_cond).mean(1)
        val_s = score_knn(model, bank, val, torch.device("cpu"), val_cond)
        test_s = score_knn(model, bank, test, torch.device("cpu"), test_cond)
        rec = {"epoch": epoch, **geometry(model, val, regimes, rng),
               "val_knn5": strict_auroc(val_s, val), "test_knn5": strict_auroc(test_s, test),
               "minutes": (time.time() - start) / 60}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in rec.items()}), flush=True)

    record(0)
    for epoch in range(args.epochs):
        perm = torch.randperm(len(ctx))
        running = []
        for s in range(0, len(ctx), t["batch_size"]):
            idx = perm[s:s + t["batch_size"]]
            c, f = ctx[idx], fut[idx]
            cond = ctx_cond[idx] if ctx_cond is not None else None
            z_pred, z_target = model(c, f, cond)
            reg = (t.get("sadl_output_regularizer", "sigreg")
                   if t["regularizer"] == "sadl" else t["regularizer"])
            loss, _, _ = jepa_loss(z_pred, z_target, t["lambda_reg"], reg,
                                  lambda_cov=t.get("lambda_cov", 0.0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.context_encoder.parameters(), t["grad_clip"])
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), t["grad_clip"])
            opt.step()
            model.update_target()
            running.append(float(loss.detach()))
        if (epoch + 1) % args.every == 0:
            print(f"epoch {epoch + 1} loss {np.mean(running):.5f}", flush=True)
            record(epoch + 1)


if __name__ == "__main__":
    main()
