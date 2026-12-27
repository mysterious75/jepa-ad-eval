"""Phase 0d: equal-budget loss ablation - JEPA vs reconstruction vs triplet vs random init.

Same encoder/predictor/optimizer/budget for every arm; only the objective differs:
- jepa:           project JEPA loss (normalized smooth-L1 + SIGReg + covariance, as trained)
- reconstruction: linear decoder from pooled prediction to the raw future window, MSE
- triplet:        pooled prediction closer to its own future target than to a shuffled one
- random_init:    no training (epoch-0 reference)
Every arm is scored with the same frozen kNN-5 on EMA target future embeddings.

Reduced budget on purpose (CPU): fewer epochs than the 200-epoch fair runs. This is a
relative diagnostic, not a final claim; all arms share the identical budget.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.night_baselines import knn5, metrics_for  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.evaluation.eval_ad import val_auroc_for  # noqa: E402
from src.models.jepa_1d import build_model, jepa_loss  # noqa: E402
from src.training.train_jepa import build_optimizer, lr_scale, set_seed, split_conditions  # noqa: E402

ARMS = ["jepa", "reconstruction", "triplet", "random_init"]


@torch.no_grad()
def pooled_target(model, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
    return model.encode_target(x, cond).mean(dim=1)


@torch.no_grad()
def evaluate(model, train, val, test, healthy_rul: float) -> dict:
    ref_idx = train["rul"] > healthy_rul
    cond_h = torch.as_tensor(train["conditions"][ref_idx])
    cond_v = torch.as_tensor(val["conditions"])
    cond_t = torch.as_tensor(test["conditions"])
    z_ref = pooled_target(model, torch.as_tensor(train["fut"][ref_idx]), cond_h).numpy()
    z_val = pooled_target(model, torch.as_tensor(val["fut"]), cond_v).numpy()
    z_test = pooled_target(model, torch.as_tensor(test["fut"]), cond_t).numpy()
    val_s, test_s = knn5(z_ref, z_val), knn5(z_ref, z_test)
    return {
        "val_auroc": val_auroc_for(val_s, val),
        "strict": metrics_for(val_s, test_s, val, test, "strict"),
        "relaxed": metrics_for(val_s, test_s, val, test, "relaxed"),
    }


def train_arm(model, arm: str, ctx, fut, cond, cfg: dict, epochs: int) -> dict:
    device = torch.device("cpu")
    optimizer = build_optimizer(model, cfg)
    decoder = None
    if arm == "reconstruction":
        decoder = torch.nn.Linear(model.embed_dim, fut.shape[1] * fut.shape[2]).to(device)
        optimizer.add_param_group({"params": list(decoder.parameters()),
                                   "lr": cfg["train"]["lr_predictor"], "weight_decay": 1e-2})
        optimizer.param_groups[-1]["base_lr"] = cfg["train"]["lr_predictor"]
    t = cfg["train"]
    history = []
    for epoch in range(epochs):
        scale = lr_scale(epoch, epochs, min(t["warmup_epochs"], max(1, epochs // 3)))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        perm = torch.randperm(len(ctx))
        running = []
        for start in range(0, len(ctx), t["batch_size"]):
            idx = perm[start:start + t["batch_size"]]
            c, f = ctx[idx], fut[idx]
            cd = cond[idx] if cond is not None else None
            z_pred, z_target = model(c, f, cd)
            if arm == "jepa":
                loss, _, _ = jepa_loss(z_pred, z_target, t["lambda_reg"], "sigreg",
                                      lambda_cov=t.get("lambda_cov", 0.0))
            elif arm == "reconstruction":
                pooled = model.pool_predictions(z_pred)
                recon = decoder(pooled).view(-1, fut.shape[1], fut.shape[2])
                loss = F.mse_loss(recon, f)
            elif arm == "triplet":
                a = F.normalize(model.pool_predictions(z_pred), dim=-1)
                p = F.normalize(model.pool_predictions(z_target), dim=-1)
                n = p[torch.roll(torch.arange(len(p)), 1)]
                loss = F.triplet_margin_loss(a, p, n, margin=0.2)
            else:
                raise ValueError(arm)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            optimizer.step()
            model.update_target()
            running.append(float(loss.detach()))
        history.append(float(np.mean(running)))
    return {"final_train_loss": history[-1] if history else None, "loss_history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_fd002.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 123, 456])
    parser.add_argument("--arms", nargs="*", default=ARMS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    out = Path(args.out or Path(data["processed_dir"]) / "night2_loss_ablation.json")
    train = load_split("train", data["processed_dir"])
    val = load_split("val", data["processed_dir"])
    test = load_split("test", data["processed_dir"])
    min_rul = cfg["train"].get("pretrain_min_rul", 60)
    healthy = train["rul"] > min_rul
    ctx = torch.as_tensor(train["ctx"][healthy])
    fut = torch.as_tensor(train["fut"][healthy])
    cond_all = split_conditions(train)
    cond = cond_all[torch.as_tensor(healthy)] if cond_all is not None else None

    result = {"config": args.config, "epochs": args.epochs,
              "note": "equal-budget loss ablation; reduced epochs on CPU; frozen kNN-5 scoring",
              "arms": {}}
    t0 = time.time()
    for arm in args.arms:
        result["arms"][arm] = {"seeds": {}}
        for seed in args.seeds:
            set_seed(seed)
            model = build_model(cfg["model"], in_features=train["ctx"].shape[-1],
                                ema_momentum=cfg["train"]["ema_momentum"])
            info = {"epochs": 0}
            if arm != "random_init":
                info = train_arm(model, arm, ctx, fut, cond, cfg, args.epochs)
                info["epochs"] = args.epochs
            model.eval()
            info.update(evaluate(model, train, val, test, data["healthy_rul"]))
            result["arms"][arm]["seeds"][str(seed)] = info
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(f"[{arm} seed {seed}] strict AUROC {info['strict']['auroc']:.4f} "
                  f"relaxed {info['relaxed']['auroc']:.4f} val {info['val_auroc']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for arm, entry in result["arms"].items():
        vals = [s["strict"]["auroc"] for s in entry["seeds"].values()]
        summary[arm] = {"strict_auroc_mean": float(np.mean(vals)),
                        "strict_auroc_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    result["summary"] = summary
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
