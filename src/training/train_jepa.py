"""Train 1D-JEPA on C-MAPSS FD001 with collapse monitoring."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.config import load_config
from src.data_pipeline import load_metadata, load_split
from src.models.jepa_1d import SADLRegularizer, build_model, jepa_loss, sigreg


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def split_conditions(split: dict, device: torch.device | None = None) -> torch.Tensor | None:
    if "conditions" not in split:
        return None
    tensor = torch.as_tensor(split["conditions"], dtype=torch.float32)
    return tensor.to(device) if device is not None else tensor


def build_optimizer(model, cfg: dict):
    t = cfg["train"]
    decay_ctx, nodecay_ctx, decay_pred, nodecay_pred = [], [], [], []
    for p in model.context_encoder.parameters():
        (decay_ctx if p.ndim > 1 else nodecay_ctx).append(p)
    for p in model.predictor.parameters():
        (decay_pred if p.ndim > 1 else nodecay_pred).append(p)
    groups = [
        {"params": decay_ctx, "lr": t["lr_context"], "weight_decay": t["weight_decay"]},
        {"params": nodecay_ctx, "lr": t["lr_context"], "weight_decay": 0.0},
        {"params": decay_pred, "lr": t["lr_predictor"], "weight_decay": t["weight_decay"]},
        {"params": nodecay_pred, "lr": t["lr_predictor"], "weight_decay": 0.0},
    ]
    if getattr(model, "condition_encoder", None) is not None:
        groups.append({
            "params": model.condition_encoder.parameters(),
            "lr": t["lr_predictor"],
            "weight_decay": t["weight_decay"],
        })
    opt = torch.optim.AdamW(groups)
    for group in opt.param_groups:
        group["base_lr"] = group["lr"]
    return opt


def lr_scale(epoch: int, total: int, warmup: int) -> float:
    if epoch < warmup:
        return (epoch + 1) / max(warmup, 1)
    progress = (epoch - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def effective_rank(z: np.ndarray) -> float:
    z = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    p = (s ** 2) / max((s ** 2).sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def participation_ratio(z: np.ndarray) -> float:
    """(sum eigenvalues)^2 / sum eigenvalues^2 of the covariance spectrum."""
    z = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    ev = s ** 2
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))


def variance_ratio(z: np.ndarray) -> float:
    """Share of total variance held by the top principal direction."""
    z = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    ev = s ** 2
    return float(ev[0] / max(ev.sum(), 1e-12))


@torch.no_grad()
def embed_context(
    model,
    ctx: torch.Tensor,
    batch: int = 256,
    conditions: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ctx), batch):
        cond = (
            conditions[i:i + batch].to(ctx.device) if conditions is not None else None
        )
        z = model.encode_context(ctx[i:i + batch], cond)
        out.append(z.mean(dim=1).cpu())
    model.train()
    return torch.cat(out).numpy()


def probe_metrics(model, split: dict, probe_engines: np.ndarray, eval_engines: np.ndarray,
                  device: torch.device, conditions: torch.Tensor | None = None) -> dict:
    ctx = torch.as_tensor(split["ctx"], device=device)
    emb = embed_context(model, ctx, conditions=conditions)
    engine = split["engine"]
    y = split["y"]
    tr = np.isin(engine, probe_engines)
    te = np.isin(engine, eval_engines)
    if y[tr].sum() == 0 or y[te].sum() == 0 or len(np.unique(y[tr])) < 2:
        return {"probe_balanced_acc": float("nan"), "probe_auroc": float("nan")}
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(emb[tr], y[tr])
    pred = clf.predict(emb[te])
    proba = clf.predict_proba(emb[te])[:, 1]
    return {
        "probe_balanced_acc": float(balanced_accuracy_score(y[te], pred)),
        "probe_auroc": float(roc_auc_score(y[te], proba)) if len(np.unique(y[te])) > 1 else float("nan"),
    }


@torch.no_grad()
def score_split(model, split: dict, device: torch.device, encoder: str = "ema",
                horizon_tokens: int | None = None,
                conditions: torch.Tensor | None = None) -> np.ndarray:
    model.eval()
    ctx = torch.as_tensor(split["ctx"], device=device)
    fut = torch.as_tensor(split["fut"], device=device)
    scores = []
    batch = 256
    for i in range(0, len(ctx), batch):
        c, f = ctx[i:i + batch], fut[i:i + batch]
        cond = (
            conditions[i:i + batch].to(device) if conditions is not None else None
        )
        cond_emb = model.condition_embedding(cond)
        z_pred = model.predictor(model.context_encoder(c, cond_emb), cond_emb)
        if encoder == "ema":
            z_target = model.target_encoder(f, cond_emb)
        elif encoder == "online":
            z_target = model.context_encoder(f, cond_emb)
        else:
            raise ValueError(encoder)
        if isinstance(z_pred, dict):
            losses = []
            for key, value in z_pred.items():
                target = model.pool_future_tokens(z_target, int(key[1:]))
                losses.append(
                    F.mse_loss(
                        F.normalize(value, dim=-1),
                        F.normalize(target, dim=-1),
                        reduction="none",
                    ).mean(dim=1)
                )
            scores.append(torch.stack(losses, dim=1).mean(dim=1).cpu())
            continue
        if horizon_tokens is not None:
            z_pred, z_target = z_pred[:, :horizon_tokens], z_target[:, :horizon_tokens]
        zp = F.normalize(z_pred, dim=-1)
        zt = F.normalize(z_target, dim=-1)
        scores.append(F.mse_loss(zp, zt, reduction="none").mean(dim=(1, 2)).cpu())
    model.train()
    return torch.cat(scores).numpy()


@torch.no_grad()
def embed_predicted(
    model,
    ctx: torch.Tensor,
    device: torch.device,
    batch: int = 256,
    conditions: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ctx), batch):
        cond = (
            conditions[i:i + batch].to(device) if conditions is not None else None
        )
        z = model.predict(ctx[i:i + batch].to(device), cond)
        out.append(model.pool_predictions(z).cpu())
    model.train()
    return torch.cat(out).numpy()


def fit_surprise_stats(
    model,
    ctx_healthy: torch.Tensor,
    device: torch.device,
    conditions: torch.Tensor | None = None,
):
    z = embed_predicted(model, ctx_healthy, device, conditions=conditions)
    lw = LedoitWolf().fit(z)
    mu = torch.as_tensor(lw.location_, dtype=torch.float32)
    prec = torch.as_tensor(lw.precision_, dtype=torch.float32)
    return mu, prec


def surprise_scores(
    model,
    split: dict,
    mu: torch.Tensor,
    prec: torch.Tensor,
    device: torch.device,
    conditions: torch.Tensor | None = None,
) -> np.ndarray:
    z = embed_predicted(
        model, torch.as_tensor(split["ctx"]), device, conditions=conditions
    )
    d = z - mu.numpy()
    return np.einsum("ij,jk,ik->i", d, prec.numpy(), d)


def val_auroc(model, val: dict, device, mu: torch.Tensor | None = None,
              prec: torch.Tensor | None = None, mode: str = "surprise",
              conditions: torch.Tensor | None = None) -> float:
    if mode == "surprise" and mu is not None:
        scores = surprise_scores(model, val, mu, prec, device, conditions)
    else:
        scores = score_split(model, val, device, conditions=conditions)
    mask = val["clear"].astype(bool)
    y = val["y"][mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores[mask]))


def threshold_from_val(model, val: dict, device, quantile: float, healthy_rul: float = 125.0,
                       mu: torch.Tensor | None = None, prec: torch.Tensor | None = None,
                       conditions: torch.Tensor | None = None) -> float:
    scores = (
        surprise_scores(model, val, mu, prec, device, conditions)
        if mu is not None
        else score_split(model, val, device, conditions=conditions)
    )
    healthy = val["rul"] > healthy_rul
    pool = scores[healthy] if healthy.sum() >= 20 else scores[val["rul"] > 60]
    return float(np.quantile(pool, quantile))


def save_checkpoint(path: Path, model, optimizer, epoch: int, cfg: dict, meta: dict,
                    metrics: dict, threshold: float, extra: dict | None = None) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "feature_names": meta["features"],
        "norm_mean": meta["mean"],
        "norm_std": meta["std"],
        "condition_features": meta.get("condition_features"),
        "condition_mean": meta.get("condition_mean"),
        "condition_std": meta.get("condition_std"),
        "context_len": meta["context_len"],
        "future_len": meta["future_len"],
        "threshold": threshold,
        "metrics": metrics,
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train(cfg: dict, run_name: str = "best") -> dict:
    t = cfg["train"]
    regularizer = t["regularizer"]
    endpoint_regularizer = (
        t.get("sadl_output_regularizer", "sigreg") if regularizer == "sadl" else regularizer
    )
    sadl = (
        SADLRegularizer(
            snr=float(t.get("sadl_snr", 9.0)),
            demand_alpha=float(t.get("sadl_demand_alpha", 0.0)),
        )
        if regularizer == "sadl"
        else None
    )
    lambda_sadl = float(t.get("lambda_sadl", 0.1))
    nan_recovery = bool(t.get("nan_recovery", False))
    max_minutes = t.get("max_minutes")
    log_jsonl = t.get("log_jsonl")
    nan_events = 0
    set_seed(t["seed"])
    device = get_device(t["device"])
    meta = load_metadata(cfg["data"]["processed_dir"])
    train_split = load_split("train", cfg["data"]["processed_dir"])
    val_split = load_split("val", cfg["data"]["processed_dir"])

    min_rul = t.get("pretrain_min_rul", 60)
    healthy = train_split["rul"] > min_rul
    ctx = torch.as_tensor(train_split["ctx"][healthy])
    fut = torch.as_tensor(train_split["fut"][healthy])
    ctx_val = torch.as_tensor(val_split["ctx"])
    fut_val = torch.as_tensor(val_split["fut"])
    healthy_stats_pool = torch.as_tensor(
        train_split["ctx"][train_split["rul"] > cfg["data"]["healthy_rul"]]
    )
    train_cond_all = split_conditions(train_split)
    val_cond = split_conditions(val_split, device)
    ctx_cond = train_cond_all[torch.as_tensor(healthy)] if train_cond_all is not None else None
    pool_cond = (
        train_cond_all[torch.as_tensor(train_split["rul"] > cfg["data"]["healthy_rul"])]
        if train_cond_all is not None
        else None
    )

    model = build_model(cfg["model"], in_features=len(meta["features"]),
                        ema_momentum=t["ema_momentum"]).to(device)
    optimizer = build_optimizer(model, cfg)

    val_engines = np.unique(val_split["engine"])
    rng = np.random.default_rng(t["seed"])
    shuffled = val_engines.copy()
    rng.shuffle(shuffled)
    probe_engines, eval_engines = shuffled[: len(shuffled) // 2], shuffled[len(shuffled) // 2:]

    ckpt_dir = Path("data/checkpoints")
    best_auroc = -np.inf
    best_epoch = -1
    history = []
    start_time = time.time()
    if log_jsonl:
        Path(log_jsonl).parent.mkdir(parents=True, exist_ok=True)
    output_reg_zero = None
    if sadl is not None:
        with torch.no_grad():
            gen = torch.Generator().manual_seed(0)
            output_reg_zero = sigreg(
                torch.zeros(min(t["batch_size"], 64), model.embed_dim, device=device),
                generator=gen,
            )

    for epoch in range(t["total_epochs"]):
        scale = lr_scale(epoch, t["total_epochs"], t["warmup_epochs"])
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        perm = torch.randperm(len(ctx))
        running = []
        for step, start in enumerate(range(0, len(ctx), t["batch_size"])):
            idx = perm[start:start + t["batch_size"]]
            c, f = ctx[idx].to(device), fut[idx].to(device)
            cond = ctx_cond[idx].to(device) if ctx_cond is not None else None
            if sadl is not None:
                z_pred, z_target, z_context = model(c, f, cond, return_context=True)
            else:
                z_pred, z_target = model(c, f, cond)
            loss, pred_loss, reg = jepa_loss(
                z_pred, z_target, t["lambda_reg"], endpoint_regularizer,
                lambda_cov=t.get("lambda_cov", 0.0),
            )
            sadl_value = None
            if sadl is not None:
                if isinstance(z_pred, dict):
                    z_lat = torch.cat([value for value in z_pred.values()], dim=0)
                else:
                    z_lat = z_pred.reshape(-1, z_pred.size(-1))
                sadl_value = sadl(z_context, z_lat, reg, output_reg_zero)
                loss = loss + lambda_sadl * sadl_value
            if not torch.isfinite(loss):
                if nan_recovery:
                    nan_events += 1
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.1
                        group["base_lr"] *= 0.1
                    optimizer.zero_grad(set_to_none=True)
                    print(json.dumps({"nan_recovery": nan_events, "epoch": epoch, "step": step}), flush=True)
                    continue
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.context_encoder.parameters(), t["grad_clip"])
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), t["grad_clip"])
            if getattr(model, "condition_encoder", None) is not None:
                torch.nn.utils.clip_grad_norm_(model.condition_encoder.parameters(), t["grad_clip"])
            optimizer.step()
            model.update_target()
            running.append(loss.detach().item())
            if (epoch * math.ceil(len(ctx) / t["batch_size"]) + step) % t["log_every"] == 0:
                entry = {
                    "step": step, "epoch": epoch,
                    "loss": round(float(loss.detach()), 5),
                    "pred": round(float(pred_loss.detach()), 5),
                    "reg": round(float(reg.detach()), 5),
                }
                if sadl_value is not None:
                    entry["sadl"] = round(float(sadl_value.detach()), 5)
                print(json.dumps(entry), flush=True)

        with torch.no_grad():
            z_pred, z_target = model(ctx_val.to(device), fut_val.to(device), val_cond)
            if isinstance(z_pred, dict):
                val_losses = [
                    F.smooth_l1_loss(
                        F.normalize(z_pred[key], dim=-1),
                        F.normalize(z_target[key], dim=-1),
                    )
                    for key in z_pred
                ]
                val_loss = float(torch.stack(val_losses).mean())
            else:
                val_loss = float(F.smooth_l1_loss(
                    F.normalize(z_pred, dim=-1), F.normalize(z_target, dim=-1)
                ))
        mu, prec = fit_surprise_stats(model, healthy_stats_pool, device, pool_cond)
        au = val_auroc(model, val_split, device, mu, prec, mode="surprise", conditions=val_cond)
        au_pred = val_auroc(model, val_split, device, conditions=val_cond)
        record = {"epoch": epoch, "train_loss": float(np.mean(running)), "val_loss": val_loss,
                  "val_auroc": au, "val_auroc_pred": au_pred, "lr_scale": scale}
        if epoch % t["probe_every"] == 0:
            pm = probe_metrics(
                model, val_split, probe_engines, eval_engines, device, val_cond
            )
            emb = embed_context(
                model, torch.as_tensor(val_split["ctx"], device=device),
                conditions=val_cond,
            )
            with torch.no_grad():
                zt = model.encode_target(fut_val.to(device), val_cond)
            record.update(pm)
            record["effective_rank"] = effective_rank(emb)
            record["participation_ratio"] = participation_ratio(emb)
            record["variance_ratio"] = variance_ratio(emb)
            record["per_dim_std"] = float(emb.std(axis=0).mean())
            record["target_norm"] = float(zt.norm(dim=-1).mean())
            with torch.no_grad():
                h_tokens = model.context_encoder(
                    torch.as_tensor(val_split["ctx"], device=device),
                    model.condition_embedding(val_cond),
                )
            h_flat = h_tokens.reshape(-1, h_tokens.size(-1)).detach().cpu().numpy()
            record["token_participation_ratio"] = participation_ratio(h_flat)
            record["token_variance_ratio"] = variance_ratio(h_flat)
            print(json.dumps({"monitor": {k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in record.items()}}), flush=True)
            if record["probe_balanced_acc"] == record["probe_balanced_acc"] and au == au:
                if record["probe_balanced_acc"] <= 0.55 and au < 0.55 and epoch > t["warmup_epochs"]:
                    print(json.dumps({"warning": "possible collapse: probe at chance while training",
                                      "epoch": epoch}), flush=True)
        history.append(record)
        if log_jsonl:
            with Path(log_jsonl).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        if au == au and au > best_auroc:
            best_auroc = au
            best_epoch = epoch
            threshold = threshold_from_val(
                model, val_split, device, cfg["eval"]["threshold_quantile"],
                cfg["data"]["healthy_rul"], mu=mu, prec=prec, conditions=val_cond,
            )
            save_checkpoint(ckpt_dir / f"{run_name}-best.pt", model, optimizer, epoch, cfg,
                            meta, record, threshold, extra={"surprise_mu": mu, "surprise_prec": prec})
        if (epoch + 1) % t["checkpoint_every"] == 0:
            save_checkpoint(ckpt_dir / f"{run_name}-last.pt", model, optimizer, epoch, cfg,
                            meta, record, float("nan"))
        if epoch >= t["min_epochs"] and epoch - best_epoch > t["patience"]:
            print(json.dumps({"early_stop": epoch, "best_epoch": best_epoch}), flush=True)
            break
        if max_minutes is not None and (time.time() - start_time) / 60.0 >= float(max_minutes):
            print(json.dumps({"time_budget_reached": True, "epoch": epoch}), flush=True)
            break

    summary = {
        "run_name": run_name,
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_auroc),
        "minutes": round((time.time() - start_time) / 60, 2),
        "nan_events": int(nan_events),
        "history": history,
    }
    with (ckpt_dir / f"{run_name}-history.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D-JEPA on C-MAPSS FD001")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--run-name", default="best")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--ema-momentum", type=float, default=None)
    parser.add_argument("--lambda-reg", type=float, default=None)
    parser.add_argument("--regularizer", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-rul", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["total_epochs"] = args.epochs
    if args.ema_momentum is not None:
        cfg["train"]["ema_momentum"] = args.ema_momentum
    if args.lambda_reg is not None:
        cfg["train"]["lambda_reg"] = args.lambda_reg
    if args.regularizer is not None:
        cfg["train"]["regularizer"] = args.regularizer
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.min_rul is not None:
        cfg["train"]["pretrain_min_rul"] = args.min_rul
    summary = train(cfg, run_name=args.run_name)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
