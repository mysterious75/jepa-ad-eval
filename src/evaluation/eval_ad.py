"""Evaluate a trained 1D-JEPA checkpoint for anomaly detection.

Score modes (all computed from the frozen encoder):
- pred_error_ema / pred_error_online: latent prediction error (MSE on normalized latents)
- latent_surprise: Mahalanobis distance of the predicted future embedding to the healthy manifold
- target_surprise_ema: Mahalanobis distance of the actual future embedding to the healthy manifold
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.config import load_config
from src.data_pipeline import load_metadata, load_split
from src.evaluation.metrics import summarize
from src.models.jepa_1d import build_model
from src.training.train_jepa import effective_rank, participation_ratio, variance_ratio


def load_model(checkpoint: str | Path, device: torch.device = torch.device("cpu")):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], in_features=len(ckpt["feature_names"]),
                        ema_momentum=cfg["train"]["ema_momentum"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def embeddings(
    model,
    x: torch.Tensor,
    encoder: str = "ema",
    batch: int = 256,
    conditions: torch.Tensor | None = None,
) -> torch.Tensor:
    enc = model.target_encoder if encoder == "ema" else model.context_encoder
    out = []
    for i in range(0, len(x), batch):
        cond = conditions[i:i + batch] if conditions is not None else None
        out.append(enc(x[i:i + batch], model.condition_embedding(cond)))
    return torch.cat(out)


@torch.no_grad()
def predicted(
    model,
    x: torch.Tensor,
    batch: int = 256,
    conditions: torch.Tensor | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    out = []
    for i in range(0, len(x), batch):
        cond = conditions[i:i + batch] if conditions is not None else None
        cond_emb = model.condition_embedding(cond)
        out.append(model.predictor(model.context_encoder(x[i:i + batch], cond_emb), cond_emb))
    if isinstance(out[0], dict):
        return {key: torch.cat([item[key] for item in out]) for key in out[0]}
    return torch.cat(out)


@torch.no_grad()
def predicted_pooled(
    model,
    x: torch.Tensor,
    batch: int = 256,
    conditions: torch.Tensor | None = None,
) -> torch.Tensor:
    z = predicted(model, x, batch, conditions)
    if isinstance(z, dict):
        return torch.stack([z[key] for key in z], dim=1).mean(dim=1)
    return z.mean(dim=1)


def maha_fit(z: torch.Tensor):
    lw = LedoitWolf().fit(z.numpy())
    return (torch.as_tensor(lw.location_, dtype=torch.float32),
            torch.as_tensor(lw.precision_, dtype=torch.float32))


def maha_score(z: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> np.ndarray:
    d = z - mu
    return torch.einsum("ij,jk,ik->i", d, prec, d).numpy()


def mse_score(z_pred: torch.Tensor, z_target: torch.Tensor, tokens: int | None = None) -> np.ndarray:
    if tokens is not None:
        z_pred, z_target = z_pred[:, :tokens], z_target[:, :tokens]
    err = F.mse_loss(
        F.normalize(z_pred, dim=-1), F.normalize(z_target, dim=-1), reduction="none"
    )
    return err.detach().mean(dim=tuple(range(1, err.ndim))).numpy()


def knn_score(z: torch.Tensor, reference: torch.Tensor, k: int = 5) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k).fit(reference.numpy())
    dist, _ = nn.kneighbors(z.numpy())
    return dist.mean(axis=1)


def compute_score_family(
    model,
    split: dict,
    stats: dict,
    conditions: torch.Tensor | None = None,
) -> dict:
    ctx = torch.as_tensor(split["ctx"])
    fut = torch.as_tensor(split["fut"])
    z_pred = predicted_pooled(model, ctx, conditions=conditions)
    z_ema = embeddings(model, fut, "ema", conditions=conditions).mean(1)
    return {
        "pred_error_ema": mse_score(z_pred, z_ema),
        "target_surprise_ema": maha_score(z_ema, *stats["target"]),
        "target_knn5": knn_score(z_ema, stats["target_raw"]),
    }


def fit_stats(
    model,
    healthy_ctx: torch.Tensor,
    healthy_fut: torch.Tensor,
    conditions: torch.Tensor | None = None,
) -> dict:
    z_target = embeddings(model, healthy_fut, "ema", conditions=conditions).mean(1)
    return {
        "target": maha_fit(z_target),
        "target_raw": z_target,
    }


def val_auroc_for(scores: np.ndarray, split: dict) -> float:
    mask = split["clear"].astype(bool)
    y = split["y"][mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores[mask]))


RELAXED_HEALTHY_RUL = 80
RELAXED_ANOMALY_RUL = 40


def relaxed_labels(rul: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phase-2 locked relaxed definition: healthy RUL>=80, anomaly RUL<40."""
    mask = (rul > RELAXED_HEALTHY_RUL) | (rul < RELAXED_ANOMALY_RUL)
    return mask, (rul < RELAXED_ANOMALY_RUL).astype(int)


def f1_optimal_threshold(scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    """Threshold maximizing point-wise F1 on labeled windows; NaN if degenerate."""
    s = np.asarray(scores)[mask]
    t = np.asarray(y)[mask].astype(int)
    if s.size == 0 or t.sum() == 0 or t.sum() == len(t):
        return float("nan")
    order = np.argsort(-s)
    s_sorted = s[order]
    t_sorted = t[order]
    tp = np.cumsum(t_sorted)
    fp = np.cumsum(1 - t_sorted)
    fn = t_sorted.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    best = int(np.argmax(f1))
    if best + 1 < len(s_sorted) and s_sorted[best + 1] < s_sorted[best]:
        return float((s_sorted[best] + s_sorted[best + 1]) / 2.0)
    return float(s_sorted[best])


def select_threshold(
    scores: np.ndarray,
    y: np.ndarray,
    clear_mask: np.ndarray,
    healthy_mask: np.ndarray,
    strategy: str,
    quantile: float,
) -> tuple[float, str]:
    if strategy == "f1_optimal":
        thr = f1_optimal_threshold(scores, y, clear_mask)
        if thr == thr:
            return thr, "f1_optimal"
    pool = scores[healthy_mask]
    if pool.size == 0:
        pool = scores
    return float(np.quantile(pool, quantile)), "quantile"


def evaluate(checkpoint: str, cfg: dict) -> dict:
    model, ckpt = load_model(checkpoint)
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])
    train_cond = torch.as_tensor(train["conditions"]) if "conditions" in train else None
    val_cond = torch.as_tensor(val["conditions"]) if "conditions" in val else None
    test_cond = torch.as_tensor(test["conditions"]) if "conditions" in test else None
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    stats = fit_stats(
        model,
        torch.as_tensor(train["ctx"][healthy]),
        torch.as_tensor(train["fut"][healthy]),
        train_cond[healthy] if train_cond is not None else None,
    )

    val_scores = compute_score_family(model, val, stats, conditions=val_cond)
    test_scores = compute_score_family(model, test, stats, conditions=test_cond)

    quantile = cfg["eval"]["threshold_quantile"]
    strategy = cfg["eval"].get("threshold_strategy", "quantile")
    healthy_val = val["rul"] > cfg["data"]["healthy_rul"]
    clear_val = val["clear"].astype(bool)
    clear_test = test["clear"].astype(bool)

    modes = {}
    relaxed_val_mask, relaxed_val_y = relaxed_labels(val["rul"])
    relaxed_test_mask, relaxed_test_y = relaxed_labels(test["rul"])
    for mode in val_scores:
        va = val_auroc_for(val_scores[mode], val)
        threshold, used = select_threshold(
            val_scores[mode], val["y"], clear_val, healthy_val, strategy, quantile
        )
        summary = summarize(
            test["y"][clear_test], test_scores[mode][clear_test], threshold,
            test["rul"][clear_test], test["engine"][clear_test], test["end_cycle"][clear_test],
            healthy_rul=cfg["data"]["healthy_rul"],
            anomaly_rul=cfg["data"]["anomaly_rul"],
            cycles_per_day=cfg["eval"].get("cycles_per_day"),
        )
        summary["val_auroc"] = va
        summary["threshold_strategy"] = used
        summary["auroc_all_windows"] = float(roc_auc_score(test["y"], test_scores[mode]))
        thr_relaxed = f1_optimal_threshold(val_scores[mode], relaxed_val_y, relaxed_val_mask)
        if thr_relaxed == thr_relaxed and relaxed_test_mask.any():
            relaxed_summary = summarize(
                relaxed_test_y[relaxed_test_mask], test_scores[mode][relaxed_test_mask],
                thr_relaxed,
                test["rul"][relaxed_test_mask], test["engine"][relaxed_test_mask],
                test["end_cycle"][relaxed_test_mask],
                healthy_rul=cfg["data"]["healthy_rul"],
                anomaly_rul=cfg["data"]["anomaly_rul"],
                cycles_per_day=cfg["eval"].get("cycles_per_day"),
            )
            summary["auroc_relaxed"] = relaxed_summary["auroc"]
            summary["auprc_relaxed"] = relaxed_summary["auprc"]
            summary["f1_relaxed"] = relaxed_summary["f1"]
        modes[mode] = summary

    best_mode = max(
        (m for m in modes if modes[m]["val_auroc"] == modes[m]["val_auroc"]),
        key=lambda m: modes[m]["val_auroc"],
    )

    horizons = {}
    with torch.no_grad():
        z_val_pred, z_val_target = model(
            torch.as_tensor(val["ctx"]), torch.as_tensor(val["fut"]), val_cond
        )
        z_test_pred, z_test_target = model(
            torch.as_tensor(test["ctx"]), torch.as_tensor(test["fut"]), test_cond
        )
    healthy_val_t = torch.as_tensor(healthy_val)
    if isinstance(z_val_pred, dict):
        for key in z_val_pred:
            vp, vt = z_val_pred[key], z_val_target[key]
            tp_, tt = z_test_pred[key], z_test_target[key]
            v_mse, t_mse = mse_score(vp, vt), mse_score(tp_, tt)
            candidates = {"mse": (v_mse, t_mse), "neg_mse": (-v_mse, -t_mse)}
            mu, prec = maha_fit(vt[healthy_val_t])
            candidates["maha_target"] = (maha_score(vt, mu, prec), maha_score(tt, mu, prec))
            mu_p, prec_p = maha_fit(vp[healthy_val_t])
            candidates["maha_pred"] = (
                maha_score(vp, mu_p, prec_p),
                maha_score(tp_, mu_p, prec_p),
            )
            scored = {name: val_auroc_for(val_s, val) for name, (val_s, _) in candidates.items()}
            best = max(scored, key=lambda n: scored[n] if scored[n] == scored[n] else -1.0)
            v_best, t_best = candidates[best]
            thr = float(np.quantile(v_best[healthy_val], quantile))
            horizons[key] = {
                "selected": best,
                "val_auroc": scored[best],
                "test_auroc": float(roc_auc_score(test["y"][clear_test], t_best[clear_test])),
                "test_auroc_all": float(roc_auc_score(test["y"], t_best)),
                "threshold": thr,
                "variants_val_auroc": scored,
            }
    else:
        for tokens in (1, 2, 5):
            v_mse = mse_score(z_val_pred, z_val_target, tokens)
            t_mse = mse_score(z_test_pred, z_test_target, tokens)
            sign = 1.0 if val_auroc_for(v_mse, val) >= 0.5 else -1.0
            h_val, h_test = sign * v_mse, sign * t_mse
            thr = float(np.quantile(h_val[healthy_val], quantile))
            horizons[f"{tokens}_tokens_{tokens * cfg['model']['patch_size']}_steps"] = {
                "selected": "mse" if sign > 0 else "neg_mse",
                "val_auroc": val_auroc_for(h_val, val),
                "test_auroc": float(roc_auc_score(test["y"][clear_test], h_test[clear_test])),
                "test_auroc_all": float(roc_auc_score(test["y"], h_test)),
                "threshold": thr,
            }

    ctx_val = torch.as_tensor(val["ctx"])
    with torch.no_grad():
        tok = model.context_encoder(ctx_val, model.condition_embedding(val_cond))
    tok_flat = tok.reshape(-1, tok.size(-1)).numpy()
    tok_pooled = tok.mean(1).numpy()
    diagnostics = {
        "token_effective_rank": effective_rank(tok_flat),
        "pooled_effective_rank": effective_rank(tok_pooled),
        "token_participation_ratio": participation_ratio(tok_flat),
        "pooled_participation_ratio": participation_ratio(tok_pooled),
        "token_variance_ratio": variance_ratio(tok_flat),
        "pooled_variance_ratio": variance_ratio(tok_pooled),
    }

    result = {
        "checkpoint": str(checkpoint),
        "epoch": int(ckpt.get("epoch", -1)),
        "routing": "ema_target",
        "best_mode": best_mode,
        "modes": modes,
        "horizons": horizons,
        "diagnostics": diagnostics,
    }
    return result


def export_serving(checkpoint: str, cfg: dict, out: str = "data/checkpoints/serving.pt") -> str:
    model, ckpt = load_model(checkpoint)
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    train_cond = torch.as_tensor(train["conditions"]) if "conditions" in train else None
    val_cond = torch.as_tensor(val["conditions"]) if "conditions" in val else None
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    healthy_val = val["rul"] > cfg["data"]["healthy_rul"]

    z_pred_train = predicted_pooled(
        model, torch.as_tensor(train["ctx"][healthy]),
        conditions=train_cond[healthy] if train_cond is not None else None,
    )
    z_target_train = embeddings(
        model, torch.as_tensor(train["fut"][healthy]), "ema",
        conditions=train_cond[healthy] if train_cond is not None else None,
    ).mean(1)
    lw_latent = LedoitWolf().fit(z_pred_train)
    lw_target = LedoitWolf().fit(z_target_train)
    mu_latent = torch.as_tensor(lw_latent.location_, dtype=torch.float32)
    prec_latent = torch.as_tensor(lw_latent.precision_, dtype=torch.float32)
    mu_target = torch.as_tensor(lw_target.location_, dtype=torch.float32)
    prec_target = torch.as_tensor(lw_target.precision_, dtype=torch.float32)

    z_pred_val = predicted_pooled(model, torch.as_tensor(val["ctx"]), conditions=val_cond)
    z_target_val = embeddings(
        model, torch.as_tensor(val["fut"]), "ema", conditions=val_cond
    ).mean(1)
    quantile = cfg["eval"]["threshold_quantile"]
    modes = {
        "latent_surprise": {
            "mu": mu_latent,
            "prec": prec_latent,
            "threshold": float(np.quantile(
                maha_score(z_pred_val, mu_latent, prec_latent)[healthy_val], quantile
            )),
        },
        "target_surprise": {
            "mu": mu_target,
            "prec": prec_target,
            "threshold": float(np.quantile(
                maha_score(z_target_val, mu_target, prec_target)[healthy_val], quantile
            )),
        },
    }
    payload = {
        "model_state": ckpt["model_state"],
        "config": ckpt["config"],
        "feature_names": ckpt["feature_names"],
        "norm_mean": ckpt["norm_mean"],
        "norm_std": ckpt["norm_std"],
        "condition_features": ckpt.get("condition_features"),
        "condition_mean": ckpt.get("condition_mean"),
        "condition_std": ckpt.get("condition_std"),
        "context_len": ckpt["context_len"],
        "future_len": ckpt["future_len"],
        "modes": modes,
        "source_checkpoint": str(checkpoint),
        "source_epoch": int(ckpt.get("epoch", -1)),
        "metrics": ckpt.get("metrics", {}),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return out


def markdown_table(result: dict) -> str:
    lines = ["| Score mode | Val AUROC | Test AUROC | AUPRC | F1 | PA-F1 | Detected | Median delay | False alerts/engine |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in result["modes"].items():
        mark = " *" if name == result["best_mode"] else ""
        lines.append(
            f"| {name}{mark} | {r['val_auroc']:.4f} | {r['auroc']:.4f} | {r['auprc']:.4f} | "
            f"{r['f1']:.4f} | {r['point_adjusted_f1']:.4f} | {r['engines_detected']}/{r['engines']} | "
            f"{r['median_detection_delay']} | {r['per_engine']:.2f} |"
        )
    lines.append("")
    lines.append("| Horizon | Val AUROC | Test AUROC |")
    lines.append("|---|---|---|")
    for name, r in result["horizons"].items():
        lines.append(f"| {name} | {r['val_auroc']:.4f} | {r['test_auroc']:.4f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 1D-JEPA anomaly detection")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    parser.add_argument("--checkpoint", default="data/checkpoints/best-best.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--export-serving", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = evaluate(args.checkpoint, cfg)
    print(markdown_table(result))
    print(json.dumps({"best_mode": result["best_mode"], "diagnostics": result["diagnostics"]}, indent=2))
    out = Path(args.out or "data/processed/jepa_eval.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.export_serving:
        path = export_serving(args.checkpoint, cfg)
        print(json.dumps({"serving_checkpoint": path}))


if __name__ == "__main__":
    main()
