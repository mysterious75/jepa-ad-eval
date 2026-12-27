"""Night 3: short-training sweep with val-knn5-only epoch selection.

Pre-registered in docs/NIGHT3_PREREG.md:
- constant LR after 2-epoch warmup (no cosine depending on a 200-epoch budget),
- epoch grid selected per seed by VAL strict AUROC of the frozen target_knn5 score,
- test metrics are recorded at every grid epoch for analysis but never used for selection.

Usage:
  python scripts/night3_sweep.py --dataset fd002 --seeds 42 123 --grid 5 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr

from src.config import load_config
from src.data_pipeline import load_metadata, load_split
from src.evaluation.eval_ad import embeddings, knn_score, relaxed_labels
from src.models.jepa_1d import build_model, jepa_loss
from src.training.train_jepa import build_optimizer, get_device, set_seed, split_conditions


def lr_scale_constant(epoch: int, warmup: int) -> float:
    """Linear warmup, then constant LR (pre-registered; no cosine)."""
    return min(1.0, (epoch + 1) / max(warmup, 1))


def strict_auroc(scores: np.ndarray, split: dict) -> float:
    mask = split["clear"].astype(bool)
    y = split["y"][mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores[mask]))


def spearman_by_engine(scores: np.ndarray, split: dict, engines: np.ndarray | None = None) -> dict:
    """Median per-engine Spearman(score, RUL); negative = higher score when RUL lower."""
    engine = split["engine"]
    rul = split["rul"]
    vals = {}
    for e in np.unique(engine):
        if engines is not None and e not in engines:
            continue
        m = engine == e
        if m.sum() < 5 or len(np.unique(rul[m])) < 2:
            continue
        rho = spearmanr(scores[m], rul[m]).statistic
        if rho == rho:
            vals[int(e)] = float(rho)
    arr = np.array(list(vals.values()))
    return {
        "median": float(np.median(arr)) if arr.size else float("nan"),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "frac_negative": float((arr < 0).mean()) if arr.size else float("nan"),
        "n_engines": int(arr.size),
    }


def test_metrics(scores: np.ndarray, test: dict) -> dict:
    clear = test["clear"].astype(bool)
    rel_mask, rel_y = relaxed_labels(test["rul"])
    out = {
        "auroc_strict": strict_auroc(scores, test),
        "auroc_all": float(roc_auc_score(test["y"], scores)),
        "auprc_strict": float(average_precision_score(test["y"][clear], scores[clear])),
        "spearman": spearman_by_engine(scores, test),
    }
    if rel_mask.any() and len(np.unique(rel_y[rel_mask])) > 1:
        out["auroc_relaxed"] = float(roc_auc_score(rel_y[rel_mask], scores[rel_mask]))
    else:
        out["auroc_relaxed"] = float("nan")
    return out


def score_knn(model, bank: torch.Tensor, split: dict, device, conditions=None) -> np.ndarray:
    ctx_fut = torch.as_tensor(split["fut"])
    cond = conditions
    z = embeddings(model, ctx_fut, "ema", conditions=cond).mean(1)
    return knn_score(z, bank, k=5)


def run_one(cfg: dict, seed: int, grid: list[int], out_dir: Path, ckpt_dir: Path,
            device: torch.device, log_path: Path) -> dict:
    t = cfg["train"]
    warmup = 2
    total = max(grid)
    set_seed(seed)
    meta = load_metadata(cfg["data"]["processed_dir"])
    train = load_split("train", cfg["data"]["processed_dir"])
    val = load_split("val", cfg["data"]["processed_dir"])
    test = load_split("test", cfg["data"]["processed_dir"])

    min_rul = t.get("pretrain_min_rul", 60)
    healthy_train = train["rul"] > min_rul
    bank_mask = train["rul"] > cfg["data"]["healthy_rul"]
    ctx = torch.as_tensor(train["ctx"][healthy_train])
    fut = torch.as_tensor(train["fut"][healthy_train])
    train_cond_all = split_conditions(train)
    ctx_cond = train_cond_all[torch.as_tensor(healthy_train)] if train_cond_all is not None else None
    val_cond = split_conditions(val)
    test_cond = split_conditions(test)

    model = build_model(cfg["model"], in_features=len(meta["features"]),
                        ema_momentum=t["ema_momentum"]).to(device)
    optimizer = build_optimizer(model, cfg)
    records = []
    start = time.time()
    eval_set = set(grid) | {0}
    bank_cond_all = train_cond_all[torch.as_tensor(bank_mask)] if train_cond_all is not None else None

    def eval_epoch(epoch_no: int, save_ckpt: bool = True) -> dict:
        with torch.no_grad():
            bank = embeddings(model, torch.as_tensor(train["fut"][bank_mask]), "ema",
                              conditions=bank_cond_all).mean(1)
        val_scores = score_knn(model, bank, val, device, val_cond)
        test_scores = score_knn(model, bank, test, device, test_cond)
        rec = {"epoch": epoch_no, "val_auroc_knn5": strict_auroc(val_scores, val),
               "test": test_metrics(test_scores, test), "bank_size": int(len(bank))}
        if save_ckpt and epoch_no > 0:
            ckpt = ckpt_dir / f"night3-{cfg['data']['subset'].lower()}-s{seed}-ep{epoch_no}.pt"
            torch.save({"model_state": model.state_dict(), "epoch": epoch_no,
                        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                        "feature_names": meta["features"], "seed": seed}, ckpt)
            rec["checkpoint"] = str(ckpt)
        return rec

    records.append(eval_epoch(0, save_ckpt=False))

    for epoch in range(total):
        scale = lr_scale_constant(epoch, warmup)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale
        perm = torch.randperm(len(ctx))
        running = []
        for s in range(0, len(ctx), t["batch_size"]):
            idx = perm[s:s + t["batch_size"]]
            c, f = ctx[idx].to(device), fut[idx].to(device)
            cond = ctx_cond[idx].to(device) if ctx_cond is not None else None
            z_pred, z_target = model(c, f, cond)
            endpoint_reg = (
                t.get("sadl_output_regularizer", "sigreg") if t["regularizer"] == "sadl"
                else t["regularizer"]
            )
            loss, pred_loss, reg = jepa_loss(z_pred, z_target, t["lambda_reg"], endpoint_reg,
                                            lambda_cov=t.get("lambda_cov", 0.0))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.context_encoder.parameters(), t["grad_clip"])
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), t["grad_clip"])
            if getattr(model, "condition_encoder", None) is not None:
                torch.nn.utils.clip_grad_norm_(model.condition_encoder.parameters(), t["grad_clip"])
            optimizer.step()
            model.update_target()
            running.append(float(loss.detach()))

        epoch_no = epoch + 1  # 1-indexed epoch completed
        rec = {"epoch": epoch_no, "train_loss": float(np.mean(running)), "lr_scale": scale}
        if epoch_no in eval_set:
            rec.update(eval_epoch(epoch_no))
        records.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, **rec}) + "\n")
        print(json.dumps({"seed": seed, "epoch": epoch_no,
                          "train_loss": round(rec["train_loss"], 5),
                          "val_knn5": round(rec.get("val_auroc_knn5", float("nan")), 4),
                          "test_knn5": round(rec.get("test", {}).get("auroc_strict", float("nan")), 4)}),
              flush=True)

    grid_recs = [r for r in records if "val_auroc_knn5" in r and r["epoch"] in grid]
    best = max(grid_recs, key=lambda r: (r["val_auroc_knn5"] if r["val_auroc_knn5"] == r["val_auroc_knn5"] else -1))
    selected_epoch = best["epoch"]
    for r in grid_recs:
        if r["epoch"] != selected_epoch:
            ckpt = Path(r["checkpoint"])
            if ckpt.exists():
                ckpt.unlink()
    out = {
        "seed": seed, "grid": grid, "selected_epoch": selected_epoch,
        "selected_by": "val strict AUROC of target_knn5 (pre-registered)",
        "val_auroc_knn5": best["val_auroc_knn5"],
        "test": best["test"],
        "minutes": round((time.time() - start) / 60, 2),
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"night3_sweep_{cfg['data']['subset'].lower()}_s{seed}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["fd001", "fd002", "fd003", "fd004", "msl", "smap", "tsbad"],
                        required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1011])
    parser.add_argument("--grid", type=int, nargs="+", default=[5, 10, 20, 30, 50])
    parser.add_argument("--device", default=None)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    for dataset in args.datasets:
        cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
        if args.device:
            cfg["train"]["device"] = args.device
        device = get_device(cfg["train"]["device"])
        out_dir = ROOT / "data" / f"processed_{dataset}" / "night3"
        ckpt_dir = ROOT / "data" / "checkpoints" / "night3"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_path = ROOT / "logs" / f"night3_sweep_{dataset}{args.tag}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"device": str(device), "dataset": dataset, "seeds": args.seeds,
                          "grid": args.grid}), flush=True)
        for seed in args.seeds:
            res = run_one(cfg, seed, args.grid, out_dir, ckpt_dir, device, log_path)
            print(json.dumps({"seed": seed, "selected_epoch": res["selected_epoch"],
                              "val_knn5": res["val_auroc_knn5"],
                              "test_strict": res["test"]["auroc_strict"],
                              "minutes": res["minutes"]}), flush=True)


if __name__ == "__main__":
    main()
