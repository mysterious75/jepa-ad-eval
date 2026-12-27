"""D1/D2: train ONLY the JEPA predictor on a frozen random encoder.

D1: frozen random encoder (geometry cannot be damaged) + trainable predictor,
    scored by latent prediction error and by kNN on predicted embeddings.
D2: negative control - the same predictor trained on shuffled future targets;
    if it scores the same, the objective is not learning dynamics.

Train split only for fitting; val split for scoring (never test).
Output: data/processed_{dataset}/night4/night4_predictor.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_pipeline import load_metadata, load_split  # noqa: E402
from src.evaluation.eval_ad import embeddings  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import set_seed, split_conditions  # noqa: E402

STEPS = 300
BATCH = 256
LR = 1e-3


def knn(bank: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    d = np.sqrt(np.maximum((query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :]
                           - 2 * query @ bank.T, 0.0))
    idx = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
    return np.take_along_axis(d, idx, axis=1).mean(1)


def take(cond, idx):
    if cond is None:
        return None
    if isinstance(cond, tuple):
        return tuple(c[idx] for c in cond)
    return cond[idx]


def fit_predictor(z_ctx: torch.Tensor, z_fut: torch.Tensor, cond_emb, predictor,
                  steps: int = STEPS, seed: int = 0) -> dict:
    """Train the predictor to map context embeddings to (possibly shuffled) targets."""
    set_seed(seed)
    opt = torch.optim.AdamW(predictor.parameters(), lr=LR, weight_decay=1e-4)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(z_ctx), (BATCH,))
        ce = take(cond_emb, idx)
        pred = predictor(z_ctx[idx], ce)["h20"]
        loss = ((pred - z_fut[idx].mean(1)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    return {"final_loss": float(np.mean(losses[-20:])), "first_loss": float(np.mean(losses[:20]))}


def score_variants(model, bank_ctx, bank_fut, val_ctx, val_fut, bank_cond, val_cond) -> dict:
    with torch.no_grad():
        cond_b = model.condition_embedding(bank_cond)
        cond_v = model.condition_embedding(val_cond)
        pred_bank = model.predictor(bank_ctx, cond_b)["h20"].numpy()
        pred_val = model.predictor(val_ctx, cond_v)["h20"].numpy()
    z_bank = bank_fut.numpy().mean(1)
    z_val = val_fut.numpy().mean(1)
    surprise_bank = np.linalg.norm(pred_bank - z_bank, axis=1)
    surprise_val = np.linalg.norm(pred_val - z_val, axis=1)
    return {
        "surprise": surprise_val,  # absolute prediction error (no bank needed)
        "knn_pred": knn(pred_bank, pred_val, 5),
        "knn_target": knn(z_bank, z_val, 5),  # kNN on frozen target embeddings
        "surprise_bank_z": (surprise_val - surprise_bank.mean()) / (surprise_bank.std() + 1e-9),
    }, {"bank_surprise_mean": float(surprise_bank.mean()),
        "bank_surprise_std": float(surprise_bank.std())}


def run(dataset: str) -> dict:
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    meta = load_metadata(d)
    train = load_split("train", d)
    val = load_split("val", d)
    healthy = train["rul"] > cfg["data"]["healthy_rul"]
    val_clear = val["clear"].astype(bool)

    set_seed(42)
    model = build_model(cfg["model"], in_features=len(meta["features"]),
                        ema_momentum=cfg["train"]["ema_momentum"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.predictor.parameters():
        p.requires_grad_(True)

    with torch.no_grad():
        ctx_cond = split_conditions(train)
        bank_ctx = embeddings(model, torch.as_tensor(train["ctx"][healthy]), "ctx",
                             conditions=ctx_cond[healthy] if ctx_cond is not None else None)
        bank_fut = embeddings(model, torch.as_tensor(train["fut"][healthy]), "ema",
                              conditions=ctx_cond[healthy] if ctx_cond is not None else None)
        val_cond = split_conditions(val)
        val_ctx = embeddings(model, torch.as_tensor(val["ctx"]), "ctx", conditions=val_cond)
        val_fut = embeddings(model, torch.as_tensor(val["fut"]), "ema", conditions=val_cond)
    cond_bank = ctx_cond[torch.as_tensor(healthy)] if ctx_cond is not None else None

    out = {}
    for name, shuffle in (("D1_predictor_only", False), ("D2_shuffled_targets", True)):
        set_seed(42)
        model = build_model(cfg["model"], in_features=len(meta["features"]),
                            ema_momentum=cfg["train"]["ema_momentum"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.predictor.parameters():
            p.requires_grad_(True)
        z_fut_train = bank_fut.clone()
        if shuffle:
            z_fut_train = z_fut_train[torch.randperm(len(z_fut_train))]
        with torch.no_grad():
            cond_emb = model.condition_embedding(cond_bank) if cond_bank is not None else None
        train_stats = fit_predictor(bank_ctx, z_fut_train, cond_emb, model.predictor, seed=42)
        with torch.no_grad():
            scores, extra = score_variants(model, bank_ctx, bank_fut, val_ctx, val_fut,
                                           cond_bank, val_cond)
        res = {k: float(roc_auc_score(val["y"][val_clear], v[val_clear]))
               for k, v in scores.items() if v is not None}
        res.update(train_stats)
        res.update(extra)
        out[name] = res
        print(dataset, name, {k: round(v, 4) for k, v in res.items()}, flush=True)

    (d / "night4").mkdir(exist_ok=True)
    (d / "night4" / "night4_predictor.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["fd002", "fd004"]:
        run(ds)
