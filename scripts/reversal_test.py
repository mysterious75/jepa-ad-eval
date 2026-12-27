"""Empirical reversal test (Chen 2026, jsmy-CTH/predictive-representations, Paper I).

Two encoders A and B of equal width see the same present window. Each predicts its
own future features with the best affine predictor. The paper shows the winner on
self-prediction can lose when both are scored on the winner's future features
(L_AB < L_BB < L_AA < L_BA), so the ranking reverses without any external task.

Protocol (one run, pre-declared here): for each pair of encoders
(A, B) in {(JEPA, random), (JEPA, residual), (random, residual)}:
- present = ctx window, future = fut window, FD002 locked split;
- features z-scored on train, ridge predictor (lambda=1e-3) fitted on train;
- squared error on the test engines for the four combinations AA, AB, BA, BB;
- reversal = 1 if the self-prediction winner is beaten on its own target by the
  other encoder (the exact phenomenon of the paper), else 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data_pipeline import load_split
from src.evaluation.eval_ad import embeddings, load_model
from src.models.jepa_1d import build_model

LAMBDA = 1e-3


def encode_jepa(model, x, cond):
    return embeddings(model, x, "ema", conditions=cond).mean(1).numpy()


def fit_ridge(p, t, lam=LAMBDA):
    p = np.concatenate([p, np.ones((len(p), 1))], 1)
    w = np.linalg.solve(p.T @ p + lam * np.eye(p.shape[1]), p.T @ t)
    return w


def apply_ridge(w, p):
    return np.concatenate([p, np.ones((len(p), 1))], 1) @ w


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    data_dir = cfg["data"]["processed_dir"]
    train = load_split("train", data_dir)
    test = load_split("test", data_dir)
    mask = test["clear"].astype(bool)

    cond_tr = torch.as_tensor(train["conditions"])
    cond_te = torch.as_tensor(test["conditions"])[mask]
    ctx_tr = torch.as_tensor(train["ctx"])
    fut_tr = torch.as_tensor(train["fut"])
    ctx_te = torch.as_tensor(test["ctx"])[mask]
    fut_te = torch.as_tensor(test["fut"])[mask]

    jepa, ckpt = load_model("data/checkpoints/fair_jepa_seed42-best.pt")
    torch.manual_seed(0)
    rnd = build_model(ckpt["config"]["model"], in_features=len(ckpt["feature_names"]),
                      ema_momentum=ckpt["config"]["train"]["ema_momentum"])

    from sklearn.cluster import KMeans
    st = train["conditions"].astype(np.float64)
    km = KMeans(6, n_init=3, random_state=0).fit(st)
    reg_tr = km.predict(st)
    means = np.stack([train["ctx"][reg_tr == r].mean((0, 1)) for r in range(6)])

    def residual_feat(x, cond):
        ss = x.numpy().astype(np.float64)
        k = km.predict(cond.numpy().astype(np.float64))
        res = ss.mean(1) - means[k]
        return np.concatenate([res, ss.std(1)], 1)

    with torch.no_grad():
        feats = {
            "jepa": (encode_jepa(jepa, ctx_tr, cond_tr), encode_jepa(jepa, fut_tr, cond_tr),
                     encode_jepa(jepa, ctx_te, cond_te), encode_jepa(jepa, fut_te, cond_te)),
            "random": (encode_jepa(rnd, ctx_tr, cond_tr), encode_jepa(rnd, fut_tr, cond_tr),
                       encode_jepa(rnd, ctx_te, cond_te), encode_jepa(rnd, fut_te, cond_te)),
            "residual": (residual_feat(ctx_tr, cond_tr), residual_feat(fut_tr, cond_tr),
                         residual_feat(ctx_te, cond_te), residual_feat(fut_te, cond_te)),
        }

    width = feats["jepa"][0].shape[1]
    for k in feats:
        arrs = []
        for a in feats[k]:
            if a.shape[1] < width:
                a = np.concatenate([a, np.zeros((len(a), width - a.shape[1]))], 1)
            arrs.append(a)
        feats[k] = arrs

    def std_fit(a):
        mu, sd = a.mean(0), a.std(0) + 1e-8
        return mu, sd

    results = {}
    pairs = [("jepa", "random"), ("jepa", "residual"), ("random", "residual")]
    reversals = 0
    for a, b in pairs:
        pa_tr, ta_tr, pa_te, ta_te = feats[a]
        pb_tr, tb_tr, pb_te, tb_te = feats[b]
        mu_a, sd_a = std_fit(np.concatenate([pa_tr, ta_tr]))
        mu_b, sd_b = std_fit(np.concatenate([pb_tr, tb_tr]))
        p_tr = {"a": (pa_tr - mu_a) / sd_a, "b": (pb_tr - mu_b) / sd_b}
        p_te = {"a": (pa_te - mu_a) / sd_a, "b": (pb_te - mu_b) / sd_b}
        t_tr = {"a": (ta_tr - mu_a) / sd_a, "b": (tb_tr - mu_b) / sd_b}
        t_te = {"a": (ta_te - mu_a) / sd_a, "b": (tb_te - mu_b) / sd_b}
        losses = {}
        for src in ("a", "b"):
            w = fit_ridge(p_tr[src], t_tr["a"])
            losses[f"L_{src.upper()}A"] = float(((apply_ridge(w, p_te[src]) - t_te["a"]) ** 2).mean())
            w = fit_ridge(p_tr[src], t_tr["b"])
            losses[f"L_{src.upper()}B"] = float(((apply_ridge(w, p_te[src]) - t_te["b"]) ** 2).mean())
        self_a, self_b = losses["L_AA"], losses["L_BB"]
        winner = "A" if self_a < self_b else "B"
        rev_a = losses["L_BA"] < losses["L_AA"] if winner == "A" else False
        rev_b = losses["L_AB"] < losses["L_BB"] if winner == "B" else False
        rev = int(rev_a or rev_b)
        reversals += rev
        results[f"{a}_vs_{b}"] = {"encoders": {"A": a, "B": b}, "losses": losses,
                                  "self_winner": winner, "reversal": rev}
    out = {"width": int(width), "pairs": results, "reversals": reversals, "n_pairs": len(pairs),
           "lambda": LAMBDA}
    dst = ROOT / "data" / "processed_fd002" / "audit2" / "reversal_test.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
