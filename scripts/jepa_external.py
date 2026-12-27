"""JEPA on the external datasets (V8 Stage 4a) - short frozen-style recipe.

Per dataset and fold: train JEPA1D on healthy train-unit windows (context = the
first 24 steps of each 32-step window, target = the last 8), 5 epochs, epoch
chosen by the val kNN5 AUROC rule, then the standard bank/k grid on test.

Adaptation knobs (identical for the JEPA and random-encoder controls):
window 32, split 24/8, embed 64, patch 4, depth 2, nhead 4, FiLM conditions from
the dataset context, 1 seed (cut: 3-5 seeds), 5 epochs.

Usage: python scripts/jepa_external.py data/external/bearings_xjtu.npz
Output: data/external/<name>_jepa.json + <name>_jepa_scores.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import gauntlet as G  # noqa: E402
from models.jepa_1d import JEPA1D, jepa_loss  # noqa: E402

SPLIT, EPOCHS, LAMBDA_REG, REG = 24, 5, 0.05, "sigreg"


def train_epoch(model, opt, ctx, w, healthy, split):
    idx = np.flatnonzero(healthy)
    perm = np.random.default_rng(0).permutation(len(idx))
    losses = []
    for i in range(0, len(idx), 32):
        b = idx[perm[i:i + 32]]
        cx = torch.as_tensor(ctx[b, :split], dtype=torch.float32)
        tx = torch.as_tensor(ctx[b, split:], dtype=torch.float32)
        cond = torch.as_tensor(w[b], dtype=torch.float32) if w is not None else None
        zp, zt = model(cx, tx, cond)
        loss, _, _ = jepa_loss(zp, zt, LAMBDA_REG, REG)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.update_target()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def main():
    path = Path(sys.argv[1])
    d = dict(np.load(path, allow_pickle=True))
    if "x" not in d:
        d["x"] = d["feat"]
    if "w" not in d:
        d["w"] = d["cond"][:, None].astype(float)
    if "f" not in d:
        f = np.zeros(len(d["unit"]))
        for u in np.unique(d["unit"]):
            m = d["unit"] == u
            tt = d["t"][m].astype(float)
            f[m] = (tt - tt.min()) / (tt.max() - tt.min() + 1e-12)
        d["f"] = f
    uids = sorted(set(d["unit"].tolist()))
    for key in ("x", "w", "f", "t"):
        d[key] = np.nan_to_num(np.asarray(d[key], np.float64))
    min_len = min((d["unit"] == u).sum() for u in uids)
    ctx_len = max(4, min(G.CTX, min_len - 1))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(uids))
    chunk = int(np.ceil(len(uids) / G.N_FOLDS))
    folds = []
    for fo in range(G.N_FOLDS):
        test_u = [uids[i] for i in perm[fo * chunk:(fo + 1) * chunk]]
        if not test_u:
            continue
        rest = [u for u in uids if u not in test_u]
        folds.append((rest[1:], [rest[0]], test_u))
    n_feat, n_ctx = d["x"].shape[1], d["w"].shape[1]
    split = max(1, ctx_len * 3 // 4)
    patch = max(1, min(4, split, ctx_len - split))
    scores, ys, units, fc = [], [], [], []
    for fold, (train_u, val_u, test_u) in enumerate(folds):
        win_tr, win_va, win_te = (G.windows_of(d, us, ctx_len) for us in (train_u, val_u, test_u))
        healthy = np.array([w["f"] < 0.3 for w in win_tr])
        ctx_tr = np.stack([w["ctx"] for w in win_tr])
        w_tr = np.stack([w["w"] for w in win_tr])
        torch.manual_seed(0)
        model = JEPA1D(in_features=n_feat, embed_dim=64, patch_size=patch, encoder_depth=2,
                       nhead=4, n_future=max(1, (ctx_len - split) // 4), n_conditions=n_ctx,
                       ema_momentum=0.996)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-3)
        best = (-2.0, None, None)
        packs = {}
        for name, win in (("val", win_va), ("test", win_te)):
            packs[name] = {"ctx": np.stack([w["ctx"] for w in win]),
                           "w": np.stack([w["w"] for w in win]),
                           "y": (np.array([w["f"] for w in win]) > 0.5).astype(int),
                           "unit": np.array([w["unit"] for w in win]),
                           "f": np.array([w["f"] for w in win])}
        for ep in range(EPOCHS):
            model.train()
            loss = train_epoch(model, opt, ctx_tr, w_tr, healthy, split)
            model.eval()
            with torch.no_grad():
                zs = {}
                for name in ("val", "test"):
                    p = packs[name]
                    t = torch.as_tensor(p["ctx"], dtype=torch.float32)
                    cond = torch.as_tensor(p["w"], dtype=torch.float32)
                    zs[name] = model.context_encoder(t, model.condition_embedding(cond)).mean(1).numpy()
                tt = torch.as_tensor(ctx_tr, dtype=torch.float32)
                ctr = torch.as_tensor(w_tr, dtype=torch.float32)
                z_tr = model.context_encoder(tt, model.condition_embedding(ctr)).mean(1).numpy()
            bank = z_tr[healthy]
            a = roc_auc_score(packs["val"]["y"], G.knn_scores(bank, zs["val"], 5)) if len(np.unique(packs["val"]["y"])) > 1 else -1
            if a > best[0]:
                best = (a, ep, {n: z.copy() for n, z in zs.items()} | {"bank": bank})
        if best[2] is None:
            best = (best[0], EPOCHS - 1, {n: z.copy() for n, z in zs.items()} | {"bank": bank})
        _, ep, zz = best
        _, (b, k) = G.grid_select(zz["bank"], zz["val"], packs["val"]["y"])
        s = G.knn_scores(zz["bank"][:b], zz["test"], k)
        scores.append(s)
        ys.append(packs["test"]["y"])
        units.append(packs["test"]["unit"])
        fc.append({"fold": fold, "epoch": ep, "bank": b, "k": k})
        print(f"fold {fold}: epoch {ep} bank {b} k {k} test auc {roc_auc_score(packs['test']['y'], s):.4f}")
    y, s, u = np.concatenate(ys), np.concatenate(scores), np.concatenate(units)
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    out = {"auroc": auroc, "cfg": fc, "note": "1 seed, 5 epochs, val kNN5 epoch rule"}
    dst = ROOT / "data" / "external" / (path.stem + "_jepa.json")
    json.dump(out, open(dst, "w"), indent=1)
    np.savez_compressed(ROOT / "data" / "external" / (path.stem + "_jepa_scores.npz"), y=y, unit=u, jepa=s)
    print(path.stem, "jepa auroc", auroc)


if __name__ == "__main__":
    main()
