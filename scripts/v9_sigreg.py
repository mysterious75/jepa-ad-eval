"""SIGReg-JEPA (LeJEPA-style objective) vs the random encoder (V9 Task 3).

Same encoder architecture, folds, bank x k grid, validation-only selection and
epoch budget as the existing 1D-JEPA (scripts/jepa_external.py recipe knobs).
Only the objective changes: the prediction loss is computed on the ONLINE
encoder for both views (no EMA target encoder, no stop-gradient, no
update_target) plus lambda * SIGReg on the embeddings (random 1-D projections +
Epps-Pulley characteristic-function statistic, mean over projections, from
src/models/jepa_1d.sigreg). lambda in {0.05, 0.1, 0.2} and the epoch are both
chosen by the existing val kNN5 rule.

Pre-registered decision rule: docs/internal/V9_PREREG.md (written before training).
The validation-selected epoch state is snapshotted and restored before test scoring.

Usage:
    python scripts/v9_sigreg.py fd002
    python scripts/v9_sigreg.py xjtu data/external/bearings_xjtu.npz
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import gauntlet as G  # noqa: E402
from models.jepa_1d import JEPA1D, sigreg  # noqa: E402
from models.jepa_1d import Encoder1D  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)

EPOCHS = 5
LAMBDAS = (0.05, 0.1, 0.2)
B = 2000


def _state_snapshot(model) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def effective_rank(z: np.ndarray) -> tuple[float, float]:
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    p = s ** 2 / max((s ** 2).sum(), 1e-12)
    p = p[p > 1e-12]
    erank = float(np.exp(-(p * np.log(p)).sum()))
    return erank, float((z.std(0) ** 2).min())


def train_epoch(model, opt, ctx, w, healthy, split, lam):
    idx = np.flatnonzero(healthy)
    perm = np.random.default_rng(0).permutation(len(idx))
    losses = []
    for i in range(0, len(idx), 32):
        b = idx[perm[i:i + 32]]
        cx = torch.as_tensor(ctx[b, :split], dtype=torch.float32)
        tx = torch.as_tensor(ctx[b, split:], dtype=torch.float32)
        cond = model.condition_embedding(torch.as_tensor(w[b], dtype=torch.float32))
        zc = model.context_encoder(cx, cond)
        zp = model.predictor(zc, cond)
        zt = model.context_encoder(tx, cond)  # online encoder, no stop-grad
        n = min(zp.size(1), zt.size(1))
        pred = F.smooth_l1_loss(F.normalize(zp[:, :n], dim=-1), F.normalize(zt[:, :n], dim=-1))
        z_flat = torch.cat([zp.reshape(-1, zp.size(-1)), zt.reshape(-1, zt.size(-1))], 0)
        loss = pred + lam * sigreg(z_flat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def embed_ctx(model, ctx, w):
    with torch.no_grad():
        cond = model.condition_embedding(torch.as_tensor(w, dtype=torch.float32))
        z = model.context_encoder(torch.as_tensor(ctx, dtype=torch.float32), cond)
    return z.mean(1).numpy()


def random_embeddings(n_feat, ctx, seed=0):
    torch.manual_seed(seed)
    encs = [Encoder1D(in_features=n_feat, embed_dim=64, patch_size=4, depth=2, nhead=4)
            for _ in range(5)]
    for e in encs:
        e.eval()
    with torch.no_grad():
        t = torch.as_tensor(ctx, dtype=torch.float32)
        return np.stack([e(t).mean(1).numpy() for e in encs]).mean(0)


def paired_bootstrap(a, b, y, unit, seed=0):
    rng = np.random.default_rng(seed)
    units = np.unique(unit)
    idx_by_unit = [np.flatnonzero(unit == u) for u in units]
    diffs = []
    for _ in range(B):
        pick = rng.integers(0, len(units), len(units))
        idx = np.concatenate([idx_by_unit[i] for i in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        diffs.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "frac_positive": float((diffs > 0).mean()), "n_valid": int(len(diffs))}


def fit_split(ctx_tr, w_tr, healthy, ctx_va, w_va, y_va, ctx_te, w_te, y_te, unit_te, tag):
    n_feat = ctx_tr.shape[2]
    n_cond = w_tr.shape[1]
    ctx_len = ctx_tr.shape[1]
    split = max(1, ctx_len * 3 // 4)
    patch = max(1, min(4, split, ctx_len - split))
    n_future = max(1, (ctx_len - split) // 4)
    rnd_tr = random_embeddings(n_feat, ctx_tr)
    rnd_va = random_embeddings(n_feat, ctx_va)
    rnd_te = random_embeddings(n_feat, ctx_te)
    _, (br, kr) = G.grid_select(rnd_tr[healthy], rnd_va, y_va)
    rnd_te_s = G.knn_scores(rnd_tr[healthy][:br], rnd_te, kr)
    trials = {}
    best = (-2.0, None, None, None)
    t0 = time.time()
    for lam in LAMBDAS:
        torch.manual_seed(0)
        model = JEPA1D(in_features=n_feat, embed_dim=64, patch_size=patch, encoder_depth=2,
                       nhead=4, n_future=n_future, n_conditions=n_cond, ema_momentum=0.996)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-3)
        for ep in range(EPOCHS):
            model.train()
            train_epoch(model, opt, ctx_tr, w_tr, healthy, split, lam)
            model.eval()
            z_tr = embed_ctx(model, ctx_tr, w_tr)
            z_va = embed_ctx(model, ctx_va, w_va)
            a = roc_auc_score(y_va, G.knn_scores(z_tr[healthy], z_va, 5)) if len(np.unique(y_va)) > 1 else -1
            trials[f"lam{lam}_ep{ep}"] = float(a)
            if a > best[0]:
                best = (a, lam, ep, _state_snapshot(model))
        print(f"  {tag} lam {lam} done {time.time() - t0:.0f}s", flush=True)
    a_val, lam, ep, best_state = best
    if best_state is None:
        raise RuntimeError(f"{tag}: no SIGReg validation trial was selected")
    model.load_state_dict(best_state)
    model.eval()
    z_tr = embed_ctx(model, ctx_tr, w_tr)
    z_va = embed_ctx(model, ctx_va, w_va)
    z_te = embed_ctx(model, ctx_te, w_te)
    bank = z_tr[healthy]
    erank, min_var = effective_rank(bank)
    _, (b, k) = G.grid_select(bank, z_va, y_va)
    sig_te = G.knn_scores(bank[:b], z_te, k)
    boot = paired_bootstrap(sig_te, rnd_te_s, y_te, unit_te)
    out = {"tag": tag, "best_lambda": float(lam), "best_epoch": int(ep),
           "val_auroc": float(a_val), "trials": trials,
           "auroc_sigreg": float(roc_auc_score(y_te, sig_te)),
           "auroc_rnd": float(roc_auc_score(y_te, rnd_te_s)),
           "config": {"bank": int(b), "k": int(k)},
           "sanity": {"effective_rank": erank, "min_dim_variance": min_var,
                      "collapsed": bool(erank <= 1 or min_var <= 1e-4)},
           "vs_rnd": boot}
    print(f"  {tag}: sigreg {out['auroc_sigreg']:.4f} rnd {out['auroc_rnd']:.4f} "
          f"d {boot['mean_diff']:+.4f} {boot['ci95']} lambda {lam} ep {ep} "
          f"erank {erank:.1f} minvar {min_var:.2e}", flush=True)
    return out, sig_te, rnd_te_s




def train_epoch_fut(model, opt, ctx, fut, cond, lam):
    n = len(ctx)
    perm = np.random.default_rng(0).permutation(n)
    losses = []
    for i in range(0, n, 32):
        b = perm[i:i + 32]
        cx = torch.as_tensor(ctx[b], dtype=torch.float32)
        tx = torch.as_tensor(fut[b], dtype=torch.float32)
        c = model.condition_embedding(torch.as_tensor(cond[b], dtype=torch.float32))
        zc = model.context_encoder(cx, c)
        zp = model.predictor(zc, c)
        zt = model.context_encoder(tx, c)  # online encoder, no stop-grad
        if isinstance(zp, dict):
            ploss, flats = [], []
            for key, value in zp.items():
                tgt = model.pool_future_tokens(zt, int(key[1:]))
                nn = min(value.size(1), tgt.size(1))
                ploss.append(F.smooth_l1_loss(F.normalize(value[:, :nn], dim=-1),
                                              F.normalize(tgt[:, :nn], dim=-1)))
                flats.append(value.reshape(-1, value.size(-1)))
            pred = torch.stack(ploss).mean()
            z_flat = torch.cat(flats + [zt.reshape(-1, zt.size(-1))], 0)
        else:
            nn = min(zp.size(1), zt.size(1))
            pred = F.smooth_l1_loss(F.normalize(zp[:, :nn], dim=-1), F.normalize(zt[:, :nn], dim=-1))
            z_flat = torch.cat([zp.reshape(-1, zp.size(-1)), zt.reshape(-1, zt.size(-1))], 0)
        loss = pred + lam * sigreg(z_flat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def run_fd002_folds():
    """SIGReg-JEPA under the paper's 5-fold protocol (replication.py)."""
    from night2_gate import paired_bootstrap as night2_boot
    from night3_sweep import strict_auroc
    from night4_screen import pooled
    from night5_fairness import bank_variants, dist, prefix_knn
    from config import load_config
    from data_pipeline import load_split
    from models.jepa_1d import build_model

    def set_seed(seed: int) -> None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    cfg = load_config(str(ROOT / "configs" / "jepa_fd002.yaml"))
    per_fold, sig_all, rnd_all, y_all, u_all, cl_all = [], [], [], [], [], []
    for f in range(5):
        base = ROOT / "data" / f"processed_fd002_rep{f}"
        train, val, test = load_split("train", base), load_split("val", base), load_split("test", base)
        healthy = train["rul"] > cfg["data"]["healthy_rul"]
        bank_cond = train["conditions"][healthy]
        variants = bank_variants(bank_cond, len(bank_cond))
        in_feat = train["ctx"].shape[2]
        # random-encoder arm, exactly replication.py
        set_seed(42 + f)
        rndm = build_model(cfg["model"], in_features=in_feat, ema_momentum=cfg["train"]["ema_momentum"])
        rndm.eval()
        r_emb = {n: pooled(rndm, sp["fut"], sp["conditions"], encoder="ema")
                 for n, sp in (("bank", {"fut": train["fut"][healthy], "conditions": bank_cond}),
                               ("val", val), ("test", test))}
        d_val = dist(r_emb["bank"], r_emb["val"])
        grid = {}
        for vname, idx in variants.items():
            kn = prefix_knn(d_val[:, idx], 20)
            for k in (1, 3, 5, 10, 20):
                grid[f"{vname}_k{k}"] = strict_auroc(kn[k], val)
        best = max(grid, key=grid.get)
        vname, kk = best.rsplit("_k", 1)
        idx, kk = variants[vname], int(kk)
        r_test = prefix_knn(dist(r_emb["bank"][idx], r_emb["test"]), kk)[kk]
        # SIGReg arm: same init, same grid, only the objective changes
        trials, bestv = {}, (-2.0, None, None, None, None, None)
        for lam in LAMBDAS:
            set_seed(42 + f)
            model = build_model(cfg["model"], in_features=in_feat, ema_momentum=cfg["train"]["ema_momentum"])
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-3)
            for ep in range(EPOCHS):
                model.train()
                train_epoch_fut(model, opt, train["ctx"][healthy], train["fut"][healthy],
                                bank_cond, lam)
                model.eval()
                z_b = pooled(model, train["fut"][healthy], bank_cond, encoder="online")
                z_v = pooled(model, val["fut"], val["conditions"], encoder="online")
                a = strict_auroc(G.knn_scores(z_b, z_v, 5), val)
                trials[f"lam{lam}_ep{ep}"] = float(a)
                if a > bestv[0]:
                    bestv = (a, lam, ep, z_b, z_v, _state_snapshot(model))
        a_v, lam, ep, z_b, z_v, best_state = bestv
        if best_state is None:
            raise RuntimeError(f"fold {f}: no SIGReg validation trial was selected")
        model.load_state_dict(best_state)
        model.eval()
        z_b = pooled(model, train["fut"][healthy], bank_cond, encoder="online")
        z_v = pooled(model, val["fut"], val["conditions"], encoder="online")
        dv = dist(z_b, z_v)
        grid_s = {}
        for vn, ix in variants.items():
            kn = prefix_knn(dv[:, ix], 20)
            for k in (1, 3, 5, 10, 20):
                grid_s[f"{vn}_k{k}"] = strict_auroc(kn[k], val)
        bs = max(grid_s, key=grid_s.get)
        vn, ks = bs.rsplit("_k", 1)
        z_t = pooled(model, test["fut"], test["conditions"], encoder="online")
        s_test = prefix_knn(dist(z_b[variants[vn]], z_t), int(ks))[int(ks)]
        erank, min_var = effective_rank(z_b)
        cl = test["clear"].astype(bool)
        sig_all.append(s_test[cl]); rnd_all.append(r_test[cl])
        y_all.append(test["y"][cl]); u_all.append(test["engine"][cl].astype(np.int64) + f * 10000)
        per_fold.append({"fold": f, "sigreg_cfg": bs, "rnd_cfg": best,
                         "sigreg_auroc": strict_auroc(s_test, test),
                         "rnd_auroc": strict_auroc(r_test, test),
                         "lambda": float(lam), "epoch": int(ep),
                         "sanity": {"effective_rank": erank, "min_dim_variance": min_var,
                                    "collapsed": bool(erank <= 1 or min_var <= 1e-4)},
                         "trials": trials})
        print(f"fold {f}: sigreg {per_fold[-1]['sigreg_auroc']:.4f} rnd {per_fold[-1]['rnd_auroc']:.4f} "
              f"(lam {lam} ep {ep})", flush=True)
    y = np.concatenate(y_all); sig = np.concatenate(sig_all); rnd = np.concatenate(rnd_all)
    split = {"y": y, "engine": np.concatenate(u_all), "clear": np.ones(len(y), bool)}
    boot = night2_boot(sig, rnd, split, np.random.default_rng(0))
    out = {"dataset": "fd002", "protocol": "5 folds from replication.py (seed 42+fold); "
           "grid/selection/scoring identical to replication_pooled.json",
           "per_fold": per_fold,
           "auroc_sigreg": strict_auroc(sig, split), "auroc_rnd": strict_auroc(rnd, split),
           "vs_rnd": boot,
           "rnd_check": {"paper_value": 0.7601, "rerun_value": strict_auroc(rnd, split),
                         "matches": bool(abs(strict_auroc(rnd, split) - 0.7601) < 0.02)}}
    json.dump(out, open(ROOT / "data" / "external" / "v9_sigreg_fd002_folds.json", "w"), indent=1)
    np.savez_compressed(ROOT / "data" / "external" / "v9_sigreg_fd002_folds_scores.npz",
                        y=y, unit=split["engine"], sigreg=sig, rnd=rnd)
    print("FD002 folds: sigreg", out["auroc_sigreg"], "rnd", out["auroc_rnd"], boot, flush=True)


def run_fd002():
    parts = {}
    for p in ("train", "val", "test"):
        d = np.load(ROOT / "data" / "processed_fd002" / f"{p}.npz", allow_pickle=True)
        parts[p] = {k: d[k] for k in d.files}
    out, sig, rnd = fit_split(parts["train"]["ctx"], parts["train"]["conditions"],
                             parts["train"]["y"] == 0,
                             parts["val"]["ctx"], parts["val"]["conditions"], parts["val"]["y"],
                             parts["test"]["ctx"], parts["test"]["conditions"], parts["test"]["y"],
                             parts["test"]["engine"], "fd002")
    out["dataset"] = "fd002"
    out["note"] = ("single engine-disjoint train/val/test split from the npz (the frozen "
                   "C-MAPSS fold files no longer exist); recipe knobs identical to "
                   "jepa_external.py; reference 5-fold numbers: jepa 0.8469, rnd 0.7601")
    json.dump(out, open(ROOT / "data" / "external" / "v9_sigreg_fd002.json", "w"), indent=1)
    np.savez_compressed(ROOT / "data" / "external" / "v9_sigreg_fd002_scores.npz",
                        y=parts["test"]["y"], unit=parts["test"]["engine"],
                        sigreg=sig, rnd=rnd)


def run_xjtu(path: Path):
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
    for key in ("x", "w", "f", "t"):
        d[key] = np.nan_to_num(np.asarray(d[key], np.float64))
    uids = sorted(set(d["unit"].tolist()))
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
    rnd_npz = np.load(path.with_name(path.stem + "_scores.npz"))
    per_fold, sig_all, rnd_all, y_all, u_all = [], [], [], [], []
    for fold, (train_u, val_u, test_u) in enumerate(folds):
        win_tr, win_va, win_te = (G.windows_of(d, us, ctx_len) for us in (train_u, val_u, test_u))
        ctx_tr = np.stack([w["ctx"] for w in win_tr])
        ctx_va = np.stack([w["ctx"] for w in win_va])
        ctx_te = np.stack([w["ctx"] for w in win_te])
        res, sig, rnd = fit_split(ctx_tr, np.stack([w["w"] for w in win_tr]),
                                 np.array([w["f"] for w in win_tr]) < 0.3,
                                 ctx_va, np.stack([w["w"] for w in win_va]),
                                 (np.array([w["f"] for w in win_va]) > 0.5).astype(int),
                                 ctx_te, np.stack([w["w"] for w in win_te]),
                                 (np.array([w["f"] for w in win_te]) > 0.5).astype(int),
                                 np.array([w["unit"] for w in win_te]), f"xjtu_f{fold}")
        per_fold.append(res)
        sig_all.append(sig)
        y_all.append((np.array([w["f"] for w in win_te]) > 0.5).astype(int))
        u_all.append(np.array([w["unit"] for w in win_te]))
    y, unit = np.concatenate(y_all), np.concatenate(u_all)
    sig = np.concatenate(sig_all)
    rnd = rnd_npz["rnd"]
    assert len(rnd) == len(sig), (len(rnd), len(sig))
    boot = paired_bootstrap(sig, rnd, y, unit)
    out = {"dataset": "xjtu", "per_fold": per_fold, "vs_rnd": boot,
           "auroc_sigreg": float(roc_auc_score(y, sig)),
           "auroc_rnd": float(roc_auc_score(y, rnd)),
           "note": "5 folds as jepa_external.py; random scores from bearings_xjtu_scores.npz"}
    json.dump(out, open(ROOT / "data" / "external" / "v9_sigreg_xjtu.json", "w"), indent=1)
    np.savez_compressed(ROOT / "data" / "external" / "v9_sigreg_xjtu_scores.npz",
                        y=y, unit=unit, sigreg=sig, rnd=rnd)
    print("xjtu pooled", out["auroc_sigreg"], "rnd", out["auroc_rnd"], boot, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fd002":
        run_fd002()
    elif mode == "fd002_folds":
        run_fd002_folds()
    elif mode == "xjtu":
        run_xjtu(Path(sys.argv[2]))
    else:
        raise SystemExit("usage: v9_sigreg.py fd002 | xjtu <npz>")
