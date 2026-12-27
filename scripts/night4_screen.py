"""Night 4 dev screening on val engines only (never test).

Every variant is scored by strict AUROC of kNN distances on the FD002/FD004
validation split, with the same k grid for every kNN method. Baselines get the
same k sweep where their inputs are available. Ideas are counted.

Outputs: data/processed_{dataset}/night4/night4_screen.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA  # noqa: I001  (sklearn must load before torch)
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_pipeline import load_split  # noqa: E402
from src.evaluation.eval_ad import embeddings  # noqa: E402
from src.models.jepa_1d import build_model  # noqa: E402
from src.training.train_jepa import set_seed  # noqa: E402

K_GRID = (1, 3, 5, 10, 20)
SEEDS = (42, 123, 456, 789, 1011)


# ---------------------------------------------------------------- scoring utils
def knn_scores(bank: np.ndarray, query: np.ndarray, k: int = 5, metric: str = "euclid",
               weighted: bool = False) -> np.ndarray:
    """Mean distance to the k nearest bank vectors (euclid or cosine)."""
    if metric == "cosine":
        b = bank / (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-9)
        q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-9)
        dist = 1.0 - q @ b.T
    else:
        b2 = (bank ** 2).sum(1)[None, :]
        q2 = (query ** 2).sum(1)[:, None]
        dist = np.sqrt(np.maximum(q2 + b2 - 2 * query @ bank.T, 0.0))
    idx = np.argpartition(dist, kth=min(k, dist.shape[1] - 1), axis=1)[:, :k]
    dk = np.take_along_axis(dist, idx, axis=1)
    if weighted:
        w = 1.0 / (dk + 1e-6)
        return (w * dk).sum(1) / w.sum(1)
    return dk.mean(1)


def self_baseline_scores(z: np.ndarray, engine: np.ndarray, cycle: np.ndarray,
                         n_ref: int) -> np.ndarray:
    """Per-engine reference = the engine's own first n_ref windows by cycle.

    Queries are strictly later cycles (end_cycle > max reference cycle), so no
    future information is used. Unscored windows are NaN.
    """
    sc = np.full(len(cycle), np.nan)
    for e in np.unique(engine):
        idx = np.where(engine == e)[0]
        order = idx[np.argsort(cycle[idx])]
        ref_idx = order[:n_ref]
        if len(ref_idx) == 0:
            continue
        q_idx = order[n_ref:]
        q_idx = q_idx[cycle[q_idx] > cycle[ref_idx].max()]
        if len(q_idx) == 0:
            continue
        sc[q_idx] = knn_scores(z[ref_idx], z[q_idx], 1)
    return sc


def strict_auroc(score: np.ndarray, split: dict, mask: np.ndarray | None = None) -> float:
    m = split["clear"].astype(bool) if mask is None else mask
    return float(roc_auc_score(split["y"][m], score[m]))


def strict_auprc(score: np.ndarray, split: dict, mask: np.ndarray | None = None) -> float:
    m = split["clear"].astype(bool) if mask is None else mask
    return float(average_precision_score(split["y"][m], score[m]))


def engine_spearman(score: np.ndarray, split: dict, mask: np.ndarray | None = None) -> float:
    m = split["clear"].astype(bool) if mask is None else mask
    vals = []
    for e in np.unique(split["engine"][m]):
        sel = m & (split["engine"] == e)
        if len(np.unique(split["rul"][sel])) > 1:
            r = spearmanr(score[sel], split["rul"][sel]).correlation
            if np.isfinite(r):
                vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


def summarize(score: np.ndarray, split: dict) -> dict:
    return {"auroc": strict_auroc(score, split),
            "auprc": strict_auprc(score, split),
            "spearman": engine_spearman(score, split)}


# ---------------------------------------------------------------- embedding utils
def pooled(model, x_np: np.ndarray, conditions, encoder: str = "ema",
           layer: int | None = None) -> np.ndarray:
    """Mean-pooled token embeddings; layer=None -> final output, int -> after that
    transformer layer (hook output, no final FiLM)."""
    x = torch.as_tensor(x_np)
    cond = torch.as_tensor(conditions) if conditions is not None else None
    enc = model.target_encoder if encoder == "ema" else model.context_encoder
    if layer is None:
        with torch.no_grad():
            return embeddings(model, x, encoder, conditions=cond).mean(1).numpy()
    captured = {}

    def hook(_mod, _inp, out):
        captured["z"] = out.mean(1).detach()

    h = enc.transformer.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = []
            for i in range(0, len(x), 256):
                cond_i = cond[i:i + 256] if cond is not None else None
                enc(x[i:i + 256], model.condition_embedding(cond_i))
                out.append(captured["z"].numpy())
        return np.concatenate(out)
    finally:
        h.remove()


def load_ckpt(dataset: str, seed: int, epoch: int, model_cfg: dict,
              ema_momentum: float):
    ckpt = torch.load(ROOT / "data" / "checkpoints" / "night3" /
                      f"night3-{dataset}-s{seed}-ep{epoch}.pt",
                      map_location="cpu", weights_only=False)
    model = build_model(model_cfg, in_features=len(ckpt["feature_names"]),
                        ema_momentum=ema_momentum)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ---------------------------------------------------------------- main
def screen(dataset: str) -> dict:
    cfg = load_config(str(ROOT / "configs" / f"jepa_{dataset}.yaml"))
    d = ROOT / "data" / f"processed_{dataset}"
    val = load_split("val", d)
    train = load_split("train", d)
    healthy = train["rul"] > 125
    bank_idx = np.where(healthy)[0]
    bank_np = {key: train[key][bank_idx] for key in ("fut", "ctx", "conditions")}
    val_cond = val["conditions"]
    in_features = train["fut"].shape[-1]

    ref = np.load(d / "night_baselines_scores.npz")
    mr = np.load(d / "night2_minirocket_scores.npz")

    rows: dict[str, dict] = {}
    idea_count = 0

    def add(name: str, score: np.ndarray, family: str, note: str = ""):
        nonlocal idea_count
        idea_count += 1
        rows[name] = {"family": family, "idea": idea_count, "note": note, **summarize(score, val)}

    # ---- baselines with the same k sweep where inputs exist
    x_ref_fut = np.ascontiguousarray(bank_np["fut"].reshape(len(bank_idx), -1), np.float32)
    x_val_fut = np.ascontiguousarray(val["fut"].reshape(len(val["fut"]), -1), np.float32)
    for k in K_GRID:
        add(f"base_raw_fut_k{k}", knn_scores(x_ref_fut, x_val_fut, k), "baseline")
    pca = PCA(n_components=32, random_state=0).fit(x_ref_fut)
    for k in K_GRID:
        add(f"base_pca32_k{k}", knn_scores(pca.transform(x_ref_fut), pca.transform(x_val_fut), k),
            "baseline")
    for s in SEEDS:
        add(f"base_rndenc_s{s}_k5", ref[f"rndenc_knn5_{s}__val"], "baseline", "locked k=5")
    for s in SEEDS:
        add(f"base_minirocket_s{s}_k5", mr[f"minirocket_knn5_{s}__val"], "baseline",
            "only k=5 was saved by the locked protocol; no k sweep for MiniRocket")

    # ---- JEPA embeddings for 5 seeds (trained at selected epoch, and random init)
    sel = {s: json.loads((d / "night3" / f"night3_sweep_{dataset}_s{s}.json")
                         .read_text(encoding="utf-8"))["selected_epoch"] for s in SEEDS}
    z_tr, z_rnd = {}, {}
    for s in SEEDS:
        model = load_ckpt(dataset, s, sel[s], cfg["model"], cfg["train"]["ema_momentum"])
        z_tr[s] = {"val": pooled(model, val["fut"], val_cond),
                   "bank": pooled(model, bank_np["fut"], bank_np["conditions"])}
        set_seed(s)
        rand = build_model(cfg["model"], in_features=in_features,
                           ema_momentum=cfg["train"]["ema_momentum"])
        rand.eval()
        z_rnd[s] = {"val": pooled(rand, val["fut"], val_cond),
                    "bank": pooled(rand, bank_np["fut"], bank_np["conditions"])}
        print(f"  [{dataset}] embedded seed {s} (ep {sel[s]})", flush=True)

    # A1: k sweep on trained embeddings (mean over seeds)
    for k in K_GRID:
        sc = np.mean([knn_scores(z_tr[s]["bank"], z_tr[s]["val"], k) for s in SEEDS], axis=0)
        add(f"A1_jepa_k{k}", sc, "A1")
    # A2: cosine
    sc = np.mean([knn_scores(z_tr[s]["bank"], z_tr[s]["val"], 5, metric="cosine")
                  for s in SEEDS], axis=0)
    add("A2_jepa_cosine_k5", sc, "A2")
    # A3: whitening fit on bank
    for n in (32, 64):
        scs = []
        for s in SEEDS:
            w = PCA(n_components=n, whiten=True, random_state=0).fit(z_tr[s]["bank"])
            scs.append(knn_scores(w.transform(z_tr[s]["bank"]), w.transform(z_tr[s]["val"]), 5))
        add(f"A3_jepa_whiten{n}_k5", np.mean(scs, axis=0), "A3")
    # A4: layer choice (one seed for the screen; layer outputs lack final FiLM)
    model = load_ckpt(dataset, 42, sel[42], cfg["model"], cfg["train"]["ema_momentum"])
    depth = len(model.target_encoder.transformer.layers)
    for layer in (depth // 2 - 1, depth - 1):
        lv = pooled(model, val["fut"], val_cond, layer=layer)
        lb = pooled(model, bank_np["fut"], bank_np["conditions"], layer=layer)
        add(f"A4_jepa_layer{layer}_k5", knn_scores(lb, lv, 5), "A4", "seed 42, no final FiLM")
    # A5: concat random + trained (each l2-normalized), mean over seeds
    scs = []
    for s in SEEDS:
        def norm(a):
            return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
        zb = np.concatenate([norm(z_tr[s]["bank"]), norm(z_rnd[s]["bank"])], 1)
        zv = np.concatenate([norm(z_tr[s]["val"]), norm(z_rnd[s]["val"])], 1)
        scs.append(knn_scores(zb, zv, 5))
    add("A5_jepa_plus_rndenc_k5", np.mean(scs, axis=0), "A5")
    # A6: val-fitted fusion (optimistic on dev by construction)
    m = val["clear"].astype(bool)
    parts = [np.mean([knn_scores(z_tr[s]["bank"], z_tr[s]["val"], 5) for s in SEEDS], axis=0),
             np.mean([knn_scores(z_rnd[s]["bank"], z_rnd[s]["val"], 5) for s in SEEDS], axis=0),
             ref["raw_knn5_fut_single__val"],
             np.mean([mr[f"minirocket_knn5_{s}__val"] for s in SEEDS], axis=0)]
    X = np.stack([(p - p[m].mean()) / (p[m].std() + 1e-9) for p in parts], 1)
    lr = LogisticRegression(max_iter=2000).fit(X[m], val["y"][m])
    add("A6_fusion_valfit_k5", lr.decision_function(X), "A6", "weights fit on val -> optimistic")
    # A7: seed-ensemble embeddings
    zb = np.mean([z_tr[s]["bank"] for s in SEEDS], axis=0)
    zv = np.mean([z_tr[s]["val"] for s in SEEDS], axis=0)
    add("A7_jepa_seedens_emb_k5", knn_scores(zb, zv, 5), "A7")
    sc = np.mean([knn_scores(z_tr[s]["bank"], z_tr[s]["val"], 5) for s in SEEDS], axis=0)
    add("A7b_jepa_seedens_score_k5", sc, "A7")

    # B1: bank size (seed 42)
    rng = np.random.default_rng(0)
    for n in (500, 1000, 2000, 4000):
        if n < len(z_tr[42]["bank"]):
            idx = rng.choice(len(z_tr[42]["bank"]), n, replace=False)
            add(f"B1_bank{n}_k5", knn_scores(z_tr[42]["bank"][idx], z_tr[42]["val"], 5), "B1")
    add("B1_bankall_k5", knn_scores(z_tr[42]["bank"], z_tr[42]["val"], 5), "B1")
    # B2: stride de-duplication
    add("B2_bank_stride4_k5", knn_scores(z_tr[42]["bank"][::4], z_tr[42]["val"], 5), "B2")
    # B3: regime-balanced bank (cap 500 per regime)
    km = KMeans(n_clusters=6, random_state=0, n_init=10).fit(train["conditions"])
    bank_reg = km.labels_[bank_idx]
    keep = []
    for r in np.unique(bank_reg):
        idx = np.where(bank_reg == r)[0]
        keep.extend(rng.choice(idx, min(500, len(idx)), replace=False).tolist())
    add("B3_bank_regimebal_k5", knn_scores(z_tr[42]["bank"][sorted(keep)], z_tr[42]["val"], 5), "B3")
    # B4: distance-weighted kNN
    sc = np.mean([knn_scores(z_tr[s]["bank"], z_tr[s]["val"], 5, weighted=True)
                  for s in SEEDS], axis=0)
    add("B4_weighted_k5", sc, "B4")
    # B5: per-regime banks
    val_reg = km.predict(val["conditions"])
    scs = []
    for s in SEEDS:
        out = np.empty(len(val_reg))
        for r in np.unique(val_reg):
            q = val_reg == r
            b = z_tr[s]["bank"][bank_reg == r]
            if len(b) < 5:
                b = z_tr[s]["bank"]
            out[q] = knn_scores(b, z_tr[s]["val"][q], 5)
        scs.append(out)
    add("B5_per_regime_bank_k5", np.mean(scs, axis=0), "B5")

    # C1: wider random encoders (random init only)
    for width in (128, 256):
        mcfg = dict(cfg["model"])
        mcfg.update({"embed_dim": width, "dim_feedforward": 4 * width})
        set_seed(0)
        wide = build_model(mcfg, in_features=in_features,
                           ema_momentum=cfg["train"]["ema_momentum"])
        wide.eval()
        zv = pooled(wide, val["fut"], val_cond)
        zb = pooled(wide, bank_np["fut"], bank_np["conditions"])
        add(f"C1_rndenc_w{width}_k5", knn_scores(zb, zv, 5), "C1")
    # C3: per-engine self-baseline (reference = own first N cycles, no future leakage)
    for n_ref in (10, 20):
        sc = self_baseline_scores(z_tr[42]["val"], val["engine"], val["end_cycle"], n_ref)
        ok = (~np.isnan(sc)) & val["clear"].astype(bool)
        rows[f"C3_selfbase_n{n_ref}_k1"] = {"family": "C3", "idea": idea_count + 1,
                                           "note": "seed 42; NN distance to own first cycles",
                                           "auprc": float("nan"), "spearman": float("nan"),
                                           "auroc": strict_auroc(sc[ok], {"y": val["y"][ok],
                                                                          "clear": np.ones(ok.sum(), bool)})}
        idea_count += 1
    # C2 catch22 is handled by a separate bounded step if the package is available.

    out = {"dataset": dataset, "n_ideas": idea_count, "n_val_windows": int(len(val["y"])),
           "selected_epochs": {str(s): sel[s] for s in SEEDS}, "rows": rows}
    (d / "night4").mkdir(exist_ok=True)
    (d / "night4" / "night4_screen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> None:
    datasets = sys.argv[1:] or ["fd002", "fd004"]
    for ds in datasets:
        out = screen(ds)
        best_base = max((r["auroc"], n) for n, r in out["rows"].items() if r["family"] == "baseline")
        ranked = sorted(((r["auroc"], n) for n, r in out["rows"].items()
                         if r["family"] != "baseline"), reverse=True)
        print(f"[{ds}] ideas={out['n_ideas']} best baseline {best_base[1]}={best_base[0]:.4f}")
        for v, n in ranked[:8]:
            print(f"   {n:<28s} {v:.4f}")


if __name__ == "__main__":
    main()
