"""N-CMAPSS deep-dive: why did the conditional residual lose?

Stage 1 of the scout run (docs/SCOUT_PREREG.md). Diagnoses the DS02-006 result of
scripts/ncmapss_eval.py. No new dataset, no new method family: same folds, same
bank/k grid, only the context model f changes.

Pre-registered rules:
- f classes: regmean (current), gbm (hist gradient boosting), mlp (32 hidden),
  regmean_phase (regime x altitude-tercile cell means, fallback to regime mean).
- The f class is selected by pooled VALIDATION AUROC across the 3 folds; the
  report shows the pooled TEST AUROC of the selected class (and all classes for
  transparency).
- Same grid for every f class. Folds and seeds identical to ncmapss_eval.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ncmapss_eval import (BANK_GRID, K_GRID, build_model, embeddings,  # noqa: E402
                         grid_select, load_config, load_units, knn_scores,
                         windows)

import torch  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

N_FOLDS = 3
OUT = ROOT / "data" / "audit2"
F_CLASSES = ("regmean", "gbm", "mlp", "regmean_phase")


def fit_residual(f_class, x_tr, w_tr, reg_tr, phase_tr):
    if f_class == "regmean":
        mu = np.stack([x_tr[reg_tr == r].mean(0) if (reg_tr == r).any() else x_tr.mean(0)
                       for r in range(6)])
        return lambda x, w, rg, ph: x - mu[rg]
    if f_class == "regmean_phase":
        out = []
        for r in range(6):
            for p in range(3):
                m = (reg_tr == r) & (phase_tr == p)
                out.append(x_tr[m].mean(0) if m.sum() > 10 else None)
        fall = np.stack([x_tr[reg_tr == r].mean(0) if (reg_tr == r).any() else x_tr.mean(0)
                         for r in range(6)])

        def f(x, w, rg, ph):
            pred = np.stack([out[r * 3 + p] if out[r * 3 + p] is not None else fall[r]
                             for r, p in zip(rg, ph)])
            return x - pred
        return f
    models = []
    for c in range(x_tr.shape[1]):
        y = x_tr[:, c]
        if f_class == "gbm":
            m = HistGradientBoostingRegressor(max_iter=100, random_state=0).fit(w_tr, y)
        else:
            m = MLPRegressor(hidden_layer_sizes=(32,), max_iter=150, random_state=0, early_stopping=False).fit(w_tr, y)
        models.append(m)

    def f(x, w, rg, ph):
        pred = np.stack([m.predict(w) for m in models], 1)
        return x - pred
    return f


def main() -> None:
    cfg = load_config("configs/jepa_fd002.yaml")
    units, nan_count = load_units()
    uids = sorted(units)
    print(f"units={len(uids)} nan_filled={nan_count}")
    all_win = {u: windows(units[u], u) for u in uids}

    torch.manual_seed(0)
    rnd = build_model(cfg["model"], in_features=units[uids[0]]["x"].shape[1],
                      ema_momentum=cfg["train"]["ema_momentum"])
    rnd.eval()

    facts = {"nan_filled": nan_count, "units": {}}
    for u in uids:
        rul = units[u]["rul"]
        facts["units"][str(u)] = {"rows": int(len(rul)), "rul_first": float(rul[0]),
                                 "rul_last": float(rul[-1])}

    folds = []
    for f in range(N_FOLDS):
        test_u = uids[3 * f:3 * f + 3]
        rest = [u for u in uids if u not in test_u]
        folds.append((rest[1:], [rest[0]], test_u))

    cache = []
    for fold, (train_u, val_u, test_u) in enumerate(folds):
        win_tr = [w for u in train_u for w in all_win[u]]
        max_rul_tr = max(w["rul"] for w in win_tr)
        healthy_rul = min(125.0, 0.5 * max_rul_tr)
        anomaly_rul = min(60.0, 0.25 * max_rul_tr)
        w_tr = np.stack([w["w"] for w in win_tr])
        km = KMeans(6, n_init=3, random_state=0).fit(w_tr)
        reg_tr = km.predict(w_tr)
        x_tr = np.stack([w["ctx"] for w in win_tr]).mean(1)
        rul_tr = np.array([w["rul"] for w in win_tr])
        healthy = rul_tr > healthy_rul
        mu, sd = x_tr[healthy].mean(0), x_tr[healthy].std(0) + 1e-8
        phase_tr = np.digitize(w_tr[:, 0], np.quantile(w_tr[:, 0], [1 / 3, 2 / 3]))
        pack = {"fold": fold, "km": km, "mu": mu, "sd": sd, "healthy_rul": healthy_rul,
                "anomaly_rul": anomaly_rul, "reg_tr": reg_tr, "phase_tr": phase_tr,
                "x_tr": (x_tr - mu) / sd, "w_tr": w_tr, "healthy_tr": healthy}
        for name, us in (("val", val_u), ("test", test_u)):
            win = [w for u in us for w in all_win[u]]
            ctx = np.stack([w["ctx"] for w in win])
            x = (np.stack([w["ctx"] for w in win]).mean(1) - mu) / sd
            ww = np.stack([w["w"] for w in win])
            rg = km.predict(ww)
            with torch.no_grad():
                emb = embeddings(rnd, torch.as_tensor(ctx, dtype=torch.float32), "ema").mean(1).numpy()
            pack[name] = {"x": x, "raw": x, "w": ww, "reg": rg, "y": (np.array([w["rul"] for w in win]) < anomaly_rul).astype(int),
                          "engine": np.array([w["engine"] for w in win]),
                          "rul": np.array([w["rul"] for w in win]),
                          "healthy": np.array([w["rul"] for w in win]) > healthy_rul,
                          "rnd": emb,
                          "phase": np.digitize(ww[:, 0], np.quantile(pack["w_tr"][:, 0], [1 / 3, 2 / 3]))}
            del ctx
        pack["val"]["bank_raw"] = pack["val"]["x"][pack["val"]["healthy"]]
        pack["val"]["bank_rnd"] = pack["val"]["rnd"][pack["val"]["healthy"]]
        cache.append(pack)
        print(f"fold {fold}: healthy_rul={healthy_rul:.1f} anomaly_rul={anomaly_rul:.1f} "
              f"train_healthy={healthy.mean():.2f} "
              f"test_pos={pack['test']['y'].mean():.2f}")

    out = {"f_classes": {}, "raw": {}, "rnd": {}, "facts": facts,
           "regime_occupancy": {}}

    for pk in cache:
        occ = {}
        for name in ("val", "test"):
            counts = np.bincount(pk[name]["reg"], minlength=6)
            occ[name] = (counts / counts.sum()).round(3).tolist()
        tr = np.bincount(pk["reg_tr"], minlength=6)
        occ["train"] = (tr / tr.sum()).round(3).tolist()
        out["regime_occupancy"][str(pk["fold"])] = occ

    for key, bank_key in (("raw", "bank_raw"), ("rnd", "bank_rnd")):
        scores, ys, engs, cfgs = [], [], [], []
        for pk in cache:
            b, k = grid_select(pk["val"][bank_key], pk["val"][key], pk["val"]["y"])
            cfgs.append({"fold": pk["fold"], "bank": b, "k": k})
            scores.append(knn_scores(pk["val"][bank_key][:b], pk["test"][key], k))
            ys.append(pk["test"]["y"])
            engs.append(pk["test"]["engine"])
        out[key] = {"auroc": float(roc_auc_score(np.concatenate(ys), np.concatenate(scores))),
                    "cfg": cfgs}

    for f_class in F_CLASSES:
        val_auc, test_auc, cfg_folds, r2s = [], [], [], []
        s_res, ys, engs, s_folds = [], [], [], []
        for pk in cache:
            res_tr = fit_residual(f_class, pk["x_tr"], pk["w_tr"], pk["reg_tr"], pk["phase_tr"])
            r_tr = res_tr(pk["x_tr"], pk["w_tr"], pk["reg_tr"], pk["phase_tr"])
            r2 = 1 - (r_tr ** 2).mean(0) / (pk["x_tr"] ** 2).mean(0)
            r2s.append(r2)
            bank = r_tr[pk["healthy_tr"]]
            res_va = res_tr(pk["val"]["x"], pk["val"]["w"], pk["val"]["reg"], pk["val"]["phase"])
            res_te = res_tr(pk["test"]["x"], pk["test"]["w"], pk["test"]["reg"], pk["test"]["phase"])
            b, k = grid_select(bank, res_va, pk["val"]["y"])
            cfg_folds.append({"fold": pk["fold"], "bank": b, "k": k})
            val_auc.append(roc_auc_score(pk["val"]["y"], knn_scores(bank[:b], res_va, k)))
            s = knn_scores(bank[:b], res_te, k)
            test_auc.append(roc_auc_score(pk["test"]["y"], s))
            s_res.append(s)
            s_folds.append(s)
            ys.append(pk["test"]["y"])
            engs.append(pk["test"]["engine"])
        out["f_classes"][f_class] = {
            "val_auroc_mean": float(np.mean(val_auc)),
            "test_auroc_mean": float(np.mean(test_auc)),
            "pooled_test_auroc": float(roc_auc_score(np.concatenate(ys), np.concatenate(s_res))),
            "per_sensor_r2": np.mean(r2s, 0).round(4).tolist(),
            "cfg": cfg_folds,
            "_s_folds": s_folds}
        print(f_class, "val", round(float(np.mean(val_auc)), 4),
              "test", round(float(np.mean(test_auc)), 4))

    # attribution: which implementation detail moves the N-CMAPSS number?
    attr = {}
    for fit_healthy in (False, True):
        for bank_src in ("val", "train"):
            ya, sa = [], []
            for pk in cache:
                src = pk["x_tr"][pk["healthy_tr"]] if fit_healthy else pk["x_tr"]
                rr = pk["reg_tr"][pk["healthy_tr"]] if fit_healthy else pk["reg_tr"]
                mu_f = np.stack([src[rr == r].mean(0) if (rr == r).any() else src.mean(0)
                                 for r in range(6)])
                r_tr = pk["x_tr"] - mu_f[pk["reg_tr"]]
                r_va = pk["val"]["x"] - mu_f[pk["val"]["reg"]]
                r_te = pk["test"]["x"] - mu_f[pk["test"]["reg"]]
                if bank_src == "val":
                    bank = r_va[pk["val"]["healthy"]]
                else:
                    bank = r_tr[pk["healthy_tr"]]
                b, k = grid_select(bank, r_va, pk["val"]["y"])
                sa.append(knn_scores(bank[:b], r_te, k))
                ya.append(pk["test"]["y"])
            key = f"fit_{'healthy' if fit_healthy else 'all'}_bank_{bank_src}"
            attr[key] = float(roc_auc_score(np.concatenate(ya), np.concatenate(sa)))
    out["attribution"] = attr
    print("attribution:", {k: round(v, 4) for k, v in attr.items()})

    best = max(F_CLASSES, key=lambda c: out["f_classes"][c]["val_auroc_mean"])
    out["selected_by_val"] = best
    print("selected by val:", best, "pooled test", out["f_classes"][best]["pooled_test_auroc"])

    # per-unit Spearman(score, time) for res(best)/raw/rnd
    from scipy.stats import spearmanr
    sp = {"res": [], "raw": [], "rnd": []}
    for i, pk in enumerate(cache):
        sc_res = out["f_classes"][best]["_s_folds"][i]
        sp["res"].append(float(spearmanr(sc_res, np.arange(len(sc_res))).statistic))
        for key in ("raw", "rnd"):
            b, k = out[key]["cfg"][i]["bank"], out[key]["cfg"][i]["k"]
            bank = pk["val"]["bank_" + key][:b]
            sc = knn_scores(bank, pk["test"][key], k)
            rho = spearmanr(sc, np.arange(len(sc))).statistic
            sp[key].append(float(rho))
    for c in F_CLASSES:
        out["f_classes"][c].pop("_s_folds", None)
    out["spearman_vs_order"] = {k: float(np.mean(v)) for k, v in sp.items()}
    json.dump(out, open(OUT / "ncmapss_diag.json", "w"), indent=1)
    print("spearman(raw)", out["spearman_vs_order"]["raw"], "spearman(rnd)",
          out["spearman_vs_order"]["rnd"])
    print("saved", OUT / "ncmapss_diag.json")


if __name__ == "__main__":
    main()
