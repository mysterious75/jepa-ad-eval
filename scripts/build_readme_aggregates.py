"""Build minimal aggregate JSONs for the public README/audit checks.

Run in the full private worktree that still has ignored local per-fold JSONs
and stored score arrays. The generated outputs contain only aggregate numbers
(no raw features, per-window scores, checkpoints, or datasets).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_SPECS = [
    ("bearings_xjtu_gauntlet.json", "XJTU-SY"),
    ("bearings_xjtu10_gauntlet.json", "XJTU-SY-10"),
    ("bearings_pronostia_gauntlet.json", "PRONOSTIA-7"),
    ("bearings_pronostia_full_gauntlet.json", "PRONOSTIA-full"),
    ("battery_aux_gauntlet.json", "Battery"),
    ("milling_aux_gauntlet.json", "Milling"),
]


def load_json(rel: str | Path):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    _, inv = np.unique(s, return_inverse=True)
    for i in range(inv.max() + 1):
        m = inv == i
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def bootstrap_ci(y, s, unit, b: int = 1000, seed: int = 0):
    ys = np.asarray(y).astype(int)
    ss = np.asarray(s, dtype=float)
    uu = np.asarray(unit)
    uniq = np.unique(uu)
    groups = [np.flatnonzero(uu == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        pick = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate([groups[i] for i in pick])
        yi, si = ys[rows], ss[rows]
        if yi.min() == yi.max():
            continue
        v = rank_auc(yi, si)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def build_cmapss_fold_aucs() -> dict:
    out = {}
    for ds in ("fd002", "fd004"):
        out[ds] = {}
        for fold in range(5):
            base = ROOT / "data" / f"processed_{ds}_rep{fold}"
            phys = json.loads((base / "physics" / f"physics_fold{fold}.json").read_text(encoding="utf-8"))
            info = json.loads((base / "audit2" / f"infofair_fold{fold}.json").read_text(encoding="utf-8"))
            for m in ("1b_regmean", "1b_mlp", "1b_poly2"):
                if m in phys["test"]:
                    out[ds].setdefault(m, []).append(float(phys["test"][m]))
            for m in ("jepa__plain", "rndenc__plain", "raw_fut__plain", "jepa__residual"):
                if m in info["test"]:
                    out[ds].setdefault(m, []).append(float(info["test"][m]))
    return out


def build_external_ci() -> dict:
    out = {}
    for filename, dataset in EXTERNAL_SPECS:
        d = load_json(f"data/external/{filename}")
        allowed = ("x", "res", "zs", "pca", "rnd", "mr", "selfN", "if", "ae", "ae0", "cx", "cr")
        candidates = {k: v for k, v in d.items()
                      if k in allowed and isinstance(v, dict) and v.get("auroc") is not None}
        winner = max(candidates, key=lambda k: candidates[k]["auroc"])
        scores = np.load(ROOT / "data" / "external" / filename.replace("_gauntlet.json", "_scores.npz"),
                         allow_pickle=True)
        ci = bootstrap_ci(scores["y"], scores[winner], scores["unit"])
        if ci is None:
            raise SystemExit(f"bootstrap failed for {dataset}")
        out[filename.replace("_gauntlet.json", "")] = {
            "dataset": dataset,
            "winner": winner,
            "auroc": float(candidates[winner]["auroc"]),
            "ci": ci,
            "bootstrap": {"B": 1000, "seed": 0, "unit_level": True},
        }
    return out


def build_runtime() -> dict:
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    from src.models.baselines import LSTMDecoder
    from src.models.jepa_1d import build_model

    meta2 = json.loads((ROOT / "data/processed_fd002/metadata.json").read_text(encoding="utf-8"))
    meta1 = json.loads((ROOT / "data/processed_fd001/metadata.json").read_text(encoding="utf-8"))
    cfg2 = load_config("configs/jepa_fd002.yaml")
    cfg1 = load_config("configs/jepa_fd001.yaml")
    m2 = build_model(cfg2["model"], in_features=len(meta2["features"]),
                     ema_momentum=cfg2["train"]["ema_momentum"])
    m1 = build_model(cfg1["model"], in_features=len(meta1["features"]),
                     ema_momentum=cfg1["train"]["ema_momentum"])
    lstm = LSTMDecoder(len(meta2["features"]), latent_dim=32, hidden=64)

    sys.path.insert(0, str(ROOT / "scripts"))
    import gauntlet as G
    gauntlet_params = {f"in_features_{d}": (lambda m: sum(p.numel() for p in m.parameters()))(G.LSTMAE(d))
                       for d in (14, 18, 20)}
    return {
        "generated_by": "scripts/build_readme_aggregates.py",
        "provenance": {
            "jepa": "built locally from configs/jepa_fd00{1,2}.yaml and src/models/jepa_1d.py",
            "lstm_ae": "src.models.baselines.LSTMDecoder(latent_dim=32, hidden=64), 20 input features",
            "lstm_ae_gauntlet": "scripts/gauntlet.py LSTMAE (hidden=16), 14/18/20 input features",
        },
        "input_features": {"fd001": len(meta1["features"]), "fd002": len(meta2["features"])},
        "parameter_counts": {
            "jepa_fd001": {"total": sum(p.numel() for p in m1.parameters()),
                           "trainable": sum(p.numel() for p in m1.parameters() if p.requires_grad),
                           "in_features": len(meta1["features"]), "config": "configs/jepa_fd001.yaml"},
            "jepa_fd002": {"total": sum(p.numel() for p in m2.parameters()),
                           "trainable": sum(p.numel() for p in m2.parameters() if p.requires_grad),
                           "in_features": len(meta2["features"]), "config": "configs/jepa_fd002.yaml"},
            "lstm_ae_fair": {"total": sum(p.numel() for p in lstm.parameters()),
                             "in_features": len(meta2["features"]),
                             "source": "src/models/baselines.py:LSTMDecoder"},
            "lstm_ae_gauntlet": gauntlet_params,
        },
    }


def main() -> None:
    ext = ROOT / "data" / "external"
    (ext / "cmapss_fold_aucs.json").write_text(
        json.dumps({
            "generated_by": "scripts/build_readme_aggregates.py",
            "provenance": "Extracted from local data/processed_fd00{2,4}_rep*/{physics,audit2}/*_fold*.json; per-window score arrays are not included.",
            "fold_test_auc": build_cmapss_fold_aucs(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (ext / "readme_uncertainty.json").write_text(
        json.dumps({
            "generated_by": "scripts/build_readme_aggregates.py",
            "provenance": "External winner CIs recomputed by unit-level bootstrap B=1000 seed=0 from local data/external/*_scores.npz; score arrays are not included.",
            "external_bootstrap_ci": build_external_ci(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (ext / "readme_runtime.json").write_text(
        json.dumps(build_runtime(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("wrote cmapss_fold_aucs.json, readme_uncertainty.json, readme_runtime.json")


if __name__ == "__main__":
    main()
