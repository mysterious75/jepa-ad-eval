"""Phase 0a: epoch-0 (untrained) vs trained target_knn5 AUROC, plus per-epoch val curves.

Cheap diagnostics from existing artifacts (no retraining):
- FD004: per-epoch val AUROC (surprise mode, the score training selects on) from the 5
  Kaggle jsonl logs.
- FD001: per-epoch val AUROC from the v10 history JSON.
- FD002/FD004 knn5 endpoints: epoch-0 = random-init encoder kNN (night_baselines npz),
  trained = frozen target_knn5 from the 5 Kaggle seed runs.
Outputs data/processed/night2_epoch_curve.json and docs/night2_epoch_curve.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "data" / "processed" / "night2_epoch_curve.json"
OUT_PNG = ROOT / "docs" / "night2_epoch_curve.png"


def mean_std(rows: list[list[float]]) -> dict:
    n = min(len(r) for r in rows)
    arr = np.array([r[:n] for r in rows], dtype=float)
    return {"n_seeds": len(rows), "mean": arr.mean(0).tolist(), "std": arr.std(0).tolist()}


def load_fd004_curve() -> dict:
    log_dir = ROOT / "data" / "kaggle_fd004" / "logs"
    seeds, epochs = {}, None
    for p in sorted(log_dir.glob("fair_jepa_fd004_seed*.jsonl")):
        seed = p.stem.split("seed")[-1]
        vals, eps = [], []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            eps.append(int(rec["epoch"]))
            vals.append(float(rec["val_auroc"]))
        seeds[seed] = vals
        epochs = eps
    return {"epochs": epochs, **mean_std(list(seeds.values()))}


def load_fd001_curve() -> dict:
    p = ROOT / "data" / "kaggle_artifacts" / "v10" / "jepa_fd001_history.json"
    h = json.loads(p.read_text(encoding="utf-8"))["history"]
    return {
        "epochs": [int(r["epoch"]) for r in h],
        "n_seeds": 1,
        "mean": [float(r["val_auroc"]) for r in h],
        "std": [0.0] * len(h),
    }


def knn5_endpoints() -> dict:
    import sys

    sys.path.insert(0, str(ROOT))
    from src.evaluation.eval_ad import val_auroc_for

    out = {}
    for subset, dirname, summary_path, pattern, seed_dir in [
        ("FD002", "processed_fd002", "fair_summary.json", "fair_jepa_seed*.json", "processed_fd002"),
        ("FD004", "processed_fd004", "fair_summary_fd004.json", "fair_jepa_fd004_seed*.json",
         "kaggle_fd004/data/processed_fd004"),
    ]:
        z = np.load(ROOT / "data" / dirname / "night_baselines_scores.npz")
        val = dict(np.load(ROOT / "data" / dirname / "val.npz"))
        test = dict(np.load(ROOT / "data" / dirname / "test.npz"))
        from sklearn.metrics import roc_auc_score

        ep0_val = [val_auroc_for(z[f"rndenc_knn5_{s}__val"], val) for s in ("42", "123", "456", "789", "1011")]
        ep0_test = []
        for s in ("42", "123", "456", "789", "1011"):
            sc = z[f"rndenc_knn5_{s}__test"]
            m = test["clear"].astype(bool)
            ep0_test.append(float(roc_auc_score(test["y"][m], sc[m])))
        summary = json.loads((ROOT / "data" / dirname / summary_path).read_text(encoding="utf-8"))
        trained = summary["jepa"]["modes"]["target_knn5"]["strict_auroc"]
        vals = []
        for p in sorted((ROOT / "data" / seed_dir).glob(pattern)):
            d = json.loads(p.read_text(encoding="utf-8"))
            vals.append(float(d["eval"]["modes"]["target_knn5"]["val_auroc"]))
        out[subset] = {
            "epoch0_val_auroc_mean": float(np.mean(ep0_val)),
            "epoch0_val_auroc_std": float(np.std(ep0_val)),
            "epoch0_val_auroc_values": [float(v) for v in ep0_val],
            "epoch0_test_auroc_mean": float(np.mean(ep0_test)),
            "epoch0_test_auroc_std": float(np.std(ep0_test)),
            "epoch0_test_auroc_values": [float(v) for v in ep0_test],
            "trained_val_auroc_mean": float(np.mean(vals)),
            "trained_val_auroc_std": float(np.std(vals)),
            "trained_val_auroc_values": [float(v) for v in vals],
            "trained_test_auroc_mean": float(trained["mean"]),
            "trained_test_auroc_std": float(trained["std"]),
            "trained_test_auroc_values": [float(v) for v in trained["values"]],
        }
    return out


def plot(curves: dict, endpoints: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for name, c in [("FD004 (5 seeds, val, surprise)", curves["fd004"]),
                    ("FD001 (1 seed, val, surprise)", curves["fd001"])]:
        e = np.asarray(c["epochs"]); m = np.asarray(c["mean"]); s = np.asarray(c["std"])
        ax.plot(e, m, label=name)
        ax.fill_between(e, m - s, m + s, alpha=0.2)
    ax.set_xlabel("epoch"); ax.set_ylabel("val AUROC (surprise mode)")
    ax.set_title("Per-epoch val AUROC during training")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[1]
    labels = ["FD002", "FD004"]
    x = np.arange(len(labels)); w = 0.2
    ep0_t = [endpoints[k]["epoch0_test_auroc_mean"] for k in labels]
    tr_t = [endpoints[k]["trained_test_auroc_mean"] for k in labels]
    ep0_v = [endpoints[k]["epoch0_val_auroc_mean"] for k in labels]
    tr_v = [endpoints[k]["trained_val_auroc_mean"] for k in labels]
    ax.bar(x - 1.5 * w, ep0_v, w, label="epoch 0 val")
    ax.bar(x - 0.5 * w, tr_v, w, label="trained val")
    ax.bar(x + 0.5 * w, ep0_t, w, label="epoch 0 test")
    ax.bar(x + 1.5 * w, tr_t, w, label="trained test")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("target_knn5 AUROC (strict)")
    ax.set_title("Untrained vs trained JEPA encoder")
    ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


def main() -> None:
    curves = {"fd004": load_fd004_curve(), "fd001": load_fd001_curve()}
    endpoints = knn5_endpoints()
    payload = {
        "note": (
            "Per-epoch val curves are the surprise-mode val AUROC (the score used for "
            "checkpoint selection). target_knn5 endpoints come from the random-init "
            "encoder baseline (epoch 0) and the 5 trained Kaggle runs."
        ),
        "curves": curves,
        "knn5_endpoints": endpoints,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    plot(curves, endpoints)
    print(json.dumps(endpoints, indent=1))
    print("saved", OUT_JSON)
    print("saved", OUT_PNG)


if __name__ == "__main__":
    main()
