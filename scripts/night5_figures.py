"""W5b: figures for the paper draft (PNG + PDF in docs/figures/).

fig1_auroc_vs_epoch      val/test strict AUROC vs epoch (epoch 0 included), FD002+FD004
fig2_forest              paired bootstrap differences of JEPA vs each baseline (Night 3 + 4)
fig3_bank_k_sensitivity  bank-size / k sensitivity per method (from night5_fairness.json)
fig4_geometry_trace      effective rank / regime silhouette / AUROC vs epoch (trace JSONL)
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, ds in zip(axes, ("fd002", "fd004")):
        d = json.loads((ROOT / "data" / f"processed_{ds}" / "night3" / "night3_analysis.json")
                       .read_text(encoding="utf-8"))
        ep = sorted(int(e) for e in d["curve"])
        val = [d["curve"][str(e)]["val_mean"] for e in ep]
        test = [d["curve"][str(e)]["test_mean"] for e in ep]
        ax.errorbar(ep, val, yerr=[d["curve"][str(e)]["val_std"] for e in ep], label="val",
                    marker="o", capsize=2)
        ax.errorbar(ep, test, yerr=[d["curve"][str(e)]["test_std"] for e in ep], label="test",
                    marker="s", capsize=2)
        ax.set_title(ds.upper())
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("strict AUROC (target kNN5)")
    axes[1].legend()
    save(fig, "fig1_auroc_vs_epoch")


def fig_forest() -> None:
    rows = []
    for ds in ("fd002", "fd004"):
        d = json.loads((ROOT / "data" / f"processed_{ds}" / "night3" / "night3_analysis.json")
                       .read_text(encoding="utf-8"))
        for ref, r in d["comparisons"].items():
            rows.append((f"{ds.upper()} vs {ref}", r["mean_diff"], r["ci_low"], r["ci_high"]))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1))
    for i, (label, m, lo, hi) in enumerate(rows):
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", capsize=3)
        ax.text(hi + 0.01, i, label, va="center", fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks([])
    ax.set_xlabel("paired engine-bootstrap difference in strict AUROC (JEPA - baseline)")
    save(fig, "fig2_forest")


def fig_bank_k() -> None:
    paths = glob.glob(str(ROOT / "data" / "processed_fd00*" / "night5" / "night5_fairness.json"))
    if not paths:
        print("skip bank/k figure: no fairness results yet")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, p in zip(axes, sorted(paths)):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        ax.set_title(f"{d['dataset'].upper()} (val AUROC, best k per bank size)")
        for method, grid in d["grid_val"].items():
            sizes = {}
            for cfg, auc in grid.items():
                v, k = cfg.rsplit("_k", 1)
                if v.startswith("size") or v == "all":
                    n = int(v[4:]) if v != "all" else d["n_bank"]
                    sizes[n] = max(sizes.get(n, 0), auc)
            xs = sorted(sizes)
            ax.plot(xs, [sizes[x] for x in xs], marker="o", label=method)
        ax.set_xscale("log")
        ax.set_xlabel("bank size (best k on val)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save(fig, "fig3_bank_k_sensitivity")


def fig_trace() -> None:
    paths = glob.glob(str(ROOT / "logs" / "night5_trace_*.jsonl"))
    if not paths:
        print("skip geometry figure: no traces yet")
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for p in paths:
        recs = [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines()]
        label = Path(p).stem.replace("night5_trace_", "")
        ep = [r["epoch"] for r in recs]
        axes[0].plot(ep, [r["effective_rank"] for r in recs], marker=".", label=label)
        axes[1].plot(ep, [r.get("silhouette_regime", np.nan) for r in recs], marker=".")
        axes[2].plot(ep, [r["val_knn5"] for r in recs], marker=".", linestyle="--")
        axes[2].plot(ep, [r["test_knn5"] for r in recs], marker=".")
    axes[0].set_title("effective rank")
    axes[1].set_title("regime silhouette")
    axes[2].set_title("kNN5 AUROC (dashed=val, solid=test)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save(fig, "fig4_geometry_trace")


if __name__ == "__main__":
    fig_curves()
    fig_forest()
    fig_bank_k()
    fig_trace()
