"""V8 figures: winner heatmap, forest with C-MAPSS, synthetic win-map, MDE."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
FIG = ROOT / "docs" / "figures"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def heatmap():
    names = ["bearings_xjtu", "bearings_pronostia", "bearings_pronostia_full",
             "battery_aux", "milling_aux"]
    methods = ["x", "res", "zs", "pca", "rnd", "mr", "self", "selfN", "if", "ae"]
    mat = []
    for n in names:
        d = json.load(open(EXT / f"{n}_gauntlet.json"))
        mat.append([d[m]["auroc"] if m in d and d[m].get("auroc") else np.nan for m in methods])
    mat = np.array(mat)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(methods)), methods)
    ax.set_yticks(range(len(names)), [n.replace("bearings_", "") for n in names])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if mat[i, j] < 0.75 else "k")
    fig.colorbar(im, label="pooled AUROC")
    ax.set_title("External datasets: pooled AUROC (unit-disjoint folds, val-selected configs)")
    save(fig, "fig12_winner_heatmap")


def forest():
    d = json.load(open(EXT / "v8_bias_fixes.json"))
    rows = d["meta_rows"]
    order = sorted(rows, key=lambda n: rows[n][0])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, n in enumerate(order):
        m, se = rows[n]
        ax.errorbar(m, i, xerr=1.96 * se, fmt="o", color="tab:blue" if not n.startswith("CMAPSS") else "tab:red")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("margin: residual - best cheap baseline (AUROC)")
    ax.set_title("No-free-lunch margins (red: C-MAPSS)")
    save(fig, "fig13_forest_all")


def synth_map():
    runs = json.load(open(EXT / "synth_results.json"))
    dts = ["drift", "dynamics", "variance", "regime_dep", "none"]
    ks = [1, 3, 6]
    methods = ["x", "res", "zs", "pca", "rnd", "self"]
    grid = np.full((len(methods), len(dts) * len(ks)), np.nan)
    col = 0
    labels = []
    for dt in dts:
        for K in ks:
            sel = [r for r in runs if r["cfg"].get("dtype") == dt and r["cfg"].get("K") == K]
            if sel:
                for mi, m in enumerate(methods):
                    vals = [r["auroc"][m] for r in sel if r["auroc"].get(m) is not None]
                    grid[mi, col] = np.mean(vals) if vals else np.nan
            col += 1
        labels.append(dt)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    im = ax.imshow(grid, cmap="magma", aspect="auto")
    ax.set_yticks(range(len(methods)), methods)
    ticks = [i * len(ks) + len(ks) // 2 for i in range(len(dts))]
    ax.set_xticks(ticks, labels)
    fig.colorbar(im, label="mean AUROC")
    ax.set_title("Synthetic sweep: mean AUROC by degradation type x regimes (K=1,3,6)")
    save(fig, "fig14_synth_map")


def mde():
    d = json.load(open(EXT / "v8_bias_fixes.json"))
    xs, ys, cols = [], [], []
    for name, r in d["datasets"].items():
        for pair, v in r["mde"].items():
            xs.append(name.replace("bearings_", ""))
            ys.append(v["mde80"])
            cols.append("tab:red" if v["underpowered"] else "tab:green")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.scatter(xs, ys, c=cols, s=8, alpha=0.6)
    ax.axhline(0.1, color="k", ls="--", lw=0.8)
    ax.set_ylabel("MDE at 80% power (AUROC)")
    ax.set_title("Minimal detectable effect per pair (red: underpowered, MDE > 0.1)")
    save(fig, "fig15_mde")


if __name__ == "__main__":
    heatmap()
    forest()
    synth_map()
    mde()
