"""Forest plot of physics methods vs JEPA / random encoder / raw kNN on fresh folds.

Reads data/processed_{fd002,fd004}/physics/physics_pooled.json and writes
docs/figures/fig8_physics_forest.{png,pdf}.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    pools = {ds: json.loads((ROOT / "data" / f"processed_{ds}" / "physics"
                             / "physics_pooled.json").read_text(encoding="utf-8"))
             for ds in ("fd002", "fd004")}
    methods = sorted(set.intersection(*(set(p["methods"]) for p in pools.values())))
    bases = ("jepa", "rndenc", "raw_fut")
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(methods) * len(bases) / 2 + 2),
                             sharey=False)
    for ax, (ds, p) in zip(axes, pools.items()):
        y = 0
        yticks, ylabels = [], []
        for m in methods:
            for b in bases:
                r = p["methods"][m][f"vs_{b}"]
                lo, hi = r["ci95"]
                color = {"jepa": "tab:blue", "rndenc": "tab:orange", "raw_fut": "tab:green"}[b]
                ax.plot([lo, hi], [y, y], color=color, lw=1.2)
                ax.plot(r["mean_diff"], y, "o", color=color, ms=4)
                y += 1
            yticks.append(y - 1.5)
            ylabels.append(m)
            y += 1
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=7)
        ax.set_xlabel("AUROC difference (method - baseline), 95% engine bootstrap CI")
        ax.set_title(f"{ds.upper()} ({p['folds']} folds)")
        ax.invert_yaxis()
        for b, c in zip(bases, ("tab:blue", "tab:orange", "tab:green")):
            ax.plot([], [], color=c, label=b)
        ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "fig8_physics_forest"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
