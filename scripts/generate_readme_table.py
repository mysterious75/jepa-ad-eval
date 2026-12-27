"""Generate the README results table and meta summary from stored artifacts.

Usage:
    python scripts/generate_readme_table.py --write
    python scripts/generate_readme_table.py --check

The generator reads pooled result JSONs and stored score arrays; it does not
contain hand-typed result numbers. It writes data/external/readme_results.json
so the number audit can trace every README value to an artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "data" / "external" / "readme_results.json"
TABLE_START = "<!-- BEGIN GENERATED RESULTS TABLE -->"
TABLE_END = "<!-- END GENERATED RESULTS TABLE -->"
META_START = "<!-- BEGIN GENERATED META SUMMARY -->"
META_END = "<!-- END GENERATED META SUMMARY -->"

GAUNTLET_ROWS = [
    ("bearings_xjtu_gauntlet.json", "XJTU-SY"),
    ("bearings_xjtu10_gauntlet.json", "XJTU-SY-10"),
    ("bearings_pronostia_gauntlet.json", "PRONOSTIA-7"),
    ("bearings_pronostia_full_gauntlet.json", "PRONOSTIA-full"),
    ("battery_aux_gauntlet.json", "Battery"),
    ("milling_aux_gauntlet.json", "Milling"),
]

LABELS = {
    "x": "raw sensor summary",
    "res": "context residual",
    "zs": "z-scored residual",
    "pca": "PCA",
    "rnd": "random encoder",
    "mr": "MiniRocket",
    "selfN": "first-N self-reference",
    "if": "isolation forest",
    "ae": "autoencoder",
    "ae0": "untrained autoencoder",
    "cx": "unit-centred raw",
    "cr": "unit-centred random",
    "raw": "raw sensor window",
    "edmd": "EDMD",
    "residual": "context residual",
    "physics__1b_regmean": "residual 1b_regmean",
    "physics__1b_poly2": "residual 1b_poly2",
    "physics__1b_mlp": "residual 1b_mlp",
    "raw_fut__plain": "raw-future mean (plain)",
    "raw_fut__ops_concat": "raw-future mean (ops concat)",
    "rndenc__plain": "random encoder (plain)",
    "rndenc__ops_concat": "random encoder (ops concat)",
}


def load_json(rel: str | Path):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def label(key: str) -> str:
    return LABELS.get(key, key)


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


def mean_std(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def cmapss_row(ds: str) -> dict:
    infofair = load_json("data/processed_fd002/audit2/infofair_pooled.json")
    methods = infofair[ds]["methods"]
    winner = max(methods, key=lambda k: methods[k]["auroc"])
    cheap = [k for k in ("raw_fut__plain", "raw_fut__ops_concat", "rndenc__plain", "rndenc__ops_concat") if k in methods]
    best_cheap = max(cheap, key=lambda k: methods[k]["auroc"])
    fold_vals = []
    method_key = winner.split("__", 1)[-1]
    for p in sorted((ROOT / "data").glob(f"processed_{ds}_rep*/physics/physics_fold*.json")):
        fold_vals.append(float(load_json(p)["test"][method_key]))
    mu, sd = mean_std(fold_vals)
    return {
        "dataset": f"C-MAPSS {ds.upper()}",
        "artifact": "data/processed_fd002/audit2/infofair_pooled.json",
        "winner": winner,
        "winner_label": label(winner),
        "winner_auroc": float(methods[winner]["auroc"]),
        "uncertainty": {"type": "fold_mean_std", "mean": mu, "std": sd, "n_folds": len(fold_vals)},
        "best_cheap": best_cheap,
        "best_cheap_label": label(best_cheap),
        "best_cheap_auroc": float(methods[best_cheap]["auroc"]),
        "margin": float(methods[winner]["auroc"] - methods[best_cheap]["auroc"]),
    }


def ncmapss_row() -> dict:
    d = load_json("data/audit2/ncmapss_ds02_006.json")["summary"]
    values = {k: v for k, v in d.items() if isinstance(v, dict) and "auroc" in v and v["auroc"] is not None}
    winner = max(values, key=lambda k: values[k]["auroc"])
    cheap_keys = [k for k in ("raw", "rnd", "mr") if k in values]
    best_cheap = max(cheap_keys, key=lambda k: values[k]["auroc"])
    return {
        "dataset": "N-CMAPSS DS02-006",
        "artifact": "data/audit2/ncmapss_ds02_006.json",
        "winner": winner,
        "winner_label": label(winner),
        "winner_auroc": float(values[winner]["auroc"]),
        "uncertainty": {"type": "none", "note": "no test CI stored"},
        "best_cheap": best_cheap,
        "best_cheap_label": label(best_cheap),
        "best_cheap_auroc": float(values[best_cheap]["auroc"]),
        "margin": float(values[winner]["auroc"] - values[best_cheap]["auroc"]),
    }


def external_row(filename: str, dataset: str) -> dict:
    d = load_json(f"data/external/{filename}")
    allowed = ("x", "res", "zs", "pca", "rnd", "mr", "selfN", "if", "ae", "ae0", "cx", "cr")
    candidates = {k: v for k, v in d.items() if k in allowed and isinstance(v, dict) and v.get("auroc") is not None}
    winner = max(candidates, key=lambda k: candidates[k]["auroc"])
    cheap_keys = [k for k in ("x", "zs", "pca", "rnd", "mr", "selfN") if k in candidates]
    best_cheap = max(cheap_keys, key=lambda k: candidates[k]["auroc"])
    scores = np.load(ROOT / "data" / "external" / filename.replace("_gauntlet.json", "_scores.npz"), allow_pickle=True)
    ci = bootstrap_ci(scores["y"], scores[winner], scores["unit"])
    return {
        "dataset": dataset,
        "artifact": f"data/external/{filename}",
        "winner": winner,
        "winner_label": label(winner),
        "winner_auroc": float(candidates[winner]["auroc"]),
        "uncertainty": {"type": "bootstrap_ci" if ci else "none", "ci": ci},
        "best_cheap": best_cheap,
        "best_cheap_label": label(best_cheap),
        "best_cheap_auroc": float(candidates[best_cheap]["auroc"]),
        "margin": float(candidates[winner]["auroc"] - candidates[best_cheap]["auroc"]),
    }


def smd_row() -> dict:
    d = load_json("data/processed/audit2/smd.json")
    pooled = d["pooled"]
    winner = max(pooled, key=lambda k: pooled[k])
    cheap_keys = [k for k in ("raw", "edmd") if k in pooled]
    best_cheap = max(cheap_keys, key=lambda k: pooled[k])
    per_key = {"raw": "auroc_raw", "residual": "auroc_res", "edmd": "auroc_edmd"}[winner]
    vals = [m[per_key] for m in d["per_machine"].values() if per_key in m]
    mu, sd = mean_std(vals)
    return {
        "dataset": "SMD",
        "artifact": "data/processed/audit2/smd.json",
        "winner": winner,
        "winner_label": label(winner),
        "winner_auroc": float(pooled[winner]),
        "uncertainty": {"type": "machine_mean_std", "mean": mu, "std": sd, "n": len(vals)},
        "best_cheap": best_cheap,
        "best_cheap_label": label(best_cheap),
        "best_cheap_auroc": float(pooled[best_cheap]),
        "margin": float(pooled[winner] - pooled[best_cheap]),
    }


def build_rows() -> list[dict]:
    rows = [cmapss_row("fd002"), cmapss_row("fd004"), ncmapss_row()]
    rows += [external_row(f, ds) for f, ds in GAUNTLET_ROWS]
    rows.append(smd_row())
    return rows


def fmt_uncertainty(r: dict) -> str:
    u = r["uncertainty"]
    if u["type"] == "fold_mean_std":
        return f"{r['winner_auroc']:.4f} [fold mean {u['mean']:.4f}+/-{u['std']:.4f}, n={u['n_folds']}]"
    if u["type"] == "bootstrap_ci" and u.get("ci"):
        return f"{r['winner_auroc']:.4f} [95% CI {u['ci'][0]:.4f} to {u['ci'][1]:.4f}]"
    if u["type"] == "machine_mean_std":
        return f"{r['winner_auroc']:.4f} [machine mean {u['mean']:.4f}+/-{u['std']:.4f}, n={u['n']}]"
    return f"{r['winner_auroc']:.4f} [no test CI stored]"


def format_table(rows: list[dict]) -> str:
    lines = [
        "| Dataset | Winner (deployable) | AUROC [uncertainty] | Best cheap baseline (AUROC) | Winner - cheap baseline |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['winner_label']} | {fmt_uncertainty(r)} | "
            f"{r['best_cheap_label']} ({r['best_cheap_auroc']:.4f}) | {r['margin']:+.4f} |"
        )
    return "\n".join(lines)


def available_meta() -> dict:
    d = load_json("data/external/review_recompute.json")["meta_deployable"]
    keys = [
        "nonnested_excl_selfn_noncmapss",
        "nonnested_incl_selfn_noncmapss",
        "nonnested_excl_selfn_all",
        "nonnested_incl_selfn_all",
    ]
    return {k: d[k] for k in keys}


def format_meta(meta: dict) -> str:
    def line(key: str, text: str) -> str:
        x = meta[key]
        return f"- {text}: {x['pooled']:.4f} (95% CI {x['ci'][0]:.4f} to {x['ci'][1]:.4f}; k={x['k']}, I2={x['I2']:.1f}%)."
    return "\n".join([
        line("nonnested_excl_selfn_noncmapss", "Non-C-MAPSS, deployable, non-nested, `selfN` excluded"),
        line("nonnested_incl_selfn_noncmapss", "Non-C-MAPSS, deployable, non-nested, `selfN` included"),
        line("nonnested_excl_selfn_all", "All non-nested deployable datasets, `selfN` excluded"),
        line("nonnested_incl_selfn_all", "All non-nested deployable datasets, `selfN` included"),
        "",
        "PRONOSTIA-7 is nested inside PRONOSTIA-full, and XJTU-SY-8 is nested inside XJTU-SY-10; nested pairs are not treated as independent meta-analysis rows.",
    ])


def payload(rows: list[dict]) -> dict:
    return {
        "generated_by": "scripts/generate_readme_table.py",
        "note": "Generated from stored artifacts; do not hand-edit.",
        "cheap_baseline_definition": {
            "c_mapss": "plain raw-future mean or plain random encoder (ops-concat variants included)",
            "ncmapss": "raw, random encoder, or MiniRocket",
            "external_gauntlets": "raw, z-score, PCA, random encoder, MiniRocket, or deployable selfN",
            "smd": "raw or EDMD",
            "oracle_self": "excluded from winners and cheap baselines",
        },
        "rows": rows,
        "meta_deployable": available_meta(),
    }


def replace_block(text: str, start: str, end: str, body: str) -> str:
    if start not in text or end not in text:
        raise SystemExit(f"missing README markers: {start} / {end}")
    a = text.index(start) + len(start)
    b = text.index(end)
    return text[:a] + "\n" + body + "\n" + text[b:]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--check"
    rows = build_rows()
    table = format_table(rows)
    meta = format_meta(available_meta())
    readme_path = ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    new_text = replace_block(text, TABLE_START, TABLE_END, table)
    new_text = replace_block(new_text, META_START, META_END, meta)
    serialized = json.dumps(payload(rows), indent=2, sort_keys=True) + "\n"
    if mode == "--write":
        readme_path.write_text(new_text, encoding="utf-8", newline="\n")
        RESULTS_PATH.write_text(serialized, encoding="utf-8", newline="\n")
        print("wrote README generated blocks and data/external/readme_results.json")
        return
    if mode != "--check":
        raise SystemExit("usage: generate_readme_table.py --write|--check")
    problems = []
    if text != new_text:
        problems.append("README generated blocks differ from artifact-derived table/meta")
    if not RESULTS_PATH.exists() or RESULTS_PATH.read_text(encoding="utf-8") != serialized:
        problems.append("data/external/readme_results.json differs from recomputed payload")
    for p in problems:
        print("MISMATCH", p)
    if problems:
        sys.exit(1)
    print("README generated table/meta match artifacts.")


if __name__ == "__main__":
    main()
