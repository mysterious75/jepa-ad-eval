"""Generate README result tables and audit blocks from committed aggregate artifacts.

Usage:
    python scripts/generate_readme_table.py --write
    python scripts/generate_readme_table.py --check

The public repo carries only aggregate JSONs. Raw datasets, per-window scores,
weights and models-under-data are intentionally not committed.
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
WINNER_START = "<!-- BEGIN GENERATED WINNER TABLE -->"
WINNER_END = "<!-- END GENERATED WINNER TABLE -->"
KEY_STATS_START = "<!-- BEGIN GENERATED KEY STATS -->"
KEY_STATS_END = "<!-- END GENERATED KEY STATS -->"
COST_START = "<!-- BEGIN GENERATED COST NOTES -->"
COST_END = "<!-- END GENERATED COST NOTES -->"
META_START = "<!-- BEGIN GENERATED META SUMMARY -->"
META_END = "<!-- END GENERATED META SUMMARY -->"

GAUNTLET_ROWS = [
    ("bearings_xjtu_gauntlet.json", "bearings_xjtu", "XJTU-SY"),
    ("bearings_xjtu10_gauntlet.json", "bearings_xjtu10", "XJTU-SY-10"),
    ("bearings_pronostia_gauntlet.json", "bearings_pronostia", "PRONOSTIA-7"),
    ("bearings_pronostia_full_gauntlet.json", "bearings_pronostia_full", "PRONOSTIA-full"),
    ("battery_aux_gauntlet.json", "battery_aux", "Battery"),
    ("milling_aux_gauntlet.json", "milling_aux", "Milling"),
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


def mean_std(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def legacy_rows() -> list[dict]:
    infofair = load_json("data/processed_fd002/audit2/infofair_pooled.json")
    review_cmapss = load_json("data/external/review_recompute.json")["cmapss_baselines"]
    folds = load_json("data/external/cmapss_fold_aucs.json")["fold_test_auc"]
    rows = []
    for ds in ("fd002", "fd004"):
        methods = infofair[ds]["methods"]
        winner = max(methods, key=lambda k: methods[k]["auroc"])
        hm = review_cmapss[ds]["healthy_mean_last_row"]
        cheap_options = {
            "healthy_mean_last_row": ("healthy-mean last-row (POST-HOC / UNVERIFIED)", float(hm["pooled"])),
            "rndenc__plain": ("random encoder (plain)", float(methods["rndenc__plain"]["auroc"])),
            "raw_fut__plain": ("raw-future mean (plain)", float(methods["raw_fut__plain"]["auroc"])),
        }
        best_cheap = max(cheap_options, key=lambda k: cheap_options[k][1])
        best_cheap_label, best_cheap_auroc = cheap_options[best_cheap]
        margin_point = float(methods[winner]["auroc"] - best_cheap_auroc)
        if best_cheap == "healthy_mean_last_row":
            margin = float(hm["bootstrap"]["mean_diff"])
            margin_ci = [float(hm["bootstrap"]["ci95"][0]), float(hm["bootstrap"]["ci95"][1])]
            margin_stat = "mean of paired bootstrap differences"
        else:
            margin = margin_point
            margin_ci = None
            margin_stat = "point difference"
        method_key = winner.split("__", 1)[-1]
        vals = folds[ds].get(method_key)
        if not vals:
            raise SystemExit(f"missing fold AUROCs for {ds} {method_key}")
        mu, sd = mean_std(vals)
        rows.append({
            "dataset": f"C-MAPSS {ds.upper()}",
            "artifact": "data/processed_fd002/audit2/infofair_pooled.json + review_recompute.json + cmapss_fold_aucs.json",
            "winner": winner,
            "winner_label": label(winner),
            "winner_auroc": float(methods[winner]["auroc"]),
            "uncertainty": {"type": "fold_mean_std", "mean": mu, "std": sd, "n_folds": len(vals)},
            "best_cheap": best_cheap,
            "best_cheap_label": best_cheap_label,
            "best_cheap_auroc": best_cheap_auroc,
            "margin": margin,
            "margin_point_diff": margin_point,
            "margin_ci": margin_ci,
            "margin_stat": margin_stat,
        })

    nc = load_json("data/audit2/ncmapss_ds02_006.json")["summary"]
    nvals = {k: v for k, v in nc.items() if isinstance(v, dict) and v.get("auroc") is not None}
    nw = max(nvals, key=lambda k: nvals[k]["auroc"])
    ncheap = max([k for k in ("raw", "rnd", "mr") if k in nvals], key=lambda k: nvals[k]["auroc"])
    rows.append({
        "dataset": "N-CMAPSS DS02-006",
        "artifact": "data/audit2/ncmapss_ds02_006.json",
        "winner": nw,
        "winner_label": label(nw),
        "winner_auroc": float(nvals[nw]["auroc"]),
        "uncertainty": {"type": "none", "note": "no absolute test CI stored"},
        "best_cheap": ncheap,
        "best_cheap_label": label(ncheap),
        "best_cheap_auroc": float(nvals[ncheap]["auroc"]),
        "margin": float(nvals[nw]["auroc"] - nvals[ncheap]["auroc"]),
    })

    cis = load_json("data/external/readme_uncertainty.json")["external_bootstrap_ci"]
    for filename, key, dataset in GAUNTLET_ROWS:
        d = load_json(f"data/external/{filename}")
        allowed = ("x", "res", "zs", "pca", "rnd", "mr", "selfN", "if", "ae", "ae0", "cx", "cr")
        cand = {k: v for k, v in d.items()
                if k in allowed and isinstance(v, dict) and v.get("auroc") is not None}
        winner = max(cand, key=lambda k: cand[k]["auroc"])
        cheap_keys = [k for k in ("x", "zs", "pca", "rnd", "mr", "selfN") if k in cand]
        best_cheap = max(cheap_keys, key=lambda k: cand[k]["auroc"])
        ci_entry = cis[key]
        if ci_entry["winner"] != winner or abs(ci_entry["auroc"] - cand[winner]["auroc"]) > 1e-9:
            raise SystemExit(f"uncertainty artifact does not match winner for {key}")
        rows.append({
            "dataset": dataset,
            "artifact": f"data/external/{filename}",
            "winner": winner,
            "winner_label": label(winner),
            "winner_auroc": float(cand[winner]["auroc"]),
            "uncertainty": {"type": "bootstrap_ci", "ci": ci_entry["ci"]},
            "best_cheap": best_cheap,
            "best_cheap_label": label(best_cheap),
            "best_cheap_auroc": float(cand[best_cheap]["auroc"]),
            "margin": float(cand[winner]["auroc"] - cand[best_cheap]["auroc"]),
        })

    smd = load_json("data/processed/audit2/smd.json")
    pooled = smd["pooled"]
    sw = max(pooled, key=lambda k: pooled[k])
    scheap = max([k for k in ("raw", "edmd") if k in pooled], key=lambda k: pooled[k])
    per_key = {"raw": "auroc_raw", "residual": "auroc_res", "edmd": "auroc_edmd"}[sw]
    vals = [m[per_key] for m in smd["per_machine"].values() if per_key in m]
    mu, sd = mean_std(vals)
    rows.append({
        "dataset": "SMD",
        "artifact": "data/processed/audit2/smd.json",
        "winner": sw,
        "winner_label": label(sw),
        "winner_auroc": float(pooled[sw]),
        "uncertainty": {"type": "machine_mean_std", "mean": mu, "std": sd, "n": len(vals)},
        "best_cheap": scheap,
        "best_cheap_label": label(scheap),
        "best_cheap_auroc": float(pooled[scheap]),
        "margin": float(pooled[sw] - pooled[scheap]),
    })
    return rows


def comparison_rows() -> list[dict]:
    infofair = load_json("data/processed_fd002/audit2/infofair_pooled.json")
    phys = {
        "fd002": load_json("data/processed_fd002/physics/physics_pooled.json"),
        "fd004": load_json("data/processed_fd004/physics/physics_pooled.json"),
    }
    review = load_json("data/external/review_recompute.json")
    fair = {
        "fd002": load_json("data/processed_fd002/fair_summary.json"),
        "fd004": load_json("data/processed_fd004/fair_summary_fd004.json"),
    }
    refs = {
        "fd002": load_json("data/processed_fd002/night3/night3_references.json"),
        "fd004": load_json("data/processed_fd004/night3/night3_references.json"),
    }
    rows = []
    for ds in ("fd002", "fd004"):
        rows.append({
            "dataset": f"C-MAPSS {ds.upper()}",
            "label_rule": "strict clear mask (anomaly RUL<60; healthy RUL>125; ambiguous excluded)",
            "jepa": float(infofair[ds]["methods"]["jepa__plain"]["auroc"]),
            "physics_residual": float(phys[ds]["methods"]["1b_regmean"]["auroc"]),
            "random_encoder": float(infofair[ds]["methods"]["rndenc__plain"]["auroc"]),
            "healthy_mean_or_selfn": float(review["cmapss_baselines"][ds]["healthy_mean_last_row"]["pooled"]),
            "isolation_forest": float(refs[ds]["iforest"]["test_auroc_mean"]),
            "lstm_ae": float(fair[ds]["lstm_ae"]["strict_auroc"]["mean"]),
            "sources": {
                "jepa": "data/processed_fd002/audit2/infofair_pooled.json",
                "physics_residual": f"data/processed_{ds}/physics/physics_pooled.json",
                "random_encoder": "data/processed_fd002/audit2/infofair_pooled.json",
                "healthy_mean_or_selfn": "data/external/review_recompute.json",
                "isolation_forest": f"data/processed_{ds}/night3/night3_references.json",
                "lstm_ae": f"data/processed_{'fd002' if ds == 'fd002' else 'fd004'}/{'fair_summary.json' if ds == 'fd002' else 'fair_summary_fd004.json'}",
            },
        })

    nc = load_json("data/audit2/ncmapss_ds02_006.json")["summary"]
    rows.append({
        "dataset": "N-CMAPSS DS02-006",
        "label_rule": "per-fold RUL<min(60,0.25*max train RUL); train-only thresholds",
        "jepa": None,
        "physics_residual": float(nc["res"]["auroc"]),
        "random_encoder": float(nc["rnd"]["auroc"]),
        "healthy_mean_or_selfn": None,
        "isolation_forest": None,
        "lstm_ae": None,
        "sources": {"raw": "data/audit2/ncmapss_ds02_006.json"},
    })

    for filename, key, dataset in GAUNTLET_ROWS:
        d = load_json(f"data/external/{filename}")
        jpath = f"data/external/{key}_jepa.json"
        jepa = load_json(jpath)["auroc"] if (ROOT / jpath).exists() else None
        rows.append({
            "dataset": dataset,
            "label_rule": "life-fraction proxy f>0.5 (not physical fault onset)",
            "jepa": float(jepa) if jepa is not None else None,
            "physics_residual": float(d["res"]["auroc"]),
            "random_encoder": float(d["rnd"]["auroc"]),
            "healthy_mean_or_selfn": float(d["selfN"]["auroc"]),
            "isolation_forest": float(d["if"]["auroc"]),
            "lstm_ae": float(d["ae"]["auroc"]),
            "sources": {"gauntlet": f"data/external/{filename}", "jepa": jpath if jepa is not None else None},
        })

    smd = load_json("data/processed/audit2/smd.json")
    p = smd["pooled"]
    rows.append({
        "dataset": "SMD (raw/EDMD detail)",
        "label_rule": "provided test_label; 100-cycle windows, stride 50",
        "jepa": None,
        "physics_residual": float(p["residual"]),
        "random_encoder": None,
        "healthy_mean_or_selfn": None,
        "isolation_forest": None,
        "lstm_ae": None,
        "sources": {"smd": "data/processed/audit2/smd.json", "raw": float(p["raw"]), "edmd": float(p["edmd"])},
    })
    return rows


def fmt_cell(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_comparison(rows: list[dict]) -> str:
    lines = [
        "| Dataset | JEPA | Operating-condition (per-regime) residual | Random encoder | Healthy-mean / selfN | Isolation Forest | LSTM-AE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        vals = [r[k] for k in ("jepa", "physics_residual", "random_encoder",
                               "healthy_mean_or_selfn", "isolation_forest", "lstm_ae")]
        historical_healthy = r["dataset"].startswith("C-MAPSS ")
        numeric = [v for i, v in enumerate(vals)
                   if v is not None and not (historical_healthy and i == 3)]
        best = max(numeric) if numeric else None
        cells = []
        for i, v in enumerate(vals):
            if v is None:
                cells.append("n/a")
            elif historical_healthy and i == 3:
                cells.append(f"{v:.4f}†")
            elif best is not None and abs(v - best) <= 1e-12:
                cells.append(f"**{v:.4f}**")
            else:
                cells.append(f"{v:.4f}")
        lines.append("| " + r["dataset"] + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fmt_uncertainty(r: dict) -> str:
    u = r["uncertainty"]
    if u["type"] == "fold_mean_std":
        return f"{r['winner_auroc']:.4f} [fold mean {u['mean']:.4f}+/-{u['std']:.4f}, n={u['n_folds']}]"
    if u["type"] == "bootstrap_ci" and u.get("ci"):
        return f"{r['winner_auroc']:.4f} [95% CI {u['ci'][0]:.4f} to {u['ci'][1]:.4f}]"
    if u["type"] == "machine_mean_std":
        return f"{r['winner_auroc']:.4f} [machine mean {u['mean']:.4f}+/-{u['std']:.4f}, n={u['n']}]"
    return f"{r['winner_auroc']:.4f} [no absolute test CI stored]"


def format_winner_table(rows: list[dict]) -> str:
    lines = [
        "| Dataset | Winner (deployable; descriptive, picked on test AUROC) | AUROC [uncertainty] | Best cheap baseline (AUROC) | Winner - cheap baseline [CI where stored] |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        margin = f"{r['margin']:+.4f}"
        if r.get("margin_ci"):
            margin += f" [CI {r['margin_ci'][0]:+.4f} to {r['margin_ci'][1]:+.4f}]"
        lines.append(
            f"| {r['dataset']} | {r['winner_label']} | {fmt_uncertainty(r)} | "
            f"{r['best_cheap_label']} ({r['best_cheap_auroc']:.4f}) | {margin} |"
        )
    return "\n".join(lines)


def key_stats() -> dict:
    infofair = load_json("data/processed_fd002/audit2/infofair_pooled.json")
    phys2 = load_json("data/processed_fd002/physics/physics_pooled.json")
    phys4 = load_json("data/processed_fd004/physics/physics_pooled.json")
    review = load_json("data/external/review_recompute.json")
    nc = load_json("data/audit2/ncmapss_ds02_006.json")["summary"]
    fair2 = load_json("data/processed_fd002/fair_summary.json")
    fair4 = load_json("data/processed_fd004/fair_summary_fd004.json")
    v8 = load_json("data/external/v8_jepa_vs_rnd.json")
    return {
        "ncmapss_paired": {
            "res_minus_raw": nc["res_minus_raw"],
            "res_minus_rnd": nc["res_minus_rnd"],
        },
        "if_in_cheap": {
            "pronostia_full_if": load_json("data/external/bearings_pronostia_full_gauntlet.json")["if"]["auroc"],
            "pronostia_full_pca": load_json("data/external/bearings_pronostia_full_gauntlet.json")["pca"]["auroc"],
        },
        "cmapss_residual_vs_jepa": {
            "fd002": {
                "point_diff": float(phys2["methods"]["1b_regmean"]["auroc"] - infofair["fd002"]["methods"]["jepa__plain"]["auroc"]),
                "bootstrap_mean_diff": phys2["methods"]["1b_regmean"]["vs_jepa"]["mean_diff"],
                "ci95": phys2["methods"]["1b_regmean"]["vs_jepa"]["ci95"],
                "frac_positive": phys2["methods"]["1b_regmean"]["vs_jepa"]["frac_positive"],
                "n_valid": phys2["methods"]["1b_regmean"]["vs_jepa"]["n_valid"],
            },
            "fd004": {
                "point_diff": float(phys4["methods"]["1b_regmean"]["auroc"] - infofair["fd004"]["methods"]["jepa__plain"]["auroc"]),
                "bootstrap_mean_diff": phys4["methods"]["1b_regmean"]["vs_jepa"]["mean_diff"],
                "ci95": phys4["methods"]["1b_regmean"]["vs_jepa"]["ci95"],
                "frac_positive": phys4["methods"]["1b_regmean"]["vs_jepa"]["frac_positive"],
                "n_valid": phys4["methods"]["1b_regmean"]["vs_jepa"]["n_valid"],
            },
        },
        "cmapss_residual_vs_healthy_mean": {
            "fd002": review["cmapss_baselines"]["fd002"]["healthy_mean_last_row"]["bootstrap"],
            "fd004": review["cmapss_baselines"]["fd004"]["healthy_mean_last_row"]["bootstrap"],
        },
        "jepa_vs_random_external": v8,
        "fair_5seed": {
            "fd002": {
                "jepa_best_mode_strict": fair2["jepa"]["best_mode_strict_auroc"],
                "jepa_target_surprise_strict": fair2["jepa"]["modes"]["target_surprise_ema"]["strict_auroc"],
                "jepa_target_knn5_strict": fair2["jepa"]["modes"]["target_knn5"]["strict_auroc"],
                "lstm_ae_strict": fair2["lstm_ae"]["strict_auroc"],
                "paired_p_best_vs_lstm": fair2["paired_t_tests"]["best_mode_vs_lstm_strict"]["p"],
            },
            "fd004": {
                "jepa_target_knn5_strict": fair4["jepa"]["modes"]["target_knn5"]["strict_auroc"],
                "jepa_target_surprise_strict": fair4["jepa"]["modes"]["target_surprise_ema"]["strict_auroc"],
                "lstm_ae_strict": fair4["lstm_ae"]["strict_auroc"],
                "paired_p_target_knn5_vs_lstm": fair4["paired_t_tests"]["target_knn5_vs_lstm_strict"]["p"],
                "training_minutes_aggregate_stored": False,
            },
        },
    }


def format_key_stats(ks: dict) -> str:
    def ci_line(label_text, d):
        return (f"- {label_text}: {d['point']:.4f} (95% CI {d['lo']:.4f} to {d['hi']:.4f})." if "point" in d
                else f"- {label_text}: {d['mean_diff']:.4f} (95% CI {d['ci95'][0]:.4f} to {d['ci95'][1]:.4f}).")
    lines = [
        ci_line("N-CMAPSS residual minus raw", {"mean_diff": ks["ncmapss_paired"]["res_minus_raw"]["point"],
                                               "ci95": [ks["ncmapss_paired"]["res_minus_raw"]["lo"],
                                                        ks["ncmapss_paired"]["res_minus_raw"]["hi"]]}),
        ci_line("N-CMAPSS residual minus random encoder", {"mean_diff": ks["ncmapss_paired"]["res_minus_rnd"]["point"],
                                                            "ci95": [ks["ncmapss_paired"]["res_minus_rnd"]["lo"],
                                                                     ks["ncmapss_paired"]["res_minus_rnd"]["hi"]]}),
        f"- C-MAPSS FD002 operating-condition (per-regime) residual minus JEPA: point {ks['cmapss_residual_vs_jepa']['fd002']['point_diff']:+.4f}; "
        f"mean of paired bootstrap differences {ks['cmapss_residual_vs_jepa']['fd002']['bootstrap_mean_diff']:+.4f} "
        f"(95% CI {ks['cmapss_residual_vs_jepa']['fd002']['ci95'][0]:+.4f} to {ks['cmapss_residual_vs_jepa']['fd002']['ci95'][1]:+.4f}).",
        f"- C-MAPSS FD004 operating-condition (per-regime) residual minus JEPA: point {ks['cmapss_residual_vs_jepa']['fd004']['point_diff']:+.4f}; "
        f"mean of paired bootstrap differences {ks['cmapss_residual_vs_jepa']['fd004']['bootstrap_mean_diff']:+.4f} "
        f"(95% CI {ks['cmapss_residual_vs_jepa']['fd004']['ci95'][0]:+.4f} to {ks['cmapss_residual_vs_jepa']['fd004']['ci95'][1]:+.4f}).",
        ci_line("C-MAPSS FD002 residual minus healthy-mean last-row (POST-HOC / UNVERIFIED; historical paired bootstrap mean)",
                ks["cmapss_residual_vs_healthy_mean"]["fd002"]),
        ci_line("C-MAPSS FD004 residual minus healthy-mean last-row (POST-HOC / UNVERIFIED; historical paired bootstrap mean)",
                ks["cmapss_residual_vs_healthy_mean"]["fd004"]),
        "- External JEPA minus random encoder: XJTU-SY "
        f"{ks['jepa_vs_random_external']['bearings_xjtu']['jepa_minus_rnd']:.4f} "
        f"[{ks['jepa_vs_random_external']['bearings_xjtu']['ci'][0]:.4f}, {ks['jepa_vs_random_external']['bearings_xjtu']['ci'][1]:.4f}]; "
        "battery "
        f"{ks['jepa_vs_random_external']['battery_aux']['jepa_minus_rnd']:.4f} "
        f"[{ks['jepa_vs_random_external']['battery_aux']['ci'][0]:.4f}, {ks['jepa_vs_random_external']['battery_aux']['ci'][1]:.4f}]; "
        "PRONOSTIA-7 "
        f"{ks['jepa_vs_random_external']['bearings_pronostia']['jepa_minus_rnd']:.4f} "
        f"[{ks['jepa_vs_random_external']['bearings_pronostia']['ci'][0]:.4f}, {ks['jepa_vs_random_external']['bearings_pronostia']['ci'][1]:.4f}]; "
        "milling "
        f"{ks['jepa_vs_random_external']['milling_aux']['jepa_minus_rnd']:.4f} "
        f"[{ks['jepa_vs_random_external']['milling_aux']['ci'][0]:.4f}, {ks['jepa_vs_random_external']['milling_aux']['ci'][1]:.4f}].",
        "- C-MAPSS 5-seed JEPA strict AUROC (best validation-selected mode): FD002 "
        f"{ks['fair_5seed']['fd002']['jepa_best_mode_strict']['mean']:.4f} "
        f"+/- {ks['fair_5seed']['fd002']['jepa_best_mode_strict']['std']:.4f}; FD004 target-kNN5 "
        f"{ks['fair_5seed']['fd004']['jepa_target_knn5_strict']['mean']:.4f} "
        f"+/- {ks['fair_5seed']['fd004']['jepa_target_knn5_strict']['std']:.4f}. "
        "LSTM-AE: FD002 "
        f"{ks['fair_5seed']['fd002']['lstm_ae_strict']['mean']:.4f} "
        f"+/- {ks['fair_5seed']['fd002']['lstm_ae_strict']['std']:.4f}; FD004 "
        f"{ks['fair_5seed']['fd004']['lstm_ae_strict']['mean']:.4f} "
        f"+/- {ks['fair_5seed']['fd004']['lstm_ae_strict']['std']:.4f}. "
        f"Paired t-test p: FD002 {ks['fair_5seed']['fd002']['paired_p_best_vs_lstm']:.4f}; "
        f"FD004 {ks['fair_5seed']['fd004']['paired_p_target_knn5_vs_lstm']:.4f}.",
        "- The table is AUROC only. AUPRC/raw F1/false-alarm/delay details exist for C-MAPSS in `data/processed_fd002/audit2/metrics_extended.json`; external gauntlets store AUROC and pairwise CIs only.",
        f"- IF-in-cheap sensitivity: PRONOSTIA-full isolation forest = {ks['if_in_cheap']['pronostia_full_if']:.4f} vs PCA = {ks['if_in_cheap']['pronostia_full_pca']:.4f}; if IF is counted as a cheap baseline, the PRONOSTIA-full winner is itself cheap and the winner-minus-cheap margin becomes zero.",
    ]
    return "\n".join(lines)


def cost_notes() -> dict:
    runtime = load_json("data/external/readme_runtime.json")
    fair2 = load_json("data/processed_fd002/fair_summary.json")
    bench = load_json("data/processed_fd002/physics/residual_detector_bench.json")
    st7 = load_json("data/processed_fd002/replication/st7_detector_bench.json")
    demo = load_json("data/exports/distance_detector_demo.json")
    return {
        "parameter_counts": runtime["parameter_counts"],
        "training": {
            "fd002_jepa_minutes_per_seed": fair2["jepa"]["minutes_per_seed"],
            "fd002_lstm_ae_minutes_per_seed": fair2["lstm_ae"]["minutes_per_seed"],
            "fd004_aggregate_stored": False,
        },
        "inference": {
            "residual_bench": {k: bench[k] for k in ("runs", "windows", "latency_ms_mean", "latency_ms_std", "latency_ms_min", "latency_ms_max", "peak_mb")},
            "st7_bench_ms_per_1k": st7["latency_ms_per_1k"],
            "distance_demo": {k: demo[k] for k in ("auroc_test", "latency_ms_per_1k_windows", "memory_bank_kb")},
            "jepa_inference_latency_artifact": False,
        },
    }


def format_cost(cost: dict) -> str:
    pc = cost["parameter_counts"]
    tr = cost["training"]["fd002_jepa_minutes_per_seed"]
    tl = cost["training"]["fd002_lstm_ae_minutes_per_seed"]
    b = cost["inference"]["residual_bench"]
    d = cost["inference"]["distance_demo"]
    return "\n".join([
        f"- **JEPA parameters:** FD001 {pc['jepa_fd001']['total']:,} total ({pc['jepa_fd001']['trainable']:,} trainable, {pc['jepa_fd001']['in_features']} features); FD002/FD004 config {pc['jepa_fd002']['total']:,} total ({pc['jepa_fd002']['trainable']:,} trainable, {pc['jepa_fd002']['in_features']} features). Computed from committed `src/models/jepa_1d.py` + configs; no inference-latency artifact exists for JEPA.",
        f"- **LSTM-AE parameters:** fair decoder {pc['lstm_ae_fair']['total']:,} ({pc['lstm_ae_fair']['in_features']} features); gauntlet lightweight LSTM-AE {pc['lstm_ae_gauntlet']['in_features_14']:,}/{pc['lstm_ae_gauntlet']['in_features_18']:,}/{pc['lstm_ae_gauntlet']['in_features_20']:,} for 14/18/20 features. The operating-condition (per-regime) residual has no learned weights (train reference statistics/bank only).",
        f"- **Training time (FD002, 5 seeds, 100 epochs):** JEPA {tr['mean']:.2f} +/- {tr['std']:.2f} min/seed vs LSTM-AE {tl['mean']:.2f} +/- {tl['std']:.2f} min/seed. FD004 training-time aggregate is not stored in `fair_summary_fd004.json`; do not infer it from wall-clock runs.",
        f"- **Residual detector benchmark:** `residual_detector_bench.json` reports {b['runs']} runs over {b['windows']} windows, latency {b['latency_ms_mean']:.2f} +/- {b['latency_ms_std']:.2f} ms, peak {b['peak_mb']:.2f} MB. `distance_detector_demo.json` reports {d['latency_ms_per_1k_windows']:.2f} ms/1k windows and {d['memory_bank_kb']:.1f} KB bank memory, but it is a raw-window distance detector, not the context-conditioned residual and not JEPA. These number locations are CPU-only and not a production latency claim.",
        "- **Caveat:** no same-machine JEPA vs residual inference-latency benchmark is stored; parameter counts do not measure throughput or memory.",
    ])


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


def payload(rows, comp, ks, cost, meta) -> dict:
    return {
        "generated_by": "scripts/generate_readme_table.py",
        "schema_version": 3,
        "framing": "honest negative/methodological benchmark; no model-superiority claim; post-hoc simple baselines labeled exploratory",
        "selection_notes": {
            "pre_specified_scope": "core evaluation protocol and per-method settings (bank, k, N, epoch, score mode, threshold) are pre-specified or validation-selected; see docs/PROTOCOL.md",
            "post_hoc_baselines": "healthy-mean last-row and future-window-mean simple baselines were added after the results were seen (post-hoc / exploratory), not pre-specified",
            "healthy_mean_reproducibility": "historical healthy-mean last-row AUROCs and intervals are unverified: original scoring implementation and per-window outputs were not located",
            "reported_winner_selection": "reported winner and best-cheap rows are descriptive and picked/compared on test AUROC; they are not validation-selected model choices",
            "c_mapss_headline_label": "strict clear mask: anomaly RUL<60, healthy RUL>125, ambiguous 60-125 excluded",
            "c_mapss_relaxed_sensitivity": "RUL<40 anomaly / RUL>80 healthy retained in fair_summary*.json; not used for README headline table",
            "external_label": "gauntlet default uses life-fraction proxy f>0.5, not physical fault onset; --label-mode stored enables stored labels where present",
            "oracle_self": "excluded from winners and cheap baselines",
            "cheap_baselines": {
                "c_mapss": "healthy-mean last-row (post-hoc / exploratory), plain raw-future mean, or random encoder (plain)",
                "ncmapss": "raw, random encoder, or MiniRocket",
                "external_gauntlets": "raw, z-score, PCA, random encoder, MiniRocket, or deployable selfN (IF-in-cheap sensitivity note: including IF makes PRONOSTIA-full winner cheap)",
                "smd": "raw or EDMD",
            },
            "residual_vs_jepa_statistic": "point difference = difference of pooled AUROCs; mean of paired bootstrap differences is reported separately with its CI",
            "c_mapss_margin_statistic": "C-MAPSS winner margin is the mean of paired bootstrap differences with its CI; external margins are point differences",
            "random_encoder_variant": "C-MAPSS random encoder is rndenc__plain (FD004 0.8354), matching the paper; external is gauntlet rnd",
        },
        "rows": rows,
        "comparison_rows": comp,
        "key_stats": ks,
        "cost": cost,
        "meta_deployable": meta,
    }


def replace_block(text: str, start: str, end: str, body: str) -> str:
    if start not in text or end not in text:
        raise SystemExit(f"missing README markers: {start} / {end}")
    a = text.index(start) + len(start)
    b = text.index(end)
    return text[:a] + "\n" + body + "\n" + text[b:]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--check"
    rows = legacy_rows()
    comp = comparison_rows()
    ks = key_stats()
    cost = cost_notes()
    meta = {k: load_json("data/external/review_recompute.json")["meta_deployable"][k]
            for k in ("nonnested_excl_selfn_noncmapss", "nonnested_incl_selfn_noncmapss",
                      "nonnested_excl_selfn_all", "nonnested_incl_selfn_all")}
    readme_path = ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    text = replace_block(text, TABLE_START, TABLE_END, format_comparison(comp))
    text = replace_block(text, WINNER_START, WINNER_END, format_winner_table(rows))
    text = replace_block(text, KEY_STATS_START, KEY_STATS_END, format_key_stats(ks))
    text = replace_block(text, COST_START, COST_END, format_cost(cost))
    text = replace_block(text, META_START, META_END, format_meta(meta))
    serialized = json.dumps(payload(rows, comp, ks, cost, meta), indent=2, sort_keys=True) + "\n"
    if mode == "--write":
        readme_path.write_text(text, encoding="utf-8", newline="\n")
        RESULTS_PATH.write_text(serialized, encoding="utf-8", newline="\n")
        print("wrote README generated blocks and data/external/readme_results.json")
        return
    if mode != "--check":
        raise SystemExit("usage: generate_readme_table.py --write|--check")
    problems = []
    if (readme_path.read_text(encoding="utf-8")) != text:
        problems.append("README generated blocks differ from artifact-derived content")
    if not RESULTS_PATH.exists() or RESULTS_PATH.read_text(encoding="utf-8") != serialized:
        problems.append("data/external/readme_results.json differs from recomputed payload")
    for p in problems:
        print("MISMATCH", p)
    if problems:
        sys.exit(1)
    print("README generated table/blocks and readme_results.json match artifacts.")


if __name__ == "__main__":
    main()
