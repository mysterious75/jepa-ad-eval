"""Check selected paper headline values against explicitly named artifact keys.

This checks the values below, not every decimal in the paper. It must never
infer a source from a matching number in an unrelated artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("FD002 residual AUROC", "data/processed_fd002/physics/physics_pooled.json", ("methods", "1b_regmean", "auroc"), "0.9235"),
    ("FD004 residual AUROC", "data/processed_fd004/physics/physics_pooled.json", ("methods", "1b_regmean", "auroc"), "0.9636"),
    ("FD002 plain random AUROC", "data/processed_fd002/audit2/infofair_pooled.json", ("fd002", "methods", "rndenc__plain", "auroc"), "0.7601"),
    ("FD004 plain random AUROC", "data/processed_fd002/audit2/infofair_pooled.json", ("fd004", "methods", "rndenc__plain", "auroc"), "0.8354"),
    ("FD002 plain random paired margin", "data/processed_fd002/audit2/infofair_pooled.json", ("fd002", "methods", "rndenc__plain", "vs_physics", "mean_diff"), "0.165"),
    ("FD002 plain random paired CI low", "data/processed_fd002/audit2/infofair_pooled.json", ("fd002", "methods", "rndenc__plain", "vs_physics", "ci95", 0), "0.121"),
    ("FD002 plain random paired CI high", "data/processed_fd002/audit2/infofair_pooled.json", ("fd002", "methods", "rndenc__plain", "vs_physics", "ci95", 1), "0.209"),
    ("FD004 plain random paired margin", "data/processed_fd002/audit2/infofair_pooled.json", ("fd004", "methods", "rndenc__plain", "vs_physics", "mean_diff"), "0.128"),
    ("FD004 plain random paired CI low", "data/processed_fd002/audit2/infofair_pooled.json", ("fd004", "methods", "rndenc__plain", "vs_physics", "ci95", 0), "0.104"),
    ("FD004 plain random paired CI high", "data/processed_fd002/audit2/infofair_pooled.json", ("fd004", "methods", "rndenc__plain", "vs_physics", "ci95", 1), "0.154"),
    ("Battery selfN AUROC", "data/external/battery_aux_gauntlet.json", ("selfN", "auroc"), "0.725"),
    ("Non-C-MAPSS deployable margin", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_noncmapss", "pooled"), "-0.047"),
    ("Non-C-MAPSS deployable CI low", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_noncmapss", "ci", 0), "-0.086"),
    ("Non-C-MAPSS deployable CI high", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_noncmapss", "ci", 1), "-0.008"),
    ("Non-C-MAPSS deployable+selfN margin", "data/external/review_recompute.json", ("meta_deployable", "nonnested_incl_selfn_noncmapss", "pooled"), "-0.077"),
    ("Non-C-MAPSS deployable+selfN CI low", "data/external/review_recompute.json", ("meta_deployable", "nonnested_incl_selfn_noncmapss", "ci", 0), "-0.133"),
    ("Non-C-MAPSS deployable+selfN CI high", "data/external/review_recompute.json", ("meta_deployable", "nonnested_incl_selfn_noncmapss", "ci", 1), "-0.021"),
    ("All-dataset deployable margin", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_all", "pooled"), "0.001"),
    ("All-dataset deployable CI low", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_all", "ci", 0), "-0.067"),
    ("All-dataset deployable CI high", "data/external/review_recompute.json", ("meta_deployable", "nonnested_excl_selfn_all", "ci", 1), "0.069"),
    ("FD002 future-window-mean baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "fut_mean_processed", "pooled"), "0.8652"),
    ("FD004 future-window-mean baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "fut_mean_processed", "pooled"), "0.8585"),
    ("FD002 future-window-mean residual margin", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "fut_mean_processed", "diff_residual_minus"), "0.0583"),
    ("FD004 future-window-mean residual margin", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "fut_mean_processed", "diff_residual_minus"), "0.1051"),
    ("FD002 healthy-mean last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "healthy_mean_last_row", "pooled"), "0.9266"),
    ("FD004 healthy-mean last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "healthy_mean_last_row", "pooled"), "0.9566"),
    ("FD002 healthy-mean last-row residual margin", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "healthy_mean_last_row", "diff_residual_minus"), "-0.0031"),
    ("FD004 healthy-mean last-row residual margin", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "healthy_mean_last_row", "diff_residual_minus"), "0.0071"),
    ("FD002 processed last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "fut_last_processed", "pooled"), "0.7164"),
    ("FD004 processed last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "fut_last_processed", "pooled"), "0.7704"),
    ("FD002 healthy-zscore last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd002", "healthy_zscore_last_row", "pooled"), "0.9160"),
    ("FD004 healthy-zscore last-row baseline", "data/external/review_recompute.json", ("cmapss_baselines", "fd004", "healthy_zscore_last_row", "pooled"), "0.9444"),
    ("FD002 SIGReg AUROC", "data/external/v9_sigreg_fd002_folds.json", ("auroc_sigreg",), "0.5219"),
    ("FD002 SIGReg random AUROC", "data/external/v9_sigreg_fd002_folds.json", ("auroc_rnd",), "0.7602"),
    ("FD002 SIGReg bootstrap margin", "data/external/v9_sigreg_fd002_folds.json", ("vs_rnd", "mean_diff"), "-0.2376"),
)


def run_checks(root: Path = ROOT) -> list[tuple[str, str, str, str, str]]:
    paper_path = root / "paper_icphm" / "main.tex"
    if not paper_path.exists():
        print(
            "WARNING: paper_icphm/main.tex is absent (manuscript kept private); "
            "skipping headline-number checks that require the paper.",
            file=sys.stderr,
        )
        return []
    paper = paper_path.read_text(encoding="utf-8")
    rows = []
    for label, path, keys, printed in CASES:
        obj = json.loads((root / path).read_text(encoding="utf-8"))
        for key in keys:
            obj = obj[key]
        observed = float(obj)
        places = len(printed.split(".")[-1])
        actual = f"{observed:.{places}f}"
        if actual != printed or printed not in paper:
            raise AssertionError(f"{label}: paper {printed}, {path}:{keys} = {actual}")
        rows.append((label, printed, path, ".".join(map(str, keys)), "verified-keyed"))
    return rows


if __name__ == "__main__":
    verified = run_checks()
    if verified:
        print(f"{len(verified)} explicit headline-key checks passed; remaining paper numbers NOT checked by this script")
    else:
        print("0 explicit headline checks run (paper_icphm/main.tex absent); skipped cleanly")
