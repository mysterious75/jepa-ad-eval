# Keyed checks of selected paper headlines

Run `python scripts/check_headline_numbers.py` in the **private** working tree
with the stored JSON artifacts. The script checks the printed number at each
explicit key below. It does not claim to independently verify every sentence,
training run, source dataset, or all numbers in the manuscript.
In particular, the post-hoc healthy-mean figures match a stored aggregate, but
their original generator and per-window scores have not been independently
recovered; this keyed check is not a reproduction of that baseline.

| Paper result | Correct source key |
|---|---|
| FD002 / FD004 residual 0.9235 / 0.9636 | `data/processed_fd002/physics/physics_pooled.json` and `data/processed_fd004/physics/physics_pooled.json`: `methods.1b_regmean.auroc` |
| FD002 / FD004 **plain** random 0.7601 / 0.8354 | `data/processed_fd002/audit2/infofair_pooled.json`: `fd002.methods.rndenc__plain.auroc` and `fd004.methods.rndenc__plain.auroc` |
| Residual vs the same plain random arm: FD002 +0.165 [+0.121,+0.209]; FD004 +0.128 [+0.104,+0.154] | same file: `fd002/fd004.methods.rndenc__plain.vs_physics.mean_diff` and `ci95[0/1]` |
| Battery selfN 0.725 | `data/external/battery_aux_gauntlet.json`: `selfN.auroc` |
| Non-C-MAPSS deployable margin -0.047 [-0.086,-0.008] (excl. selfN); -0.077 [-0.133,-0.021] incl. selfN | `data/external/review_recompute.json`: `meta_deployable.nonnested_excl_selfn_noncmapss.pooled`, `ci[0]`, `ci[1]`; `meta_deployable.nonnested_incl_selfn_noncmapss.*` |
| All-dataset deployable margin 0.001 [-0.067,0.069] | same file: `meta_deployable.nonnested_excl_selfn_all` |
| Post-hoc baselines: fut_mean 0.8652/0.8585; healthy mean last-row 0.9266/0.9566; healthy zscore last-row 0.9160/0.9444; processed last-row 0.7164/0.7704 | same file: `cmapss_baselines.{fd002,fd004}.*.pooled` |
| FD002 SIGReg 0.6875 vs random 0.7602; bootstrap -0.0725 | `data/external/v9_sigreg_fd002_folds.json`: `auroc_sigreg`, `auroc_rnd`, `vs_rnd.mean_diff` (corrected 2026-12-31 after restoring the validation-selected epoch state) |

**Different run, different numbers:** `replication_pooled.json` has FD002 /
FD004 random AUROCs about 0.7602 / 0.8352. The paper's 0.7601 / 0.8354 are
the information-matched *plain* values, not those replication values. An
earlier residual-bootstrap CI used the replication random control. The paper
now cites the distinct, paired CI stored under `infofair_pooled` for the
same plain random arm shown in its C-MAPSS table.

`NUMBER_TRACE.csv` only lists occurrences and whether a similar number
appears somewhere in a JSON file. Candidate rows deliberately have blank
artifact/key cells: a coincidental value cannot establish provenance.
