# Proof-map pointers (not an exhaustive independent verification)

Verification (run from the repository root, all must pass):
```
python -m pytest tests -q
python scripts\audit_numbers.py  # exit 0 (recomputes AUROCs from stored scores)
python scripts\verify_all.py     # docs/artifact consistency
python scripts\check_headline_numbers.py # explicit keyed checks for selected headlines
```
The AUROC audit recomputes selected stored AUROCs from saved scores. The
decimal-token scanner in `release_number_trace.py` checks numerical occurrence
only: a matching value under a different artifact key is NOT evidence for a
claim. `NUMBER_TRACE.csv` marks those matches **candidate**, not verified.
The explicit checks in `check_headline_numbers.py` cover only the claims named
there; remaining statements require manual comparison with their correct keys.

| paper number | artifact |
|---|---|
| C-MAPSS residual 0.9235 / 0.9636 | data/processed_fd00{2,4}/physics/physics_pooled.json -> methods.1b_regmean.auroc |
| C-MAPSS random **plain** 0.7601 / 0.8354 | data/processed_fd002/audit2/infofair_pooled.json -> fd002/fd004.methods.rndenc__plain.auroc (replication_pooled.json gives 0.7602 / 0.8352: different evaluation run; do not use it as the source of these table values) |
| C-MAPSS raw 0.7464 / 0.8138, JEPA 0.8469 / 0.8021 | data/processed_fd00{2,4}/replication/replication_pooled.json -> pooled.<method>.auroc (raw_fut/jepa); raw_fut__plain also matches in infofair_pooled.json |
| residual vs information-matched **plain** random CI FD002 +0.165 [+0.121,+0.209], FD004 +0.128 [+0.104,+0.154] | data/processed_fd002/audit2/infofair_pooled.json -> fd002/fd004.methods.rndenc__plain.vs_physics (paired engine bootstrap); the earlier +0.164/+0.128 CIs in physics_pooled.json compare a different replication random arm and must not be presented as the plain-arm table pairing |
| N-CMAPSS 0.945 / 0.941 / 0.958 / 0.526 | data/audit2/ncmapss_ds02_006.json (corrected train-bank run) |
| external pooled table, all CI pairs (self-raw, random-zs, res-rnd, res-self) | data/external/<name>_gauntlet.json |
| XJTU-SY 10-bearing row | data/external/bearings_xjtu10_gauntlet.json |
| per-unit / rank-within-unit table | data/external/v8_bias_fixes.json -> datasets.<name>.per_unit |
| label sensitivity sentence | v8_bias_fixes.json -> datasets.bearings_xjtu.labels |
| winner's curse (1a) margins | v8_bias_fixes.json -> datasets.<name>.margins |
| deployable-baseline meta margins -0.047 [-0.086,-0.008] (non-nested; -0.077 [-0.133,-0.021] incl selfN), 0.001 [-0.067,0.069] all | data/external/review_recompute.json -> meta_deployable.*; old oracle-inclusive -0.105 in v8_bias_fixes.json is historical only |
| post-hoc C-MAPSS simple baselines: future window mean 0.8652/0.8585, healthy mean last row 0.9266/0.9566, processed last row 0.7164/0.7704, healthy z-score last row 0.9160/0.9444 | data/external/review_recompute.json -> cmapss_baselines.*; these are stored aggregates, and the healthy-mean generator and per-window outputs were not located for independent reproduction; see docs/REPRODUCIBILITY_NOTES.md |
| self-baseline description: oracle 10% reference, not life-fraction score; score is z-distance norm | scripts/gauntlet.py:185-196; f-score AUROC 1.0; self values 0.8141/0.9084/0.8132/0.6198/0.8205 |
| context R^2 vs margin rho 0.6, p 0.42 | data/external/meta_analysis.json |
| synthetic 279 runs, self won all, null 0.699, margins by type | data/external/synth_results.json + synth_analysis.json -> mean_margin_by_dtype |
| synthetic rule + validation hit rate | docs/V8_RULE_PREREG.md + synth_analysis.json -> validation_hit_rate |
| JEPA external 0.700 / 0.796 / 0.525 / 0.675 / 0.640 | data/external/<name>_jepa.json |
| JEPA - random CIs (-0.068, -0.182, +0.024, -0.103) | data/external/v8_jepa_vs_rnd.json |
| MOMENT 0.477 / 0.494 / 0.507 / 0.525 / 0.453 | data/external/<name>_moment.json |
| context misspecification -0.14 / -0.46 / -0.37 | data/processed_fd002/audit2/robustness_fd002_fold0.json |
| N-CMAPSS held-out regime 0.590 vs 0.941 | data/audit2/ncmapss_diag.json + ncmapss_ds02_006.json |
| 0 reversals (Chen 2026 probe) | data/processed_fd002/audit2/reversal_test.json |
| information-matched baselines | data/processed_fd002/audit2/infofair_pooled.json |
| MOMENT C-MAPSS control 0.485 (val 0.490) | data/external/cmapss_fd002_moment.json |
| MOMENT FD002 diagnostic: inter-window var mean 0.00123, embed std 0.0085-0.1137 | data/external/v9_moment_diagnostic.json |
| SIGReg FD002 under the paper 5-fold protocol 0.6875 vs rnd 0.7602, -0.0725 [-0.1545, -0.0005] | data/external/v9_sigreg_fd002_folds.json (+ _scores.npz); corrected 2026-12-31 after restoring the validation-selected epoch state (pre-fix artifacts preserved locally outside `data/`) |
| Superseded historical single-fold SIGReg FD002 0.665 vs rnd 0.597 | data/external/v9_sigreg_fd002.json; NOT a paper-facing result, replaced by the five-fold protocol row above |
| SIGReg-JEPA XJTU-SY 0.7035 vs rnd 0.7688, -0.0746 [-0.1775, -0.0021] | data/external/v9_sigreg_xjtu.json (+ _scores.npz); corrected 2026-12-31, low effective-rank caveat (1.3-1.9) retained |
| independence of the pipeline (not just stored numbers) | scripts/reimpl_gauntlet.py: a separate numpy implementation reproduces raw/residual/self AUROCs on XJTU-SY and PRONOSTIA exactly |

Known caveats kept in the paper: small n (4-34 units), one seed for JEPA/AE,
MOMENT zero-shot only, the synthetic generator does not reproduce C-MAPSS.
