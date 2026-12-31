# Claims register (rebuilt 2026-12-23, V8)

Every claim -> evidence artifact -> status. Status: supported (CI excludes zero
on the stated datasets after counting), exploratory (point estimate / dev-set
screened), refuted, not evaluated, underpowered. Count-aware: variants tried
across nights are listed in the earlier register history (git history of this
file) and in docs/AUDIT2_LOG.md.

| # | claim | evidence | status |
|---|---|---|---|
| 1 | JEPA beats LSTM-AE, PCA-kNN, iForest, Mahalanobis on C-MAPSS | night3_analysis.json, night3_references.json | supported (FD002/FD004, CIs exclude 0) |
| 2 | JEPA beats the random-init encoder on C-MAPSS | night5_fairness.json; replication: FD002 +0.087 [0.055,0.118], FD004 -0.033 [-0.089,0.020] | dataset-dependent: supported on FD002, refuted on FD004 |
| 3 | JEPA beats raw-window kNN on multi-regime C-MAPSS | `infofair_pooled.json`: FD002 JEPA 0.8469 vs raw 0.7464; FD004 JEPA 0.8021 vs raw 0.8138 | dataset-dependent: supported FD002, refuted FD004 |
| 4 | JEPA beats baselines on single-regime holdouts | night5_fairness.json (FD001/FD003) | contradicted point estimate, CIs span 0 |
| 5 | Bank/k selection helps every method | audit_bank_variance.json | partially supported (JEPA gains most in absolute terms) |
| 6 | Training damages embedding geometry on multi-regime data | night5_trace, night3_geometry, replication probe | correlational; causal probe inconsistent -> not supported |
| 7 | Prediction-error surprise is dynamics-specific | night4_predictor.json | refuted (shuffled-target control scores higher) |
| 8 | Short-trained JEPA beats random encoder on FD004 | Night-3 report V3 | superseded by #2 |
| 9-11 | external paper numbers (MSL/SMAP PA-F1, SWaT ablation, TCN-AE) | arXiv 2605.19462, 2602.04643, 2608.22968 | [secondary] only - never our evidence |
| 12 | jepa-od PyPI package exists | pip index | existence verified; claims about it unverified |
| 13 | TSB-AD cross-domain gate passed | night5_tsbad diagnostics | not evaluable (adapter/label issue; every method below chance) |
| 14 | Context conditional residual beats random encoder and raw kNN on multi-regime C-MAPSS | physics_pooled.json: FD002 +0.164 [+0.119,+0.210] / +0.177 vs raw; FD004 +0.128 [+0.105,+0.155] / +0.184 | supported (fresh folds, pre-registered rule met) |
| 15 | The operating-condition (per-regime) residual family vs JEPA on C-MAPSS | physics_pooled.json | supported for the family; picking its best variant is selection among ~10 (count caveat) |
| 16 | Koopman/EDMD prediction error is a strong detector | physics_pooled.json (-0.066 FD002, -0.148 FD004 vs JEPA); second_domain SKAB 0.812 best | mixed: below JEPA on C-MAPSS, best on SKAB where no operating settings exist |
| 17 | Physics methods beat baselines on single-regime holdouts | physics_fold-1.json | exploratory (one split each) |
| 18 | Information-matched baselines close the physics gap | infofair_pooled.json | refuted (gap survives ops concat/residual) |
| 19 | The residual is robust to context misspecification | robustness_fd002_fold0.json: 1% noise -0.14, missing Mach -0.46, unseen regime -0.37 | refuted - needs accurate context |
| 20 | JEPA beats random encoder/raw on FD004 fresh folds | replication_pooled.json 5 folds | refuted |
| 21 | The generic-context residual transfers to SMD | smd.json 0.719 vs raw 0.725 | refuted (tie) |
| 22 | Engine-level alerting from the physics score is usable | calibration_fd002.json | supported as a working baseline |
| 23 | The context-conditioned residual advantage transfers beyond C-MAPSS | N-CMAPSS DS02-006 (train-bank corrected): residual 0.9411 vs raw 0.9446 and random 0.9580, CIs exclude 0 | refuted - scoped to C-MAPSS |
| 24 | The Chen-2026 predictive-objective reversal occurs | FD002, 3 encoder pairs | not observed (one run) |
| 25 | XJTU-SY can be obtained | Kaggle mirror 1.97 GB (8 bearings) + Zenodo record 24373802 rars (10 bearings, cond 1-2) [verified source] | RESOLVED - obtained (condition 3 still missing) |
| 26 | The N-CMAPSS residual failure is an implementation artifact | ncmapss_diag.json + corrected rerun | refuted - the idea fails on N-CMAPSS |
| 27 | A context-conditioned method beats the best cheap baseline on >= 2 new datasets | 5 external datasets (incl. PRONOSTIA-full): 0 of 5 | refuted |
| 28 | The per-unit self-baseline is strong on run-to-failure/aux data | PRONOSTIA 0.908, PRONOSTIA-full 0.813, XJTU-SY-8 0.814, XJTU-SY-10 0.776, milling 0.821 (best method on all 5; self is earliest-10%-of-life reference oracle, selfN is deployable) | supported with caveats (see 28c/28d); self description corrected 2026-12-27 |
| 28b | Random encoder is near-perfect on new datasets | best on battery only (0.708, now second to selfN 0.725) | not supported |
| 28c | The self-baseline advantage is a pooled-metric artifact | v8_bias_fixes.json per-unit AUROC: XJTU raw 0.922 vs self 0.949 (pooled 0.692 vs 0.814); PRONOSTIA 0.817 vs 0.923; milling 0.667 vs 1.0; winner flips on XJTU-SY (selfN->self) and battery (selfN->random) | partially supported: the raw-kNN gap shrinks a lot and 2 of 5 winners change |
| 28d | The self-baseline detects degradation specifically | synth_results.json: self wins 279/279 incl. the no-degradation null (0.699 AUROC) | not supported as a specificity claim - its advantage partly persists with no anomaly |
| 28e | The deployable self-baseline (first-N windows, N val-selected) is competitive | selfN 0.868 XJTU-8, 0.846 PRONOSTIA, 0.725 battery (best), 0.707 PRONOSTIA-full, 0.611 milling, 0.728 XJTU-10 | supported on XJTU-SY and battery; not on milling/PRONOSTIA-full |
| 29 | JEPA beats the random encoder on external datasets | v8_jepa_vs_rnd.json: XJTU -0.068 [-0.157,-0.025], battery -0.182 [-0.267,-0.089], PRONOSTIA +0.024 [-0.013,0.063], milling -0.103 [-0.275,0.071] | refuted - JEPA is worse on 2 of 4 with CIs, never better with a CI |
| 30 | The residual-vs-deployable-cheap margin is negative outside C-MAPSS | corrected non-nested meta (5 datasets incl. N-CMAPSS), deployable cheap excl. selfN: -0.047 [-0.086,-0.008], I2 78%; incl. deployable selfN: -0.077 [-0.133,-0.021], I2 90.6%; old oracle-inclusive -0.105 historical only | supported with narrower magnitude; all-dataset incl. C-MAPSS 0.001 [-0.067,0.069] (not distinguishable from zero). Reviewer correction 2026-12-27. |
| 31 | Winner's curse inflates the context-family deficit | v8_bias_fixes.json 1a: val-selected vs oracle margin differ by up to 0.19 (PRONOSTIA-full), val-selected baseline != test-best on 3 of 5 | supported - margins are noisy in both directions |
| 32 | The 50%-life winner is stable across label definitions | v8_bias_fixes.json 1e | partially: 3 of 4 datasets stable; XJTU-SY flips at last-10% (MiniRocket 0.826 vs self 0.819) |
| 33 | Most external-dataset pair comparisons are underpowered | v8_bias_fixes.json MDE table (2.8 x SE > 0.1 for most pairs) | supported - small n means wide intervals |
| 34 | Soma J0-01: JEPA visible-token transport adds nothing over DPO-only | external: docs/soma-journal/J0_01_CONTROL_REPORT.md at commit f14ea2d238257309bc6c729d9a43930734c7be3d (DPO 56, vis 56, uniform 56, masked 56, shuffled 53 of 80; McNemar p=0.656) | secondary, external - cited as an independent negative, never as our evidence |
| 35 | LeJEPA/SIGReg is a JEPA objective variant worth citing | external: arXiv 2511.08544 (Balestriero & LeCun) | method reference - our 1D-JEPA is the older EMA recipe |
| 36 | Our JEPA null may be explained by positive pairs being "bad views" | hypothesis: from arXiv 2610.39302 + 2611.16182 (Platonic alignment needs two observations of one scene; uniqueness claim vacuous under same-state pairs) | hypothesis, NOT evaluated |
| 37 | A LeJEPA/SIGReg objective fixes the JEPA-vs-random gap | corrected 2026-12-31 after restoring the validation-selected epoch state (`scripts/v9_sigreg.py`, `tests/test_v9_sigreg.py`): `v9_sigreg_fd002_folds.json` (FD002 0.6875 vs rnd 0.7602; paired mean difference -0.0725 [-0.1545,-0.0005], 0.024 positive, erank 23.8-26.8, min variance 0.0437-0.1512, gate passed all 5 folds); `v9_sigreg_xjtu.json` (XJTU-SY 0.7035 vs 0.7688; difference -0.0746 [-0.1775,-0.0021]; per-fold erank 1.3-1.9, low) | pre-registered rule supports our negative claim: SIGReg loses to the random encoder on both datasets; FD002 embeddings were well-conditioned, while the low-rank XJTU result remains weak and needs the collapse caveat. Not a general verdict on SIGReg |

Rule: rows 9-11 may only appear in related work as "reported by", never as our
evidence.

Label/positioning note (2026-12-27): `README.md` and the table generator use the
strict C-MAPSS clear-mask headline labels (RUL<60 anomaly, RUL>125 healthy;
60-125 excluded). Relaxed labels (RUL<40 anomaly, RUL>=80 healthy) remain a
secondary sensitivity in `fair_summary*.json` and are not mixed into the README
headline table. External gauntlet AUROCs use the life-fraction proxy `f > 0.5`
(not physical fault onset); `scripts/gauntlet.py --label-mode stored` exposes
the stored-label ablation for inputs that carry `y` (battery/milling/synthetic).
Oracle `self` is excluded from deployable claims; `selfN` is the deployable
first-N reference variant. Healthy-mean last-row and future-window-mean kNN
baselines were added post-hoc / exploratory after the review, not pre-specified;
reported winner and best-cheap selections are descriptive and test-AUROC-based,
while per-method settings remain validation-selected.
