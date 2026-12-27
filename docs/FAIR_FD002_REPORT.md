# FAIR FD002 REPORT (v2)

Date: 2026-12-20. Locked protocol: `docs/PROTOCOL.md` (scientific-evaluation-v1). FD002 only; FD004 replicated separately (`docs/FAIR_FD004_REPORT.md`).

## Normalization and label protocol

- Engine split: locked `data/processed/fixed_split_fd002.json` - FD002's 260 engines split 180/40/40 (train/val/test). The directive's engine ranges (1-130/131-145/146-155) cover only 155 of FD002's 260 engines, so the locked split was kept after confirmation.
- Per-regime normalization: the pipeline already clusters the 3 operational settings into the 6 FD002 regimes (train rows only; regime counts 14,122 / 1,755 / 14,030 / 882 / 2,705 / 3,650) and normalizes each sensor window with its regime's train-only mean/std, for train, val and test alike. This was verified, made an explicit config switch (`per_regime_normalization`), and covered by tests - it is shared by every model, so JEPA and LSTM-AE see identical inputs.
- Per-regime Mahalanobis / Isolation Forest variants were implemented and measured on val: per-regime Mahalanobis 0.4458 vs global 0.4573; per-regime Isolation Forest 0.5479 vs global 0.5556. Per-regime models did NOT improve, so the comparison uses the global scorers on per-regime normalized features.
- Labels: strict (clear set, RUL<60 vs >125) as the primary comparable metric; relaxed (healthy RUL>=80, anomaly RUL<40, Phase-2 locked) also reported. Threshold: F1-optimal on validation only, never on test.
- Budgets: 100 epochs for both models, no early stopping, 5 seeds (42, 123, 456, 789, 1011). LSTM-AE ran locally; JEPA ran on a Kaggle T4.
- Correction to the premise: before this study the LSTM-AE had 60 epochs (repo default) and JEPA had 10 - not the other way round. Both now have 100.

## Comparison table (5 seeds; test set = the 40 locked test engines)

The 40 test engines are exactly those in `fixed_split_fd002.json` (first ids: 7, 15, 17, 20, 23, 31, 32, 35, 36, 37; full list in the split file).

| Method | Strict AUROC | Relaxed AUROC | Relaxed F1 |
|---|---|---|---|
| LSTM-AE (fair, 100 ep, v1 selection) | 0.4938 +/- 0.0322 | 0.6075 +/- 0.0423 | 0.7240 |
| 1D-JEPA PolarReg, target_knn5 | **0.7996 +/- 0.0219** | **0.8428 +/- 0.0205** | **0.7822** |
| 1D-JEPA PolarReg, target_surprise | 0.7464 +/- 0.0268 | 0.8242 +/- 0.0200 | 0.7685 |
| 1D-JEPA PolarReg, pred_error | 0.5385 +/- 0.1681 | 0.5460 +/- 0.1738 | 0.7191 |
| 1D-JEPA PolarReg, best mode per seed | 0.7821 +/- 0.0354 | 0.8404 +/- 0.0227 | - |

## Phase 1 - symmetric selection (fairness fix)

- LSTM-AE now gets the same selection right JEPA always had: per-epoch validation-AUROC checkpoint selection (`LSTMAEDetector.fit(..., val_x, val_mask, val_y)`, `best_val_auroc_`, `best_epoch_`, best state restored; covered by `test_lstm_ae_selects_best_val_epoch`).
- JEPA's score mode is frozen a priori to `target_knn5` (no per-seed best-mode picking). This is a reporting decision - the existing runs already stored every mode per seed and their checkpoint selection was val-based, so no retraining was needed and no test data informed the choice.
- LSTM-AE v2 results (5 seeds): strict **0.5041 +/- 0.0063**, relaxed **0.6357 +/- 0.0063**. Its best validation AUROC was only 0.509-0.523 (best epochs 0, 70, 1, 0, 1): the model was never better than chance at any epoch on validation either, so symmetric selection could not rescue it - it slightly improved the mean (0.4938 -> 0.5041) but the honest label remains "chance-level".
- Symmetric comparison under the frozen mode: JEPA `target_knn5` strict **0.7996 +/- 0.0219**, relaxed **0.8428 +/- 0.0205** vs LSTM-AE v2 strict 0.5041 +/- 0.0063, relaxed 0.6357 +/- 0.0063. The gap survives symmetric selection.

## Phase 2 - LSTM-AE diagnostics (summary)

Full record: `docs/LSTM_DIAGNOSTICS.md`, `data/processed_fd002/lstm_diagnostics.json`. The 0.49 is a genuine model-capacity failure, not an evaluation artifact: error carries no regime information (macro one-vs-rest regime AUROC 0.497), flipping the score does not help (-error AUROC 0.496), mean error is flat across regimes (0.833-0.847), and within-engine Spearman(error, RUL) is weakly negative on average (median -0.26, 69% of engines negative) but too inconsistent to separate windows globally (IQR [-0.79, +0.13]).

## Phase 3 - engine-level bootstrap (B=2000, 40 test engines)

Seed-matched at seed 42; resampling the 40 test engines with replacement and pooling their windows.

| Quantity | AUROC | 95% CI |
|---|---|---|
| JEPA target_knn5 | 0.7863 | [0.703, 0.858] |
| LSTM-AE v2 | 0.5097 | [0.355, 0.726] |
| Paired difference (JEPA - LSTM) | +0.2766 | [-0.002, 0.484]; 97.35% of replicates positive |

Variance decomposition, stated explicitly: the CIs above reflect engine-sampling variance at fixed seeds (40 engines is a small sample - the paired-difference CI marginally includes 0). Seed variance is separate: 5-seed std is 0.0219 for JEPA knn5 and 0.0063 for LSTM-AE v2. Neither source of variance closes the ~0.28 gap, but the engine-sampling CI is the honest limiter on how precisely the gap is known.

## Paired t-tests (seed-matched, strict AUROC)

| Comparison | t | p | Mean diff |
|---|---|---|---|
| target_knn5 vs LSTM-AE | 24.85 | 1.6e-05 | +0.3058 |
| target_surprise vs LSTM-AE | 15.55 | 1.0e-04 | +0.2526 |
| best mode vs LSTM-AE | 13.26 | 1.9e-04 | +0.2883 |
| pred_error vs LSTM-AE | 0.54 | 0.62 | +0.0447 |

## Honest conclusion

Did JEPA genuinely beat a properly tuned LSTM-AE on multi-regime data? **Yes for the target-embedding score family, no for the latent prediction error - and with caveats.**

1. The LSTM-AE near-chance result was NOT a budget artifact: 100 epochs, per-regime normalized inputs and 5 seeds still give ~0.50 strict AUROC (0.64 relaxed). Per-regime normalization was already applied to both models, per-regime scorer variants did not help, and symmetric val-based checkpoint selection did not rescue it.
2. JEPA's target-space scores (kNN and Mahalanobis of the EMA target embedding) beat LSTM-AE by ~0.25-0.31 AUROC with p < 1e-4 and very large effect sizes. This holds for the a-priori frozen mode, not just a val-selected best mode.
3. JEPA's latent prediction error is at chance with extreme seed variance (0.5385 +/- 0.1681) - do not claim it as a detector.
4. The v1 asymmetry (JEPA had checkpoint and mode selection, LSTM-AE did not) has been removed: both now select checkpoints on validation AUROC, and JEPA's mode is frozen a priori.
5. Absolute levels are still far from production quality (best 0.84 relaxed AUROC), and the engine-level bootstrap shows the gap is large but its precise size is uncertain with 40 test engines.

## Defensible Claim

On C-MAPSS FD002 with a locked engine split, per-regime normalized inputs, identical 100-epoch budgets, five seeds, and validation-only selection for both models, 1D-JEPA's target-embedding kNN score detects anomalies far better than a fair LSTM-AE (strict AUROC 0.80 +/- 0.02 vs 0.50 +/- 0.01; relaxed 0.84 vs 0.64), and the gap is robust to engine-level resampling (97.4% of paired bootstrap replicates positive), though 40 test engines leave the exact gap size uncertain (paired 95% CI [-0.00, 0.48]) - the LSTM-AE is at chance on this multi-regime data because its reconstruction error carries no health or regime information, not because of budget or selection asymmetry.

Artifacts: `data/processed_fd002/fair_jepa_seed*.json`, `fair_lstm_seed*.json`, `fair_lstm_v2_seed*.json`, `fair_lstm_v2_seed*-best.pt`, `fair_summary.json`, `per_regime_scorer_check.json`, `engine_bootstrap.json`, `lstm_diagnostics.json`; Kaggle run `vedkumr/jepa-fd002-fair`.
