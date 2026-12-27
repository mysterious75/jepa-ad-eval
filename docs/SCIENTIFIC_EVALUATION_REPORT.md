# SCIENTIFIC EVALUATION REPORT

Date: 2026-12-20. Protocol: scientific-evaluation-v1 (`docs/PROTOCOL.md`). All runs on CPU-only hardware (Torch 2.11.0+cpu).

## 1. Protocol summary

- Fixed engine split (locked in `data/processed/fixed_split.json`): train 1-70, val 71-85, test 86-100. Data rebuilt from this split (`data/processed/legacy_seeded_split/` keeps the old seeded-split artifacts).
- Labels: strict (anomaly RUL<60, healthy RUL>=125) initially; Phase 2 locked the RELAXED definition (healthy>=80, anomaly<40) as the headline because it minimized the mean |val-test AUROC gap| under a criterion fixed before the numbers were seen.
- Threshold: F1-optimal on validation only, never on test.
- Metrics: AUROC, AUPRC, raw F1 (no PA-F1), detection delay, false alerts/engine.
- Seeds: 42/123/456. JEPA budget 20 epochs (Phase 1), LSTM-AE repo defaults, FD002 JEPA 10 epochs (reduced, stated here).

## 2. Baseline comparison (Phase 1, 3 seeds, fixed split)

Test AUROC on the strict clear set:

| Method | Seed 42 | Seed 123 | Seed 456 | Mean +/- std | Test F1 (mean) |
|---|---|---|---|---|---|
| LSTM-AE | 0.9594 | 0.9382 | 0.9315 | **0.9431 +/- 0.0146** | 0.9013 |
| 1D-JEPA PolarReg | 0.9694 | 0.9634 | 0.9726 | **0.9685 +/- 0.0046** | 0.9042 |

- Paired t-test on seed-matched AUROC: t = -2.835, p = 0.105 -> **not significant at 0.05** with 3 seeds (exploratory, underpowered).
- Direction favors JEPA, and JEPA's across-seed variance is ~3x smaller (0.0046 vs 0.0146).
- Val AUROC: LSTM-AE 0.9845 mean vs JEPA 0.9530 mean. JEPA's test AUROC is *higher* than its val AUROC (negative gap), LSTM-AE shows the classic optimistic val (positive gap).

## 3. Label ablation (Phase 2, seed 42)

| Definition | Mean abs val-test gap | Most honest? |
|---|---|---|
| Strict (125/60) | 0.0234 | no |
| Relaxed (80/40) | **0.0054** | **locked** |
| Continuous (RUL median) | 0.0118 | no |

- The high val AUROC is not leakage: the threshold only ever sees validation data, and AUROC itself is label-based. It is an artifact of the strict clear set (very clean healthy vs failure windows) plus a favorable 15-engine val split.
- Under relaxed labels: LSTM-AE test 0.9809 vs JEPA pred_error 0.9754 - LSTM-AE slightly ahead. Under strict labels JEPA leads. The two models are within noise of each other on FD001.

## 4. SADL + PolarReg ablation (Phase 3, 30 epochs each)

| Config | Val AUROC | Test pred_error | Test target_surprise | Pooled PR | Token PR |
|---|---|---|---|---|---|
| PolarReg only | 0.8742 | **0.9688** | **0.9604** | 3.41 | 8.36 |
| + SADL 0.005 | 0.8522 | 0.9606 | 0.9493 | 5.02 | 15.13 |
| + SADL 0.01 | 0.8440 | 0.9522 | 0.9496 | 5.06 | 15.16 |
| + SADL 0.03 | 0.8375 | 0.9463 | 0.9475 | 5.46 | 17.03 |

**Answer: SADL hurts.** Every tested weight lowered AUROC monotonically while raising participation ratio only modestly. The rank-vs-accuracy trade-off is confirmed under a fair same-epoch comparison; there is no free lunch at these weights.

## 5. Score fusion (Phase 4, val-optimized)

- Weights (val-only grid search): 0.6 pred_error_ema + 0.3 target_surprise_ema + 0.1 target_knn5 (z-normalized with val statistics).
- Fusion: val 0.9803, test relaxed 0.9733, test strict 0.9714.
- Best single (pred_error): val 0.9776, test relaxed 0.9754, test strict 0.9694.
- Verdict: fusion improves val (+0.003) but **not test** (-0.002 relaxed). Locked in `configs/score_fusion.yaml` by the val-only rule, but the honest reading is that fusion is neutral-to-marginal.

## 6. FD002 multi-regime (Phase 5, 10-epoch JEPA budget)

| Method | Val AUROC (strict) | Test AUROC (strict) | Test AUROC (relaxed) | Test F1 |
|---|---|---|---|---|
| LSTM-AE | 0.4857 | **0.5215** | 0.6331 | 0.9240 |
| 1D-JEPA (best mode: target_knn5) | 0.8674 | **0.8088** | - | 0.9178 |
| 1D-JEPA (target_surprise) | 0.8175 | 0.7493 | - | 0.9235 |

- LSTM-AE is at chance on 6-regime data; the condition-aware JEPA retains a large margin. This is the strongest evidence in the whole study that operational-condition awareness matters - FD001 is too simple to show it.
- Caveats: reduced 10-epoch budget, one seed, absolute AUROC (0.81) far from production quality.

## 7. Conclusion - is JEPA actually better than LSTM-AE for industrial AD?

Honest answer:

1. **FD001 (single regime): no significant difference.** JEPA mean AUROC is higher (0.9685 vs 0.9431) with 3x lower variance, but p=0.105 with 3 seeds, and under the relaxed labels LSTM-AE edges ahead. Anyone claiming JEPA clearly wins on FD001 is over-claiming.
2. **FD002 (multi-regime): yes, clearly.** 0.8088 vs 0.5215 - the condition-aware architecture is decisive where regimes actually vary.
3. **Collapse prevention: unresolved.** PolarReg gives the best AUROC but leaves rank collapse (pooled PR 3.4 of 256). SADL raises rank but costs AUROC. No tested method gives both.
4. **What is solid:** the fixed protocol, the frozen split, val-only thresholds, seed-matched comparisons, and the SADL negative result.

Recommended next step (not done here): condition-balanced evaluation on FD002 with more seeds and a full JEPA budget, since that is where the architecture's advantage is real.

## Files

- `docs/PROTOCOL.md`, `data/processed/fixed_split.json`, `data/processed/fixed_split_fd002.json`
- `data/processed/baseline_comparison.json` (Phase 1)
- `data/processed/label_ablation.json` (Phase 2)
- `data/processed/sadl_polar_ablation.json` (Phase 3)
- `data/processed/score_fusion.json`, `configs/score_fusion.yaml` (Phase 4)
- `data/processed_fd002/phase5_fd002.json` (Phase 5)
