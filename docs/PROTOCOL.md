# PROTOCOL - scientific evaluation protocol

Version: scientific-evaluation-v1 (2026-12-20); label-convention clarification
added 2026-12-27. Every future run MUST follow this protocol.
Any change requires a new protocol version and a new locked split file.

## 1. Fixed engine split (C-MAPSS FD001)

- Train: engines 1-70, Val: engines 71-85, Test: engines 86-100.
- Locked in `data/processed/fixed_split.json`; loaded by `src/data_pipeline.py` via the
  `data.split_file` config key. Never edited.

## 2. Label protocol

Canonical headline definition (used by `README.md`, `scripts/generate_readme_table.py`,
and the stored `physics_pooled.json` / `infofair_pooled.json` tables): **strict
clear-mask labels**.

- Anomaly: RUL < 60.
- Healthy: RUL > 125.
- Ambiguous band 60 <= RUL <= 125: excluded from headline AUROC/AUPRC/raw F1 and
  from threshold tuning.
- Relaxed sensitivity labels (healthy >= 80, anomaly < 40; `src/evaluation/eval_ad.py`
  `RELAXED_HEALTHY_RUL` / `RELAXED_ANOMALY_RUL`) are retained as a secondary
  sensitivity analysis in `data/processed_fd00*/fair_summary*.json` and in
  `metrics_extended.json`. They are **not** used for the README headline table
  and must never be mixed silently with strict-label numbers.
- Historical note: the 2026-12-20 internal phase-2 protocol text called the relaxed
  definition the "LOCKED ... headline" because it minimized a val-test gap. That
  convention is superseded for this repository's public headline presentation by
  the strict clear-mask definition above; the original relaxed numbers remain
  preserved in their artifacts.

## 3. Threshold rule

- F1-optimal threshold computed on the VALIDATION set only.
- Never recomputed or adjusted on the test set.
- Stored with the checkpoint payload (`threshold` key) so a model version and its
  threshold travel together.

## 4. Primary metrics

- AUROC, AUPRC, raw F1 (no point-adjusted F1), detection delay (cycles from
  RUL < 60 onset to first alert), false alerts per engine.
- Score-mode rule: the primary JEPA score for a run is the mode with the best
  VALIDATION AUROC among {pred_error_ema, target_surprise_ema, target_knn5};
  `target_surprise_ema` is always reported as well. Selection never uses test data.

## 5. Run budgets and seeds

- Seeds: 42, 123, 456 for every compared method.
- 1D-JEPA: large config, 20 epochs in Phase 1 (documented budget; identical across seeds).
- LSTM-AE: repo default (60 epochs, batch 128, lr 1e-3), identical across seeds.
- Any reduced budget for FD002 is stated explicitly in the report.

## 6. Statistics

- mean +/- std over seeds for every metric.
- Paired t-test (two-sided) on seed-matched AUROC between LSTM-AE and JEPA; p < 0.05 is
  reported as significant. With 3 seeds this is an exploratory test, not a definitive one.

## 7. FD002/FD004 analogue

- Same rules; the engine split is locked in its own file (`data/processed/fixed_split_fd002.json`)
  using the same 70/15/15 proportions (180/40/40 engines) with `split_seed = 42`.

## 8. Prohibited

- Changing the split after seeing results.
- Tuning thresholds or score-mode selection on test.
- Comparing runs with different epochs, splits, or normalization.
- Reporting point-adjusted F1 as a headline metric.

## 9. Post-hoc exploratory baselines

The healthy-mean last-row kNN and future-window-mean kNN baselines were added
after the results were seen (post-hoc / exploratory); they are not part of the
original pre-specified protocol. Reported winner and best-cheap rows are
descriptive comparisons picked/compared on test AUROC, not validation-selected
model choices. Per-method settings (bank, k, N, epoch, score mode, threshold)
remain validation-selected.

The historical healthy-mean last-row generator and per-window outputs have not
been located, so its aggregate scores and intervals are unverified. The
future-window mean AUROCs were independently rescored from local raw inputs, but
their historical bootstrap intervals did not reproduce. See
`docs/REPRODUCIBILITY_NOTES.md`.
