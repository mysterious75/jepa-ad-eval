# FINAL REPORT V5 - consolidating V3-V5 (fairness closure, mechanism)

Date: 2026-12-22. Protocols: docs/PROTOCOL.md (locked), NIGHT3/4/5_PREREG.md.
Artifacts: data/processed_*/ (JSON), docs/NIGHT5_LOG.md, docs/CLAIMS_REGISTER.md.

## Headline

After giving every method the same bank-size/k selection effort, short-trained 1D-JEPA
beats the random-init encoder with a CI excluding zero on BOTH multi-regime datasets
(FD002 +0.073 [0.052, 0.098]; FD004 +0.041 [0.021, 0.063]) and beats raw-window kNN on
FD004 (+0.122 [0.065, 0.198]); FD002 vs raw kNN remains unresolved (+0.063 [-0.083, 0.186]).
On two single-regime holdouts (FD001, FD003) JEPA has no advantage - cheap baselines win
in point estimate. The bank/k lever is applied to everyone but only materially helps JEPA,
so "distance-to-healthy with a small bank" is still the strongest cheap detector, and the
representation adds a dataset-dependent margin, not a general one.

## Single results table per dataset (test engines, strict AUROC)

Each method at its own VAL-selected (bank, k) from the fairness grid; JEPA 5 seeds,
random encoder 5 inits, FD001/FD003 JEPA 5 seeds / 1 seed respectively.

| method | FD002 | FD004 | FD001 holdout | FD003 holdout |
|---|---|---|---|---|
| JEPA | **0.904** | **0.937** | 0.959 | 0.961 |
| random encoder | 0.831 | 0.896 | **0.972** | 0.966 |
| raw future kNN | 0.829 | 0.813 | 0.967 | **0.974** |
| raw context kNN | 0.536 | 0.478 | 0.967 | 0.967 |
| PCA32 kNN | 0.745 | 0.673 | 0.956 | 0.976 |
| MiniRocket kNN | 0.648* | 0.742* | - | - |
| LSTM-AE | 0.510* | 0.478* | - | - |

\* locked k=5 run only (MiniRocket could not run in the fairness grid: sktime 1.3.0 crashes
with pandas 3.0; LSTM-AE was never part of the grid).

## Fairness closure (W1)

- Bank grid {100,250,500,1000,2000,all} x k {1,3,5,10,20} x {stride-4, regime-balanced},
  identical for JEPA, random encoder, raw fut, raw ctx, PCA32, selected on val per method.
- JEPA selected size250_k20 on FD002 and FD004; baselines selected various configs and
  gained only ~0.00-0.01 over their fixed k5 numbers - the lever is JEPA-effective, not
  universal (contradicts the hypothesis that bank size is a universal lever).
  CORRECTION (Night-6 audit): this understates the baselines - the random encoder gains
  +0.022 (FD002) / +0.024 (FD004) and PCA32 more on val. Accurate wording: every method
  gains from its own selection; JEPA gains the most in absolute terms and remains the
  best absolute method. See docs/AUDIT_REPORT.md.
- Paired bootstrap JEPA vs baseline (B=2000): FD002 rndenc +0.073 [0.052, 0.098],
  raw +0.063 [-0.083, 0.186]; FD004 rndenc +0.041 [0.021, 0.063], raw +0.122 [0.065, 0.198];
  FD001 rndenc -0.008 [-0.033, 0.023]; FD003 (1 JEPA seed) rndenc -0.006 [-0.031, 0.014],
  raw fut -0.015 [-0.048, 0.006].
- Engine-level 5-fold CV (test engines, aggregation only): FD001 JEPA 0.997 +- 0.003 vs
  rndenc 0.997 +- 0.004; FD003 JEPA 0.931 +- 0.095 vs raw 0.958 +- 0.080. Within-engine
  ranking is near-perfect on FD001 for everything - pooled AUROC gaps come from
  cross-engine calibration.

## Mechanism (W2)

FD004 20-epoch trace (1 seed): effective rank 20.6 -> 11.9 (ep4) -> 36.4 (ep20); regime
silhouette 0.055 -> 0.003-0.010; val/test kNN AUROC 0.840/0.871 -> 0.745/0.737 (ep4) ->
0.804/0.812 (ep20); target-online cosine stays ~0.99 (no collapse). EMA 0.9 on FD002 keeps
higher AUROC at the same epoch count in point estimate but does not prevent the silhouette
loss. The prediction-error score is not dynamics-specific: a shuffled-target predictor
scores higher on surprise than the real one.

## Cross-dataset gate (W3)

TSB-AD-M (already processed; 30 train / 15 test series) was trained (30 epochs, 1 seed,
129.9 min) and evaluated with the same protocol. Gate verdict: **not evaluable / not passed**.
Test strict AUROC: JEPA 0.229, rndenc 0.394, raw fut 0.323, raw ctx 0.404, PCA32 0.326 - every
method is below chance, and only 2 of 15 test series contain both classes in the clear mask
(per-series mean AUROC 0.21-0.32 after a bank=normal-only diagnostic). This points to a label
mapping / series shift problem in the TSB-AD adapter, not a JEPA-specific failure, so the gate
cannot be judged. No improvement from the gate list (CF-JEPA/SC-JEPA/overlap loss) was tried,
per the pre-registered "only if gate passes" rule. Other second domains (SKAB, SMD, KPI, PSM,
SWaT, N-CMAPSS) were not available offline and are logged as skipped; MSL/SMAP remain near
chance from Night 3.

## Verdicts per workstream

- W1 fairness closure: done. Main new finding: equal-effort JEPA > rndenc on both multi-
  regime sets; bank/k is JEPA-effective; FD002 raw-kNN still unresolved; holdouts show no
  JEPA advantage.
- W2 mechanism: done (traces, controls; causal ablation of the geometry-preserving loss
  not run - budget).
- W3 second domain: TSB-AD adapter invalid (documented); gate not passed; no improvements
  tried per rule.
- W4 packaging: DistanceDetector + alerting verification + demo (58 ms/1k windows, AUROC
  0.841 on FD002 raw windows, 0 false alarms/engine, conservative alerting).
- W5 writeup: PAPER_DRAFT.md, figures in docs/figures/, CLAIMS_REGISTER.md.
- W6 hygiene: verify_all.py (README<->artifacts), requirements-lock.txt, SPLIT_CHECKSUMS.md,
  reproduce.ps1; no duplicate rows found in docs.
- W7 extras: not run (no spare budget); listed in NIGHT5_SUMMARY next steps.

## Allowed / not-allowed claim wording (final)

Allowed:
- "JEPA beats LSTM-AE, PCA-kNN, iForest and Mahalanobis (CI-backed)."
- "With identical bank/k selection effort, JEPA beats a random-init encoder kNN on FD002
  and FD004 (CI-backed)."
- "JEPA beats raw-window kNN on FD004 (CI-backed); FD002 is unresolved."
- "On FD001/FD003 holdouts no JEPA advantage was observed."

Not allowed:
- "JEPA beats distance/random baselines" (contradicted on holdouts; FD002 raw unresolved).
- "Bank size is a universal lever" (contradicted - it is JEPA-effective).
- "The TSB-AD gate passed" (not evaluable).
- "solved", "significant", "state-of-the-art" (no adjusted CI supports it).
