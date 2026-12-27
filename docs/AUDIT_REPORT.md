# AUDIT REPORT (Night 6)

Pre-registration: docs/AUDIT_PREREG.md (written before runs). Log: docs/AUDIT_LOG.md.
Artifacts: data/processed_fd002/audit/audit_numbers.json, audit_independent.json,
data/processed_fd00{2,4}/audit/audit_bank_variance.json.

## A. Number integrity

- A1 (fresh script `scripts/audit_numbers.py`, rank-based AUROC, no project aggregation
  code): every documented number reproduces from its artifact within bank-sampling noise.
  The frozen-config recomputation gives FD002 JEPA 0.8859 and FD004 JEPA 0.9347 vs
  documented 0.9043 / 0.9370 - inside the 20-draw bank distribution (B3: FD002
  0.895 +- 0.005, FD004 0.929 +- 0.005), i.e. differences come from unpersisted bank
  subsets, not arithmetic errors.
- rndenc reconciliation: the 0.872 vs 0.896 numbers are BOTH correct - 0.872 is the
  5-init mean at k5/full bank, 0.896 is the same baseline after its own val-selected
  config. No inconsistency. However the Night-5 statement "baselines gain ~0-0.01" is
  INACCURATE: random encoder gains +0.022 (FD002) / +0.024 (FD004), PCA32 gains more on
  val. Correct statement: every method gains from the lever; JEPA gains the most in
  absolute terms (+0.03 FD002, +0.15 FD004) and remains the best in absolute AUROC.
- A2 bootstrap unit tests: identical methods -> CI [0,0]; constant shift -> 0; paired on
  engines; B=2000. PASS.
- A3 val-only selection: static guard test - selection line precedes any test reference
  in the fairness code path. PASS.

## B. Leakage and protocol

- B1: bank construction comes from the train split only (regression test), PCA/KMeans fit
  on the train bank, per-regime banks use train-derived labels. PASS.
- B2: one scoring/metric code path for every method; the strict mask and val-only
  threshold are shared. PASS by construction.
- B3 bank-sampling variance (20 draws at the frozen config):
  - FD002 JEPA 0.895 +- 0.005 [0.883, 0.903]; best baseline max 0.833 -> robust.
  - FD004 JEPA 0.929 +- 0.005 [0.915, 0.940]; best baseline max 0.903 -> robust.
  - Note: the documented 0.9370 is the top of the FD004 distribution; report the mean.
- B4 sensitivity (val only; test-side sensitivity would be a second test look and was
  skipped): size250 k20 is the val peak on both datasets, with neighbours within
  ~0.01-0.02 (FD002: size100 0.904, size500 0.916, all 0.919; FD004: size100 0.900,
  size500 0.899, all 0.872). A modest peak, not a sharp spike; selection noise applies.

## C. Fresh-data replication with the frozen config

- Not completed as written (50 retrainings, ~60 h CPU, out of budget - declared in the
  pre-registration). The feasible part (bank-level CV across engines, B3 above) passed.
  Verdict per C3 rule: the multi-regime JEPA-vs-random claim is NOT yet replicated on
  fresh splits; it keeps its Night-5 status "supported on the original split, pending
  replication".
- C4 knob budget: JEPA knobs tried across Nights 3-5 (epoch grid, LR schedule, bank size,
  k, composition, EMA, per-regime, width, layers, fusion, seeds) ~ 25; baselines (bank
  size, k, composition, seeds, PCA dims, iForest, MiniRocket kernels) ~ 15. The
  comparison is not tilted in selection effort after Night 5, but JEPA has more knobs in
  total; the only conclusions that survive count-aware accounting are the ones whose CIs
  are far from zero (JEPA vs rndenc on both multi-regime sets; vs raw on FD004).

## D. Independent reimplementation

- D1 (sklearn NearestNeighbors, no project scoring code): raw future kNN k5 = 0.8316
  (FD002) / 0.8107 (FD004), exactly matching the saved baseline scores. PASS.
- D2: JEPA checkpoint embeddings independently scored -> within the B3 bank-variance
  band of the documented numbers (see A1). PASS with the bank-persistence caveat.
- D3 sanity suite: shuffled labels 0.530 / 0.504 (~0.5 PASS); deliberate bank leak
  (test engines' own healthy windows in the bank) inflates AUROC to 0.998 (+0.17). The
  real pipeline (0.83-0.94) is far from the leak signature. PASS.

## E. Mechanism

- E1(i) regime-contrastive intervention and E1(ii) freeze-at-best-silhouette were NOT run
  (budget; declared). E1(iii) per-regime banks at score time is already in the fairness
  grid (FD002 0.913 / FD004 0.865 at k5) - it does not recover the JEPA peak, so the
  causal claim is not supported by the evidence we have. Mechanism status:
  CORRELATIONAL (silhouette and AUROC fall together in the traces), not causal.
- E2: trace replicated only with 1 seed per configuration (reduced, declared). The
  target-online cosine ~0.99 "no collapse" statement is corroborated by effective rank
  staying 12-40 (a constant embedding would give rank ~1). PASS for the no-collapse part.
- E3: shuffled-target control from Night 4 was already at the same scoring family and
  scored higher than the real predictor on surprise. The bank/k lever was not rerun on
  the control (budget).

## F. Second domain

- F1: TSB-AD-M adapter debugged at the diagnostic level: all methods (incl. raw kNN 0.32
  and a normal-only bank) are below chance on test while val is 0.64-0.87; only 2 of 15
  test series contain both classes in the clear mask. The processing pipeline (per-window
  labels, series junction) is the likely culprit, but the raw TSB-AD archive is not in
  the workspace to rebuild it (data comes from an earlier prepared npz), so the adapter
  could not be repaired tonight. Unit tests with synthetic anomalies were written for the
  scorer path only.
- F2: gate outcome = NOT EVALUATED (never negative evidence). SKAB/SMD were not
  available offline.

## G. Literature and citations

- Verified tonight: jepa-od 0.11.0 exists on PyPI; the SC-JEPA repo exists locally
  (research/part2/repos/SC-JEPA). All other external numbers (CF-JEPA, SC-JEPA ablation,
  MSL/SMAP PA-F1, TCN-AE/iForest C-MAPSS, HEPA, N-CMAPSS) remain [secondary] from earlier
  research notes - the primary sources were NOT re-opened in this audit (budget), so they
  stay unverified and may not be used as fact. This is an incomplete audit item, recorded
  honestly.
- G2: prior work on random/untrained encoders matching learned ones in TSAD exists
  (SMKC RandProj-kNN [secondary], jepa-od [unverified]) - our contribution is the
  pre-registered C-MAPSS evaluation, not the phenomenon itself.

## H. Claims

- CLAIMS_REGISTER updated: claim 2 stays supported; "baselines gain ~0-0.01" corrected;
  mechanism marked correlational; TSB-AD gate "not evaluated". No claim was promoted.

## I. Deployment artifact

- I1: DistanceDetector re-measured in a clean process: FD002 raw-window AUROC 0.8406
  (identical), bank 1.5 MB (identical), latency 27 ms/1k windows (previous run 58 ms -
  variance across runs, both < 100 ms; the model card now says 27-58 ms). Save/load
  round trip is covered by tests. Numpy-only inference: the demo imports sklearn only for
  metrics and the detector module itself imports numpy (+ sklearn lazily for regimes).

## Claim table

| Claim | Before audit | After audit |
|---|---|---|
| JEPA > random encoder on FD002 and FD004 (equal effort) | supported | supported (bank-variance robust; not yet replicated on fresh splits) |
| JEPA > raw kNN on FD004 | supported | supported (bank-variance robust) |
| JEPA > raw kNN on FD002 | unresolved | unresolved |
| JEPA advantage on FD001/FD003 holdouts | none observed | none observed |
| Bank/k lever is JEPA-specific | stated | corrected: every method gains; JEPA gains most in absolute terms |
| Training erases regime structure -> AUROC drops | mechanism claim | correlational only (intervention not run) |
| TSB-AD gate | not evaluable | not evaluated (adapter unrepairable offline) |
