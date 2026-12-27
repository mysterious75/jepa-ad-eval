# Domain-transfer report (Night 10)

Question: does "operating-context-conditioned residual detection" transfer beyond
C-MAPSS? Pre-registered gate: the residual detector must beat raw kNN AND the random
encoder by >= 0.03 AUROC with engine-level CIs excluding zero on at least ONE new
dataset. One new dataset was fully evaluated (N-CMAPSS DS02-006); XJTU-SY could not
be downloaded at a usable speed (logged below); the hydraulic rig was downloaded but
not adapted (context entangled with the label, time cut).

## Datasets

Candidate table: docs/DATASET_CANDIDATES.md. Download log:

| attempt | outcome |
|---|---|
| Kaggle mohitshrama/xjtu-sy (5.11 GB) | running 2 h at 25-32 kB/s, 1.2/5.11 GB -> tens of hours, NOT completed |
| bearing-datasets build xjtu_sy (4.44 GB, Google Drive) | running at ~50 kB/s, 198 MB -> NOT completed |
| Kaggle zhenxinchen/xjtu-sy (small mirror) | API refused twice (RemoteDisconnected) |
| HF NovaBenya/N-CMAPSS_DS02-006.h5 (2.45 GB) | COMPLETED (multiple stalls; retry loop with resume needed) |
| Kaggle hydraulic test rig (95 MB) | COMPLETED (not adapted - see below) |

XJTU-SY remains a candidate for a later night: the official data is 4.4 GB of
run-to-failure vibration with 3 speed/load conditions and 15 bearings - an excellent
context-rich transfer test once the download can be scheduled.

## N-CMAPSS DS02-006 evaluation

Protocol (in scripts/ncmapss_eval.py, declared before the data was read): 9 units,
3 engine-disjoint folds (3 test units each), context 80 cycles, stride 200, per-regime
normalization (KMeans 6 on train settings), healthy = train RUL > min(125, 0.5 max),
anomaly = RUL < min(60, 0.25 max), per-fold val-only grid {bank} x {k} for every
method, pooled strict AUROC, engine-level paired bootstrap B=2000.

| method | pooled AUROC (train bank, corrected) | val bank (original) |
|---|---|---|
| random-init JEPA encoder + kNN | **0.9580** | 0.9093 |
| raw normalized window + kNN | 0.9446 | 0.8661 |
| context-conditioned residual + kNN | 0.9411 | 0.8566 |
| MiniRocket + kNN | 0.5257 | 0.5128 |

| difference (train bank) | point [95% CI] |
|---|---|
| residual - raw | -0.0036 [-0.0042, -0.0031] |
| residual - random | -0.0173 [-0.0250, -0.0108] |

The original run drew the kNN bank from validation healthy windows for every
method; the corrected run draws it from train healthy windows (val only selects
bank size and k). The verdict is the same under both: no residual advantage.
See docs/SCOUT_REPORT.md Stage 1 for the full diagnosis.

GATE: FAILED on N-CMAPSS. The residual detector is significantly WORSE than both the
raw window baseline and the random encoder. The random encoder is the best method on
this dataset - the same pattern as on FD004 fresh folds.

Context-misspecification probe (residual detector, frozen clean config):

| variant | AUROC |
|---|---|
| clean | 0.9411 |
| 1% settings noise | 0.9410 |
| Mach channel dropped | 0.9411 |
| held-out regime (bank without the query's regime) | 0.5895 |

The 1% noise and Mach-drop probes did not hurt here (regime assignment is coarse and
robust on this data), but extrapolating to an unseen regime collapses the detector
(0.59) - consistent with the C-MAPSS robustness finding.

Why the difference from C-MAPSS is plausible: N-CMAPSS units run ~150k-1M cycles with
a slow, natural degradation and rich flight envelope; the per-regime healthy mean is a
weak reference over such long trajectories, and the random encoder's distance
structure is already strong. The C-MAPSS advantage did not replicate.

## Verdict

- Transfer beyond C-MAPSS: NOT DEMONSTRATED. Per the gate, the claim is scoped to
  C-MAPSS (pre-registered multi-dataset evaluation; no advantage on N-CMAPSS, SKAB,
  MSL, SMAP, SMD; TSB-AD NOT EVALUATED; XJTU-SY not obtained).
- Second-domain summary (all nights): SKAB mixed (EDMD > raw), MSL weak, SMAP no
  advantage, SMD no advantage, N-CMAPSS negative. No dataset outside C-MAPSS shows
  the conditional-residual advantage.
- What survived: on C-MAPSS the advantage is information-matched and leak-checked
  (docs/AUDIT2_REPORT.md). What did not: any claim that it generalizes.

## Reversal test (Phase 4.2, one run, logged either way)

scripts/reversal_test.py, FD002 test engines, encoders JEPA (fair_jepa_seed42) vs
random-init vs residual feature map (padded to width 256), ridge lambda 1e-3:

| pair | L_AA | L_AB | L_BA | L_BB | reversal |
|---|---|---|---|---|---|
| jepa vs random | 0.6234 | 0.8227 | 0.6409 | 0.8286 | 0 |
| jepa vs residual | 0.6234 | 0.2033 | 0.7560 | 0.1985 | 0 |
| random vs residual | 0.8286 | 0.2073 | 1.1460 | 0.1985 | 0 |

0 reversals in 3 pairs: the self-prediction winner also won on the fixed target in
every pair (the theoretical reversal of Chen 2026 did not occur empirically here).
