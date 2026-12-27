# Scout report (2026-12-23)

Pre-registration: docs/SCOUT_PREREG.md (written before any new-dataset evaluation).
Log with sources and deviations: docs/SCOUT_LOG.md. Raw outputs: logs/scout_*.

## Stage 1 - why the residual lost on N-CMAPSS

Diagnosis (`scripts/ncmapss_diag.py`, `data/audit2/ncmapss_diag.json`):

| f class (val-selected) | val AUROC | test AUROC |
|---|---|---|
| per-regime mean (current) | 0.950 | 0.949 |
| gradient boosting | 0.882 | 0.879 |
| MLP (32) | 0.895 | 0.889 |
| regime x altitude-phase | 0.949 | 0.948 |

Nonlinear f does not help; per-flight-phase conditioning does not help. Bank
attribution: bank from validation healthy rows 0.914, bank from train healthy
rows 0.951 (f fitted on all or healthy rows makes no difference). Spearman(score,
order) per unit: raw 0.232, random encoder 0.252.

One real bug was found: `ncmapss_eval.py` drew the kNN bank from validation
healthy windows. Corrected to train healthy windows for every method (val only
selects bank size and k). Both results, full protocol:

| method | val-bank (original) | train-bank (corrected) |
|---|---|---|
| raw kNN | 0.8661 | 0.9446 |
| conditional residual kNN | 0.8566 | 0.9411 |
| random encoder kNN | 0.9093 | 0.9580 |
| MiniRocket kNN | 0.5128 | 0.5257 |

Corrected CIs: residual - raw = -0.0036 [-0.0042, -0.0031]; residual - random =
-0.0173 [-0.0250, -0.0108]. Context-misspecification probe (corrected clean
0.9411): 1% settings noise 0.9410, Mach dropped 0.9411, held-out regime 0.5895.

Verdict: the failure is the idea, not the implementation. The residual has no
advantage over raw or random-encoder distances on N-CMAPSS under either bank
policy, and the C-MAPSS context brittleness (unseen regime) replicates. The
N-CMAPSS-specific reasons are: (i) 9 units and ~150k-1M cycles per unit make a
single healthy per-regime mean a weak reference; (ii) the degradation is a slow
global drift already captured by distance structure; (iii) nonlinear or
phase-aware context models overfit rather than help.

## Stage 2 - new-dataset gauntlet

Pre-registered methods, identical bank/k grid and val-only selection per fold,
unit-disjoint folds, documented per-snapshot features (RMS, std, kurtosis,
skewness, peak, p2p, crest per vibration channel; cycle aggregates for
batteries; signal statistics per cut for milling).

| dataset | units | context | raw | res | zs | pca | mr | rnd | self |
|---|---|---|---|---|---|---|---|---|---|
| XJTU-SY (mirror) | 8 bearings | speed/load (2 conditions) | 0.692 | 0.697 | 0.658 | 0.691 | 0.605 | 0.769 | **0.814** |
| PRONOSTIA (mirror) | 7 bearings | constant (condition 1) | 0.761 | 0.761 | 0.801 | 0.759 | 0.655 | 0.772 | **0.908** |
| NASA battery | 34 cells | ambient temperature (5) | 0.578 | 0.573 | 0.503 | 0.578 | 0.579 | **0.708** | 0.620 |
| NASA milling | 16 tools | material/depth/feed/speed (8) | 0.556 | 0.590 | 0.487 | 0.539 | 0.744 | 0.778 | **0.821** |

Pooled unit-level bootstrap (B=2000), CI-backed at 95%:

- PRONOSTIA: self - raw +0.148 [0.055, 0.245]; self - zs +0.107 [0.008, 0.224];
  self - random +0.137 [0.030, 0.308]; self - MiniRocket +0.254 [0.074, 0.425];
  self - residual +0.148 [0.055, 0.245].
- XJTU-SY: self - raw +0.122 [0.030, 0.213]; self - zs +0.156 [0.061, 0.269];
  self - MiniRocket +0.209 [0.167, 0.284]; self - random -0.045 [-0.126, 0.042]
  (not CI-backed).
- Battery: random - zs +0.205 [0.149, 0.259]; random - residual +0.135
  [0.067, 0.201]; random - self +0.088 [0.013, 0.161].
- Milling: self - raw +0.265 [0.050, 0.467]; self - zs +0.333 [0.150, 0.500];
  random - raw +0.222 [0.028, 0.433]; random - zs +0.291 [0.083, 0.500];
  self - residual +0.231 [0.019, 0.438]; MiniRocket - random -0.034 (not CI-backed).

Pre-registered success criterion: a method family beating the best cheap
baseline with pooled CI excluding zero on >= 2 new datasets. Best cheap
baseline per dataset: self on both bearings and on milling; the extended variants below change this. The context-conditioning family (res/zs) beats it on 0 of 4 datasets.
FAILED. What did happen: the per-unit self-baseline (a cheap baseline) wins on
both run-to-failure bearing sets, the random encoder wins on battery, MiniRocket
on milling - the winner is dataset-dependent and none of them is context
conditioning.

Dataset notes: the XJTU mirror has 8 of 15 bearings and 2 of 3 conditions; the
Pronostia mirror only condition 1 (context constant). Paderborn time-varying
(152 GB), wind SCADA and Tennessee Eastman were not attempted this run
(see docs/DATASET_SCOUT.md).

Extended variants (V8 rerun, same grid): the DEPLOYABLE self-baseline (selfN:
first-N windows, N selected on validation units) reaches 0.868 (XJTU-SY), 0.846
(PRONOSTIA), 0.725 (battery) and 0.611 (milling) - the best method on XJTU-SY
and battery, so the earlier "self needs total life length" objection is
resolved by a validation-selected count. Unit-centered controls: cx (raw) 0.658
/ 0.756 / 0.588 / 0.586; cr (random) 0.722 / 0.846 / 0.494 / 0.577. PRONOSTIA-full
(17 bearings, 3 conditions, stratified folds): self 0.813 best, raw 0.729,
residual 0.730, random 0.722, IForest 0.775, selfN 0.707 - context explains only
0.6% of sensor variance and the context methods do not win.

Extended method set (final run, same grid): IForest 0.702 / 0.801 / 0.524 / 0.449
and LSTM-AE 0.634 / 0.753 / 0.414 / 0.709 vs untrained control 0.634 / 0.733 /
0.414 / 0.718 (XJTU / PRONOSTIA / battery / milling) - the AE never beats its
untrained control by more than noise. The milling adapter now applies log1p to
the summary statistics (raw AE/force magnitudes reach 1e34 and overflow float32);
the pre-transform milling numbers (raw 0.423, MiniRocket 0.838) are superseded.

## Stage 3 - sweep (cuts logged)

Included: conditional z-score normalization (zs) and the per-unit self-baseline
(both in the table above). Cut for budget, with reasons in docs/SCOUT_LOG.md:
normalizing flows / GP manifolds, foundation-model embeddings (MOMENT, Chronos,
TimesFM), context-dropout training, JEPA training on the new datasets. No
promising lead was left unlogged.

## Stage 4 - claim matrix

| claim | C-MAPSS | N-CMAPSS | bearings | battery | milling |
|---|---|---|---|---|---|
| context-conditioned residual > raw kNN | YES (CI-backed) | no (CI-backed negative) | no | no | no |
| context-conditioned residual > random encoder | YES (CI-backed) | no (CI-backed negative) | no | no (negative) | no |
| random encoder near-perfect / best | no (loses on FD002/FD004) | best | second on XJTU | best | second |
| per-unit self-baseline best | not tested | not tested | best on both | mid | mid |
| learnt representation beats cheap baselines | mixed (FD002 yes, FD004 no) | no | no | no | no |

The only setting where context conditioning helps is C-MAPSS, and the only
setting where a *learned* encoder beats cheap baselines is FD002.

## Bugs, deviations, declared cuts

Bugs fixed: val-bank in ncmapss_eval.py; KMeans regime collapse for 1-D context;
CSV reader for mixed formats; battery string cells; empty early window in the
self-baseline; short-window MiniRocket padding.
Deviations: milling window 32 -> 4 (tools have as few as 5 cuts); Pronostia
snapshot stride 2; n_reg for a single context column is 2 (mean split).
Cuts: see Stage 3 and DATASET_SCOUT.md.
